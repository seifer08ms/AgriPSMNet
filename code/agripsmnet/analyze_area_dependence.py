"""Evaluate regional calibration, an independent-count reference, and residual dependence."""
import argparse,json,math
from pathlib import Path
from statistics import NormalDist
import numpy as np
import torch
from .data import load_split
from .count_model import CountNet
from .area import calibrate_regions,evaluate_regions
from .paths import assert_agriculture_data,assert_output
from .utils import configure,sha256,write_json

LAGS=(1,2,4,8)

def pair_moments(error,lag):
    """Within-tile horizontal/vertical pairs; no artificial cross-tile neighbors."""
    a=np.concatenate((error[:-lag,:].ravel(),error[:,:-lag].ravel()))
    b=np.concatenate((error[lag:,:].ravel(),error[:,lag:].ravel()))
    return np.array([len(a),a.sum(),b.sum(),(a*a).sum(),(b*b).sum(),(a*b).sum()],dtype='float64')


def centered_terms(moments):
    n,sx,sy,sxx,syy,sxy=np.asarray(moments,dtype='float64')
    if n<=1:return np.zeros(3)
    return np.array([sxy-sx*sy/n,max(0.,sxx-sx*sx/n),max(0.,syy-sy*sy/n)])


def correlation(moments):
    cross,vx,vy=centered_terms(moments)
    return float(cross/math.sqrt(vx*vy)) if vx*vy>0 else None


def collect(data,split,model,temperature,device,batch_size):
    x,y,ids=load_split(data,split)
    results={name:{} for name in ['raw','temperature_scaled']}
    for start in range(0,len(x),batch_size):
        end=min(start+batch_size,len(x));rgb=torch.from_numpy(np.array(x[start:end],copy=True)).permute(0,3,1,2).to(device)
        with torch.no_grad():
            logits=model(rgb).double()
            probabilities={'raw':logits.softmax(1).cpu().numpy(),'temperature_scaled':(logits/temperature).softmax(1).cpu().numpy()}
        counts=np.asarray(y[start:end]).reshape(-1,32,4,32,4).sum((2,4))
        for name,q in probabilities.items():
            levels=np.arange(17,dtype='float64')[None,:,None,None]
            mean=(q*levels).sum(1);variance=(q*levels**2).sum(1)-mean**2
            if variance.min()< -1e-8:raise ArithmeticError('Negative categorical variance')
            variance=np.maximum(variance,0)
            for j in range(end-start):
                region=ids[start+j]['region']
                row=results[name].setdefault(region,dict(region=region,support_area=0.,reference_area=0.,expected_area=0.,independent_variance=0.,crops=0,pair_moments={str(lag):np.zeros(6) for lag in LAGS}))
                row['support_area']+=128**2;row['reference_area']+=float(counts[j].sum());row['expected_area']+=float(mean[j].sum())
                row['independent_variance']+=float(variance[j].sum());row['crops']+=1
                error=(mean[j]-counts[j])/16
                for lag in LAGS:row['pair_moments'][str(lag)]+=pair_moments(error,lag)
        if end==len(x) or end%1000<batch_size:print('AREA_DEPENDENCE',split,end,len(x),flush=True)
    for group in results.values():
        for row in group.values():
            row['residual_correlation']={lag:correlation(m) for lag,m in row['pair_moments'].items()}
            row['pair_moments']={lag:m.tolist() for lag,m in row['pair_moments'].items()}
    return {name:list(group.values()) for name,group in results.items()}


def summarize_dependence(rows,confidence):
    quantile=NormalDist().inv_cdf((1+confidence)/2);detail=[]
    for row in rows:
        radius=quantile*math.sqrt(row['independent_variance'])
        lo=max(0.,row['expected_area']-radius);hi=min(row['support_area'],row['expected_area']+radius)
        item=dict(region=row['region'],covered=lo<=row['reference_area']<=hi,
                  independent_low_fraction=lo/row['support_area'],independent_high_fraction=hi/row['support_area'],
                  width_fraction=(hi-lo)/row['support_area'],residual_fraction=(row['expected_area']-row['reference_area'])/row['support_area'],
                  model_independent_sd_fraction=math.sqrt(row['independent_variance'])/row['support_area'],
                  squared_residual_over_independent_variance=(row['expected_area']-row['reference_area'])**2/row['independent_variance'] if row['independent_variance']>0 else None)
        detail.append(item)
    lag_summary={}
    for lag in LAGS:
        terms=sum((centered_terms(row['pair_moments'][str(lag)]) for row in rows),start=np.zeros(3))
        numerator,vx,vy=terms
        lag_summary[str(lag)]=dict(correlation=float(numerator/math.sqrt(vx*vy)) if vx*vy>0 else None,
                                  pairs=int(sum(row['pair_moments'][str(lag)][0] for row in rows)))
    return dict(nominal_coverage=confidence,independent_reference_coverage=float(np.mean([r['covered'] for r in detail])),
                independent_reference_mean_width_fraction=float(np.mean([r['width_fraction'] for r in detail])),
                pooled_within_region_residual_correlation=lag_summary,per_region=detail,
                reference='Gaussian interval with sum of marginal count variances; evaluated as an independence-assumption ablation',
                correlation_definition='Pearson correlation of expected-minus-reference fraction errors at horizontal/vertical coarse-cell lags; centered within each region; pairs stay within valid nonoverlapping tiles')


def evaluate(data,count,output,device='cuda:0',batch_size=32,confidence=.9):
    data=Path(data);assert_agriculture_data(data);output=assert_output(output);output.mkdir(parents=True,exist_ok=True);device=configure(device)
    identity=dict(count={k:sha256(Path(count)/k) for k in ['count.pt','temperature.json']},data={k:sha256(data/k) for k in ['cal_x.npy','cal_y.npy','cal_ids.csv','test_x.npy','test_y.npy','test_ids.csv']},
                  source=sha256(__file__),confidence=confidence,lags=list(LAGS))
    if (output/'identity.json').exists() and json.loads((output/'identity.json').read_text())!=identity:raise ValueError('Dependence analysis identity differs')
    write_json(output/'identity.json',identity)
    if (output/'done.json').exists():
        if sha256(output/'summary.json')!=json.loads((output/'done.json').read_text())['summary_sha256']:raise ValueError('Dependence analysis changed')
        print('REUSE_AREA_DEPENDENCE',output,flush=True);return
    model,temperature=CountNet.from_directory(count,device)
    cal=collect(data,'cal',model,temperature,device,batch_size);test=collect(data,'test',model,temperature,device,batch_size)
    result={}
    for name in ['raw','temperature_scaled']:
        calibration=calibrate_regions(cal[name],confidence)
        norm=lambda rows:[dict(region=r['region'],support_area=1.,reference_area=r['reference_area']/r['support_area'],expected_area=r['expected_area']/r['support_area']) for r in rows]
        result[name]=dict(calibration=calibration,regional=evaluate_regions(norm(test[name]),calibration),
                          independence_and_correlation=summarize_dependence(test[name],confidence),calibration_region_details=cal[name],test_region_details=test[name])
    result['temperature']=temperature
    write_json(output/'summary.json',result);write_json(output/'done.json',dict(complete=True,summary_sha256=sha256(output/'summary.json')))
    print('AREA_DEPENDENCE_COMPLETE',output,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['data','count','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--device',default='cuda:0');p.add_argument('--batch-size',type=int,default=32);p.add_argument('--confidence',type=float,default=.9)
    evaluate(**vars(p.parse_args()))
if __name__=='__main__':main()
