"""Evaluate independent PS-SRM and L2-SRM reimplementations on frozen inputs."""
import argparse,csv,gzip,hashlib,json,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
from .classical_spm import pixel_swapping,l2_regularization
from .count_model import CountNet,predict_count
from .data import load_split
from .metrics import score_crop,summarize
from .paths import assert_output,assert_agriculture_data
from .utils import configure,sha256,write_json


def evaluate(data,output,method,protocol='oracle',count=None,seed=17,device='cuda:0',workers=2,limit=None):
    data=Path(data);assert_agriculture_data(data);output=assert_output(output);output.mkdir(parents=True,exist_ok=True)
    x,y,ids=load_split(data,'test',limit)
    if protocol=='predicted' and count is None:raise ValueError('Predicted fractions require a frozen count model')
    identity=dict(method=method,protocol=protocol,seed=seed,limit=limit,
        sources={'classical_spm.py':sha256(Path(__file__).with_name('classical_spm.py')),'evaluation':sha256(__file__)},
        data={k:sha256(data/f'test_{k}') for k in ['x.npy','y.npy','ids.csv']},
        count={k:sha256(Path(count)/k) for k in ['count.pt','temperature.json']} if count else None)
    ident=output/'identity.json'
    if ident.exists() and json.loads(ident.read_text())!=identity:raise ValueError('Classical output identity changed')
    write_json(ident,identity)
    if (output/'done.json').exists():
        d=json.loads((output/'done.json').read_text())
        if sha256(output/'summary.json')!=d['summary_sha256']:raise ValueError('Completed classical summary changed')
        print('REUSE_CLASSICAL',output,flush=True);return
    if protocol=='predicted':
        device=configure(device);model,temperature=CountNet.from_directory(count,device);fractions=[]
        for i in range(0,len(x),32):
            rgb=torch.from_numpy(np.array(x[i:i+32],copy=True)).permute(0,3,1,2).to(device)
            with torch.no_grad():q=predict_count(model,rgb,temperature);fractions.append((q*torch.arange(17,device=device)[None,:,None,None]).sum(1).cpu().numpy()/16)
        fractions=np.concatenate(fractions)
    else:fractions=np.asarray(y).reshape(-1,32,4,32,4).mean((2,4))
    predicted_counts=np.floor(fractions*16+.5).astype('int64')
    # Compile each numerical kernel once before parallel work.
    if method=='ps_srm':pixel_swapping(np.array([[0,8],[16,4]],dtype='int64'),iterations=1)
    if method=='l2_srm':l2_regularization(np.array([[0.,.5],[1.,.25]]),iterations=2)
    def one(index):
        identity=ids[index];local_seed=(seed+int.from_bytes(hashlib.sha256(identity['crop_id'].encode()).digest()[:4],'little'))%(2**31-1000)
        if method=='hard':prediction=np.repeat(np.repeat(fractions[index]>=.5,4,axis=0),4,axis=1);settings={'threshold':.5}
        elif method=='ps_srm':prediction,settings=pixel_swapping(predicted_counts[index],local_seed,iterations=120)
        elif method=='l2_srm':prediction,settings=l2_regularization(fractions[index],local_seed,iterations=120)
        else:raise ValueError(method)
        true_counts=np.asarray(y[index]).reshape(32,4,32,4).sum((1,3));mixed=(true_counts>0)&(true_counts<16)
        row=score_crop(identity,y[index],prediction,prediction.astype('float32'),np.zeros((32,32)),mixed)
        output_counts=prediction.reshape(32,4,32,4).sum((1,3))
        row.update(output_fraction_absolute_error_sum=float(np.abs(output_counts-true_counts).sum()/16),
                   output_fraction_squared_error_sum=float((((output_counts.astype('float64')-true_counts)/16)**2).sum()),
                   output_area_pixels=int(output_counts.sum()),reference_area_pixels=int(true_counts.sum()))
        if method=='ps_srm' and not np.array_equal(output_counts,predicted_counts[index]):raise AssertionError('PS-SRM supplied-count conservation failed')
        return row,dict(crop_id=identity['crop_id'],seed=int(local_seed),**settings)
    started=time.monotonic();rows=[]
    with gzip.open(output/'per_crop.csv.gz.partial','wt',newline='') as handle,gzip.open(output/'optimizer_settings.jsonl.gz.partial','wt') as audit:
        writer=None
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for row,settings in pool.map(one,range(len(x))):
                if writer is None:writer=csv.DictWriter(handle,fieldnames=row);writer.writeheader()
                writer.writerow(row);rows.append(row);audit.write(json.dumps(settings)+'\n')
                if len(rows)%25==0 or len(rows)==len(x):print('CLASSICAL_EVAL',method,protocol,len(rows),len(x),'seconds',round(time.monotonic()-started,1),flush=True)
    report=summarize(rows)
    for block in [report['pooled'],*report['per_region'].values()]:
        for name in ['mixed_NLL','mixed_Brier','overall_Brier']:block.pop(name,None)
    report['pooled'].update(Output_Fraction_MAE=sum(r['output_fraction_absolute_error_sum'] for r in rows)/(1024*len(rows)),
                            Output_Fraction_RMSE=float(np.sqrt(sum(r['output_fraction_squared_error_sum'] for r in rows)/(1024*len(rows)))))
    report.update(method=method,protocol=protocol,seed=seed,probabilistic_scores=None,
                  implementation='Independent implementation of Atkinson 2005' if method=='ps_srm' else 'Independent implementation of Ling et al. 2014 Eqs. 4,5,7–10' if method=='l2_srm' else 'Thresholded input fraction with nearest-neighbor fourfold expansion')
    for name in ['per_crop.csv.gz','optimizer_settings.jsonl.gz']:(output/(name+'.partial')).replace(output/name)
    write_json(output/'summary.json',report);write_json(output/'done.json',dict(complete=True,summary_sha256=sha256(output/'summary.json'),seconds=time.monotonic()-started))
    print('CLASSICAL_EVAL_COMPLETE',method,protocol,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['data','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--method',required=True,choices=['ps_srm','l2_srm','hard']);p.add_argument('--protocol',default='oracle',choices=['oracle','predicted'])
    p.add_argument('--count',type=Path);p.add_argument('--seed',type=int,default=17);p.add_argument('--device',default='cuda:0');p.add_argument('--workers',type=int,default=2);p.add_argument('--limit',type=int)
    evaluate(**vars(p.parse_args()))

if __name__=='__main__':main()
