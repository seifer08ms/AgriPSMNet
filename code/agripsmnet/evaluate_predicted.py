"""Score the full count/configuration mixture without oracle inference inputs."""
import argparse,csv,gzip,json,time
from pathlib import Path
import numpy as np
import torch
from .model import AgriPSMNet,VARIANTS
from .count_model import CountNet,predict_count
from .data import load_split
from .metrics import score_crop,summarize
from .count_metrics import score_counts,aggregate_counts
from .paths import assert_output,assert_agriculture_data
from .utils import configure,sha256,write_json


def evaluate(data,spatial,count,output,device='cuda:0',batch_size=1,limit=None,enumerate_chunk=128,variant="FineDual"):
    data=Path(data);assert_agriculture_data(data);output=assert_output(output);output.mkdir(parents=True,exist_ok=True)
    device=configure(device);x,y,ids=load_split(data,'test',limit)
    files=['FrozenIsing.pt','ExtraPair45.pt']+([] if variant=='FrozenPrior' else ['heads.pt' if variant=='FineDual' else f'{variant}.pt'])
    identity=dict(variant=variant,data={k:sha256(data/f'test_{k}') for k in ['x.npy','y.npy','ids.csv']},
        spatial={k:sha256(Path(spatial)/k) for k in files},
        count={k:sha256(Path(count)/k) for k in ['count.pt','temperature.json']},limit=limit,
        feature_protocol=json.loads((Path(spatial)/'model_protocol.json').read_text())['feature_protocol'],protocol='Full 17-count mixture; predicted mean fraction context held fixed across count hypotheses; conditional MAP at predicted modal count; reference used only in scoring',enumerate_chunk=enumerate_chunk)
    path=output/'identity.json'
    if path.exists() and json.loads(path.read_text())!=identity:raise ValueError('Evaluation identity changed')
    write_json(path,identity)
    if (output/'done.json').exists():
        d=json.loads((output/'done.json').read_text())
        if sha256(output/'summary.json')!=d['summary_sha256']:raise ValueError('Evaluation output changed')
        print('REUSE_PREDICTED',output,flush=True);return
    model=AgriPSMNet.from_directory(spatial,device,variant=variant,chunk=enumerate_chunk);counter,temperature=CountNet.from_directory(count,device)
    rows=[];count_rows=[];joint_nll_sum=0.;started=time.monotonic()
    with gzip.open(output/'per_crop.csv.gz.partial','wt',newline='') as f:
        writer=None
        for start in range(0,len(x),batch_size):
            end=min(start+batch_size,len(x));rgb=torch.from_numpy(np.array(x[start:end],copy=True)).permute(0,3,1,2).to(device)
            with torch.no_grad():
                q=predict_count(counter,rgb,temperature)
                result=model.predict_distribution(rgb,q)
                # References enter the scoring step after the output has been formed.
                target=torch.from_numpy(np.array(y[start:end],copy=True)).float().to(device)
                n=target.reshape(-1,32,4,32,4).sum((2,4)).long()
                conditional=model.predict(rgb,n[:,None],target,fraction_context=result['fraction_context'])
                qtrue=q.gather(1,n[:,None])[:,0]
                joint_nll=conditional['nll']-qtrue.clamp_min(torch.finfo(q.dtype).tiny).log()
                joint_nll_sum+=float(joint_nll.sum())
            arrays={k:v.cpu().numpy() for k,v in result.items()};losses=joint_nll.cpu().numpy();mixed=((n>0)&(n<16)).cpu().numpy()
            for j in range(end-start):
                row=score_crop(ids[start+j],y[start+j],arrays['map'][j],arrays['probability'][j],losses[j],mixed[j])
                row['joint_NLL_sum']=float(losses[j].sum());row['coarse_cells']=1024
                row['marginal_expected_count_error_max']=float(np.abs(arrays['probability'][j].reshape(32,4,32,4).sum((1,3))-arrays['expected_count'][j]).max())
                if row['marginal_expected_count_error_max']>1e-5:raise AssertionError('Expected-count conservation failed')
                if writer is None:writer=csv.DictWriter(f,fieldnames=row.keys());writer.writeheader()
                writer.writerow(row);rows.append(row)
                count_rows.append(score_counts(arrays['q'][j].transpose(1,2,0),n[j].cpu().numpy()))
            print('PREDICTED_EVAL',end,len(x),'seconds',round(time.monotonic()-started,1),flush=True)
    (output/'per_crop.csv.gz.partial').replace(output/'per_crop.csv.gz')
    report=dict(spatial=summarize(rows),counts=aggregate_counts(count_rows),Joint_NLL_per_coarse_cell=joint_nll_sum/(1024*len(rows)),
                expected_count_error_max=max(r['marginal_expected_count_error_max'] for r in rows),
                decision='Conditional MAP at predicted modal count; exact count-mixture occupancy marginals')
    write_json(output/'summary.json',report);write_json(output/'done.json',dict(complete=True,summary_sha256=sha256(output/'summary.json'),seconds=time.monotonic()-started))
    print('PREDICTED_EVAL_COMPLETE',output,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['data','spatial','count','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--variant',choices=VARIANTS,default='FineDual');p.add_argument('--device',default='cuda:0');p.add_argument('--batch-size',type=int,default=1);p.add_argument('--limit',type=int);p.add_argument('--enumerate-chunk',type=int,default=128)
    evaluate(**vars(p.parse_args()))

if __name__=='__main__':main()
