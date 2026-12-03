"""Evaluate a frozen RGB/fraction baseline with image-predicted fraction inputs."""
import argparse,csv,gzip,json,time,sys
from pathlib import Path
import numpy as np
import torch
from .baseline import configure_model,CODE,METHODS
from .count_model import CountNet,predict_count
from .independent_count_mixture import mixture_from_scores,fold_blocks
from .data import load_split
from .metrics import score_crop,summarize
from .paths import assert_output,assert_agriculture_data
from .utils import configure,sha256,write_json


def evaluate(data,checkpoint,count,output,method,seed=17,device='cuda:0',batch_size=8,limit=None):
    data=Path(data);assert_agriculture_data(data);output=assert_output(output);output.mkdir(parents=True,exist_ok=True);device=configure(device)
    configure_model('agriculture',method)
    from models import ModelForOEM
    from exact_count import blocks
    x,y,ids=load_split(data,'test',limit)
    identity=dict(method=method,seed=seed,checkpoint=sha256(checkpoint),count={k:sha256(Path(count)/k) for k in ['count.pt','temperature.json']},
                  data={k:sha256(data/f'test_{k}') for k in ['x.npy','y.npy','ids.csv']},limit=limit,
                  protocol='RGB and expected fraction context; full 17-count mixture; MAP at predicted modal count',source=sha256(__file__))
    path=output/'identity.json'
    if path.exists() and json.loads(path.read_text())!=identity:raise ValueError('Baseline evaluation identity changed')
    write_json(path,identity)
    if (output/'done.json').exists():
        done=json.loads((output/'done.json').read_text())
        if sha256(output/'summary.json')!=done['summary_sha256']:raise ValueError('Baseline evaluation changed')
        print('REUSE_BASELINE_PREDICTED',output,flush=True);return
    counter,temperature=CountNet.from_directory(count,device);model=ModelForOEM(method).to(device).eval()
    rgb=torch.from_numpy(np.array(x[:1],copy=True)).permute(0,3,1,2).to(device)
    with torch.no_grad():model(rgb,torch.zeros_like(rgb[:,:1]))
    model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True)['model'])
    rows=[];joint_total=0.;max_error=0.;started=time.monotonic()
    with gzip.open(output/'per_crop.csv.gz.partial','wt',newline='') as f:
        writer=None
        for start in range(0,len(x),batch_size):
            end=min(start+batch_size,len(x));rgb=torch.from_numpy(np.array(x[start:end],copy=True)).permute(0,3,1,2).to(device)
            with torch.no_grad():
                q=predict_count(counter,rgb,temperature);fraction=(q*torch.arange(17,device=device)[None,:,None,None]).sum(1,keepdim=True)/16
                logits=model(rgb,fraction.float());scores=blocks(logits);weights=q.permute(0,2,3,1).reshape(-1,1024,17)
            result=mixture_from_scores(scores,weights)
            probability=fold_blocks(result['probability']);prediction=fold_blocks(result['map'])
            # Scoring starts only after all predictions have been constructed.
            target=torch.from_numpy(np.array(y[start:end],copy=True)).to(device).float();z=blocks(target);n=z.sum(-1).long()
            nll=result['log_partition'].gather(-1,n[...,None])[...,0]-(scores.double()*z).sum(-1)-result['q'].gather(-1,n[...,None])[...,0].clamp_min(1e-300).log()
            joint_total+=float(nll.sum());mixed=((n>0)&(n<16)).reshape(-1,32,32).cpu().numpy()
            probabilities=probability.cpu().numpy();maps=prediction.cpu().numpy();losses=nll.reshape(-1,32,32).cpu().numpy()
            expected=result['expected_count'].reshape(-1,32,32).cpu().numpy()
            for j in range(end-start):
                row=score_crop(ids[start+j],y[start+j],maps[j],probabilities[j],losses[j],mixed[j])
                error=float(np.abs(probabilities[j].reshape(32,4,32,4).sum((1,3))-expected[j]).max());max_error=max(max_error,error)
                row.update(joint_NLL_sum=float(losses[j].sum()),coarse_cells=1024,marginal_expected_count_error_max=error)
                if writer is None:writer=csv.DictWriter(f,fieldnames=row);writer.writeheader()
                writer.writerow(row);rows.append(row)
            if end%1000<batch_size or end==len(x):print('BASELINE_PREDICTED',method,end,len(x),round(time.monotonic()-started,1),flush=True)
    (output/'per_crop.csv.gz.partial').replace(output/'per_crop.csv.gz')
    report=dict(spatial=summarize(rows),Joint_NLL_per_coarse_cell=joint_total/(1024*len(rows)),expected_count_error_max=max_error,
                method=method,protocol='predicted',decision='Conditional MAP at predicted modal count; exact mixture of cardinality-conditioned independent logits')
    write_json(output/'summary.json',report);write_json(output/'done.json',dict(complete=True,summary_sha256=sha256(output/'summary.json'),seconds=time.monotonic()-started))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['data','checkpoint','count','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--method',choices=METHODS,required=True);p.add_argument('--seed',type=int,default=17);p.add_argument('--device',default='cuda:0');p.add_argument('--batch-size',type=int,default=8);p.add_argument('--limit',type=int)
    evaluate(**vars(p.parse_args()))
if __name__=='__main__':main()
