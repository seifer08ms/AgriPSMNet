"""Evaluate native professional baseline outputs with a frozen input protocol."""
import argparse,csv,gzip,json,time
from pathlib import Path
import numpy as np
import torch
from .professional_spm import make_model
from .count_model import CountNet,predict_count
from .data import load_split
from .metrics import score_crop,summarize
from .paths import assert_output,assert_agriculture_data
from .utils import configure,sha256,write_json


def evaluate(data,checkpoint,output,method,protocol='oracle',count=None,device='cuda:0',batch_size=16,limit=None):
    data=Path(data);assert_agriculture_data(data);output=assert_output(output);output.mkdir(parents=True,exist_ok=True);device=configure(device)
    x,y,ids=load_split(data,'test',limit)
    if protocol=='predicted' and not count:raise ValueError('A frozen RGB count predictor is required')
    identity=dict(method=method,checkpoint=sha256(checkpoint),protocol=protocol,limit=limit,
                  data={k:sha256(data/f'test_{k}') for k in ['x.npy','y.npy','ids.csv']},
                  count={k:sha256(Path(count)/k) for k in ['count.pt','temperature.json']} if count else None,
                  source=sha256(__file__),decision='native sigmoid >= 0.5; no imposed count correction')
    path=output/'identity.json'
    if path.exists() and json.loads(path.read_text())!=identity:raise ValueError('Evaluation identity changed')
    write_json(path,identity)
    if (output/'done.json').exists():
        done=json.loads((output/'done.json').read_text())
        if sha256(output/'summary.json')!=done['summary_sha256']:raise ValueError('Evaluation summary changed')
        print('REUSE_PROFESSIONAL_EVALUATION',output,flush=True);return
    model=make_model(method).to(device).eval();state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if state['method']!=method:raise ValueError('Checkpoint method mismatch')
    model.load_state_dict(state['model'])
    if protocol=='predicted':counter,temperature=CountNet.from_directory(count,device)
    rows=[];started=time.monotonic()
    with gzip.open(output/'per_crop.csv.gz.partial','wt',newline='') as f:
        writer=None
        for start in range(0,len(x),batch_size):
            end=min(start+batch_size,len(x))
            if protocol=='oracle':
                fraction=torch.from_numpy(np.asarray(y[start:end]).reshape(-1,32,4,32,4).mean((2,4)).astype('float32'))[:,None].to(device)
            else:
                rgb=torch.from_numpy(np.array(x[start:end],copy=True)).permute(0,3,1,2).to(device)
                with torch.no_grad():
                    q=predict_count(counter,rgb,temperature);fraction=(q*torch.arange(17,device=device)[None,:,None,None]).sum(1,keepdim=True)/16
            with torch.no_grad():probability=model(fraction.float()).sigmoid()[:,0].cpu().numpy();prediction=probability>=.5
            # No reference mask was used in the predicted inference branch.
            truth=np.asarray(y[start:end]);counts=truth.reshape(-1,32,4,32,4).sum((2,4));mixed=(counts>0)&(counts<16)
            for i in range(end-start):
                row=score_crop(ids[start+i],truth[i],prediction[i],probability[i],np.zeros((32,32)),mixed[i])
                estimated=prediction[i].reshape(32,4,32,4).sum((1,3))/16;delta=estimated-counts[i]/16
                row.update(output_fraction_absolute_error_sum=float(np.abs(delta).sum()),output_fraction_squared_error_sum=float((delta**2).sum()))
                if writer is None:writer=csv.DictWriter(f,fieldnames=row);writer.writeheader()
                writer.writerow(row);rows.append(row)
            if end%1000<batch_size or end==len(x):print('PROFESSIONAL_EVAL',method,protocol,end,len(x),round(time.monotonic()-started,1),flush=True)
    report=summarize(rows)
    for block in [report['pooled'],*report['per_region'].values()]:block.pop('mixed_NLL',None)
    report['pooled'].update(Output_Fraction_MAE=sum(r['output_fraction_absolute_error_sum'] for r in rows)/(1024*len(rows)),
                            Output_Fraction_RMSE=float(np.sqrt(sum(r['output_fraction_squared_error_sum'] for r in rows)/(1024*len(rows)))))
    report.update(method=method,protocol=protocol,input='fraction_only',joint_configuration_NLL=None,decision='native binary threshold at 0.5',implementation='independent paper-based adaptation')
    (output/'per_crop.csv.gz.partial').replace(output/'per_crop.csv.gz')
    write_json(output/'summary.json',report);write_json(output/'done.json',dict(complete=True,summary_sha256=sha256(output/'summary.json'),seconds=time.monotonic()-started))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['data','checkpoint','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--method',choices=['jia_mfunet','gan_srm'],required=True);p.add_argument('--protocol',choices=['oracle','predicted'],default='oracle');p.add_argument('--count',type=Path)
    p.add_argument('--device',default='cuda:0');p.add_argument('--batch-size',type=int,default=16);p.add_argument('--limit',type=int)
    evaluate(**vars(p.parse_args()))
if __name__=='__main__':main()
