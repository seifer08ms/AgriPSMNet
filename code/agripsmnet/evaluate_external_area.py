"""Apply an OEM-frozen count model and regional calibration to an external dataset."""
import argparse,csv,json,time
from pathlib import Path
import numpy as np
import torch
from .count_model import CountNet,predict_count
from .count_metrics import score_counts,aggregate_counts
from .data import load_split
from .paths import assert_output,assert_agriculture_data
from .area import evaluate_regions
from .utils import configure,sha256,write_json


def evaluate(data,area_data,count,calibration,output,device='cuda:0',batch_size=64):
    data,area_data=Path(data),Path(area_data);meta=assert_agriculture_data(data);area_meta=assert_agriculture_data(area_data)
    if meta.get('training_allowed') is not False or area_meta.get('training_allowed') is not False:raise ValueError('External-only dataset required')
    output=assert_output(output);output.mkdir(parents=True,exist_ok=True)
    identity=dict(data={str(p):sha256(p) for p in [data/'test_ids.csv',area_data/'test_ids.csv',data/'dataset_meta.json',area_data/'dataset_meta.json']},
                  count={k:sha256(Path(count)/k) for k in ['count.pt','temperature.json']},calibration=sha256(calibration),source=sha256(__file__),no_external_fitting=True)
    path=output/'identity.json'
    if path.exists() and json.loads(path.read_text())!=identity:raise ValueError('External evaluation identity changed')
    write_json(path,identity)
    if (output/'done.json').exists():
        done=json.loads((output/'done.json').read_text())
        if sha256(output/'summary.json')!=done['summary_sha256']:raise ValueError('External evaluation changed')
        print('REUSE_EXTERNAL_AREA',output,flush=True);return
    device=configure(device);model,temperature=CountNet.from_directory(count,device);cal=json.loads(Path(calibration).read_text())
    x,y,ids=load_split(data,'test');count_rows=[]
    for start in range(0,len(x),batch_size):
        end=min(start+batch_size,len(x));rgb=torch.from_numpy(np.array(x[start:end],copy=True)).permute(0,3,1,2).to(device)
        with torch.no_grad():q=predict_count(model,rgb,temperature).permute(0,2,3,1).cpu().numpy()
        truth=np.asarray(y[start:end]).reshape(-1,32,4,32,4).sum((2,4)).astype('int64')
        for j in range(end-start):count_rows.append(dict(ids[start+j],**score_counts(q[j],truth[j])))
    with (output/'count_metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=count_rows[0]);w.writeheader();w.writerows(count_rows)
    count_summary=aggregate_counts(count_rows);x,y,ids=load_split(area_data,'test');scenes={};started=time.monotonic()
    # The only operation on external references is evaluation after prediction.
    for start in range(0,len(x),batch_size):
        end=min(start+batch_size,len(x));rgb=torch.from_numpy(np.array(x[start:end],copy=True)).permute(0,3,1,2).to(device)
        with torch.no_grad():q=predict_count(model,rgb,temperature);expected=(q.double()*torch.arange(17,device=device,dtype=torch.float64)[None,:,None,None]).sum((1,2,3)).cpu().numpy()
        truth=np.asarray(y[start:end]).sum((1,2))
        for j in range(end-start):
            scene=ids[start+j]['scene_id'];key=meta['dataset']+'::'+scene
            record=scenes.setdefault(key,dict(region=key,source_scene=scene,support_area=0.,reference_area=0.,expected_area=0.,crops=0))
            record['support_area']+=16384;record['reference_area']+=float(truth[j]);record['expected_area']+=float(expected[j]);record['crops']+=1
        if end%5000<batch_size or end==len(x):print('EXTERNAL_AREA',meta['dataset'],end,len(x),round(time.monotonic()-started,1),flush=True)
    rows=list(scenes.values());pixels=evaluate_regions(rows,cal)
    fractions=evaluate_regions([dict(r,support_area=1.,reference_area=r['reference_area']/r['support_area'],expected_area=r['expected_area']/r['support_area']) for r in rows],cal)
    gsd=area_meta.get('native_GSD_m_nominal');physical=None
    if gsd is not None:
        pixel_area=float(gsd)**2
        physical=evaluate_regions([dict(r,**{k:r[k]*pixel_area for k in ['support_area','reference_area','expected_area']}) for r in rows],cal)
    result=dict(dataset=meta['dataset'],counts=count_summary,scene_area_fine_pixels=pixels,scene_area_fractions=fractions,
                scene_area_m2_nominal=physical,nominal_native_GSD_m=gsd,calibration=cal,temperature=temperature,
                calibration_domain='OEM independent calibration regions',test_unit='external source scene',
                interval_interpretation='Empirical transferred coverage; no exchangeability guarantee is asserted across datasets',
                external_training=False,external_calibration=False,spatial_crops=len(count_rows),area_crops=len(ids))
    write_json(output/'summary.json',result);write_json(output/'done.json',dict(complete=True,summary_sha256=sha256(output/'summary.json')))
    print('EXTERNAL_AREA_COMPLETE',meta['dataset'],json.dumps({k:v for k,v in fractions.items() if k!='per_region'}),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['data','area-data','count','calibration','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--device',default='cuda:0');p.add_argument('--batch-size',type=int,default=64)
    evaluate(**vars(p.parse_args()))
if __name__=='__main__':main()
