"""Evaluate image-only counts and calibrate complete held-out region totals."""
import argparse,csv,json,time
from pathlib import Path
import numpy as np
import torch
from .count_model import CountNet,predict_count
from .count_metrics import score_counts,aggregate_counts
from .data import load_split
from .paths import assert_output,assert_agriculture_data
from .area import calibrate_regions,evaluate_regions
from .utils import configure,sha256,write_json


def collect(data,split,model,temperature,device,batch_size):
    x,y,ids=load_split(data,split);rows=[];regions={};raw=[]
    for start in range(0,len(x),batch_size):
        end=min(start+batch_size,len(x))
        rgb=torch.from_numpy(np.array(x[start:end],copy=True)).permute(0,3,1,2).to(device)
        # Prediction is complete before reference counts are constructed.
        with torch.no_grad():logits=model(rgb).double();q=(logits/temperature).softmax(1).permute(0,2,3,1).cpu().numpy();q0=logits.softmax(1).permute(0,2,3,1).cpu().numpy()
        reference=np.asarray(y[start:end]).reshape(end-start,32,4,32,4).sum((2,4)).astype('int64')
        for j in range(end-start):
            record=score_counts(q[j],reference[j]);rows.append(dict(ids[start+j],**record))
            raw.append(score_counts(q0[j],reference[j]))
            region=ids[start+j]['region']
            item=regions.setdefault(region,dict(region=region,support_area=0.,reference_area=0.,expected_area=0.,crops=0))
            item['support_area']+=128**2;item['reference_area']+=record['reference_agricultural_pixels'];item['expected_area']+=record['expected_agricultural_pixels'];item['crops']+=1
        if end==len(x) or end%1000<batch_size:print('COUNT_EVAL',split,end,len(x),flush=True)
    summary=dict(calibrated=aggregate_counts(rows),uncalibrated=aggregate_counts(raw),
                 per_region={r:aggregate_counts([a for a in rows if a['region']==r]) for r in sorted(regions)})
    return rows,list(regions.values()),summary


def save_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)


def evaluate(data,area_data,checkpoints,output,device='cuda:0',batch_size=32,confidence=.9):
    data,area_data=Path(data),Path(area_data);assert_agriculture_data(data);assert_agriculture_data(area_data)
    output=assert_output(output);output.mkdir(parents=True,exist_ok=True);device=configure(device)
    identity=dict(checkpoints={k:sha256(Path(checkpoints)/k) for k in ['count.pt','temperature.json']},
        data={str(p):sha256(p) for p in [data/'test_x.npy',data/'test_y.npy',data/'test_ids.csv',area_data/'aoi_metadata.json',area_data/'cal_ids.csv',area_data/'test_ids.csv']},confidence=confidence)
    path=output/'identity.json'
    if path.exists() and json.loads(path.read_text())!=identity:raise ValueError('Evaluation identity changed')
    write_json(path,identity)
    if (output/'done.json').exists():
        d=json.loads((output/'done.json').read_text())
        if sha256(output/'summary.json')!=d['summary_sha256']:raise ValueError('Evaluation output changed')
        print('REUSE_COUNT_AREA',output,flush=True);return
    model,temperature=CountNet.from_directory(checkpoints,device)
    rows,_,counts=collect(data,'test',model,temperature,device,batch_size);save_csv(output/'test_counts.csv',rows)
    cal_rows,cal_regions,cal_counts=collect(area_data,'cal',model,temperature,device,batch_size)
    test_rows,test_regions,test_counts=collect(area_data,'test',model,temperature,device,batch_size)
    save_csv(output/'area_calibration_counts.csv',cal_rows);save_csv(output/'area_test_counts.csv',test_rows)
    calibration=calibrate_regions(cal_regions,confidence);write_json(output/'regional_calibration.json',calibration)
    geometry=json.loads((area_data/'aoi_metadata.json').read_text())['geometry']
    normalize=lambda rows:[dict(r,support_area=1.,reference_area=r['reference_area']/r['support_area'],expected_area=r['expected_area']/r['support_area']) for r in rows]
    fractions=evaluate_regions(normalize(test_regions),calibration)
    projected=[]
    for r in test_regions:
        area=geometry[r['region']]['projected_pixel_area_m2']
        if area is not None:
            projected.append(dict(r,**{k:r[k]*area for k in ['support_area','reference_area','expected_area']},pixel_area_m2=area))
    physical=evaluate_regions(projected,calibration) if projected else None
    result=dict(counts=counts,area_counts=test_counts,calibration_counts=cal_counts,temperature=temperature,
        region_area_fine_pixels=dict(unit='native_fine_pixels',**evaluate_regions(test_regions,calibration)),
        region_area_fractions=dict(unit='fraction_of_evaluated_AOI',**fractions),
        region_area_m2=dict(unit='square_meters',**physical) if physical else None,
        calibration=calibration,method='Image-only expected count; one nonoverlapping scene AOI per region; calibration geography disjoint from model selection and test',
        physical_area_available_regions=len(projected),test_regions=len(test_regions))
    write_json(output/'summary.json',result);write_json(output/'done.json',dict(complete=True,summary_sha256=sha256(output/'summary.json')))
    print('COUNT_AREA_COMPLETE',json.dumps(dict(Fraction_MAE=counts['calibrated']['Fraction_MAE'],Count_CRPS=counts['calibrated']['Count_CRPS'],area_fraction_MAE=fractions['Area_MAE'],region_coverage=fractions['Prediction_Interval_Coverage'],physical_area_regions=len(projected))),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['data','area-data','checkpoints','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--device',default='cuda:0');p.add_argument('--batch-size',type=int,default=32);p.add_argument('--confidence',type=float,default=.9)
    evaluate(**vars(p.parse_args()))

if __name__=='__main__':main()
