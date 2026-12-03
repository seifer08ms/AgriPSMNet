"""Freeze one outcome-independent spatial test crop per external source scene."""
import argparse,csv,hashlib,json
from pathlib import Path
import numpy as np
from .paths import assert_output,assert_agriculture_data
from .utils import sha256,write_json

def prepare(source,output):
    source=Path(source);meta=assert_agriculture_data(source);output=assert_output(output)
    if meta.get('training_allowed') is not False:raise ValueError('External-only source is required')
    x=np.load(source/'test_x.npy',mmap_mode='r');y=np.load(source/'test_y.npy',mmap_mode='r')
    with (source/'test_ids.csv').open(newline='') as f:rows=list(csv.DictReader(f))
    groups={}
    for i,row in enumerate(rows):groups.setdefault(row['scene_id'],[]).append(i)
    selected=[]
    for scene,indices in sorted(groups.items()):
        selected.append(min(indices,key=lambda i:hashlib.sha256(('AgriPSMNet-balanced-external-v2:'+rows[i]['crop_id']).encode()).hexdigest()))
    protocol=dict(version=2,target='agriculture',scale=4,dataset=meta['dataset'],purpose='external_spatial_test',training_allowed=False,validation_allowed=False,calibration_allowed=False,
                  source={k:sha256(source/k) for k in ['test_x.npy','test_y.npy','test_ids.csv']},
                  sampling='One valid crop per source scene, minimizing SHA-256(AgriPSMNet-balanced-external-v2:crop_id); image identifiers only, no model outputs or class-frequency selection',
                  scene_count=len(groups),eligible_crops=len(rows),selected_indices=selected)
    output.mkdir(parents=True,exist_ok=True)
    if (output/'protocol.json').exists() and json.loads((output/'protocol.json').read_text())!=protocol:raise ValueError('Frozen benchmark protocol differs')
    write_json(output/'protocol.json',protocol)
    if (output/'dataset_meta.json').exists():
        saved=json.loads((output/'dataset_meta.json').read_text())
        for name,h in saved['splits']['test']['files'].items():
            if sha256(output/name)!=h:raise ValueError('Benchmark file changed')
        print('REUSE_BALANCED_EXTERNAL',output,flush=True);return
    np.save(output/'test_x.npy',np.asarray(x[selected],dtype='float32'));targets=np.asarray(y[selected],dtype='uint8');np.save(output/'test_y.npy',targets)
    with (output/'test_ids.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows([rows[i] for i in selected])
    count=targets.reshape(-1,32,4,32,4).sum((2,4));mixed=int(((count>0)&(count<16)).sum())
    result=dict(meta)
    result.update(sampling=protocol['sampling'],purpose='external_spatial_test',source_crops=len(rows),source_scenes=len(groups),protocol_sha256=sha256(output/'protocol.json'),
                  splits={'test':dict(crops=len(selected),mixed_blocks=mixed,files={name:sha256(output/name) for name in ['test_x.npy','test_y.npy','test_ids.csv']})})
    write_json(output/'dataset_meta.json',result)
    print('BALANCED_EXTERNAL_READY',meta['dataset'],len(selected),mixed,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);prepare(**vars(p.parse_args()))
if __name__=='__main__':main()
