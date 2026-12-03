"""Prepare independent agriculture labels with inherited OEM geography."""
from pathlib import Path
import argparse,csv,hashlib,json
import numpy as np
from PIL import Image
from .paths import ROOT,assert_output
from .prepare import emit_split,downsample
from .utils import sha256,write_json
PACKAGE=Path(__file__).resolve().parents[1]


def read(path):
 with Path(path).open(newline='') as f:return list(csv.DictReader(f))

def write_csv(path,rows):
 assert_output(path);path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def oem(raw,out):
 raw=Path(raw).resolve();out=assert_output(out)
 if not raw.is_dir():raise FileNotFoundError(raw)
 source=PACKAGE/'manifests';inputs={};grouped={}
 for split,coordinate_split in [('train','train'),('val','validation'),('test','test')]:
  ids=read(source/f'oem_building/{split}_ids.csv');coords=read(source/f'oem/{coordinate_split}_manifest.csv')
  if len(ids)!=len(coords):raise ValueError('Source identifiers and coordinate counts differ')
  grouped[split]=[(dict(row,original_split=split),coord) for row,coord in zip(ids,coords,strict=True)]
  inputs[split]={'ids_sha256':sha256(source/f'oem_building/{split}_ids.csv'),'coordinates_sha256':sha256(source/f'oem/{coordinate_split}_manifest.csv')}
 validation_regions=sorted({r['region'] for r,c in grouped['val']},key=lambda r:hashlib.sha256(('AgriPSMNet-calibration-v1:'+r).encode()).hexdigest())
 if len(validation_regions)!=15:raise ValueError('Expected the 15 inherited OEM validation regions')
 tune=set(validation_regions[:5]);cal=set(validation_regions[5:])
 original_val=grouped.pop('val');grouped['val']=[x for x in original_val if x[0]['region'] in tune];grouped['cal']=[x for x in original_val if x[0]['region'] in cal]
 region_sets={s:{r['region'] for r,c in rows} for s,rows in grouped.items()}
 for i,a in enumerate(region_sets):
  for b in list(region_sets)[i+1:]:
   if region_sets[a]&region_sets[b]:raise ValueError(f'Geographic overlap: {a}/{b}')
 out.mkdir(parents=True,exist_ok=True)
 protocol=dict(target='agriculture',scale=4,class_index=7,valid_indices=list(range(1,9)),invalid_indices=[0],geography={k:sorted(v) for k,v in region_sets.items()},split_rule='original training and test; 5 original validation regions for selection and temperature, 10 for independent regional calibration',source_inputs=inputs,purpose='formal',spatial_sampling='original fixed coordinates',area_sampling='separate nonoverlapping coverage required')
 protocol_path=out/'protocol.json'
 if protocol_path.exists() and json.loads(protocol_path.read_text())!=protocol:raise ValueError('Data protocol differs; choose a new directory')
 write_json(protocol_path,protocol)
 records={};geometries={}
 for split,pairs in grouped.items():
  rows=[dict(row,split=split) for row,c in pairs];coords={r['crop_id']:c for r,c in pairs}
  manifest=out/f'manifests/{split}.csv';write_csv(manifest,rows)
  cache={'path':None}
  def loader(row):
   c=coords[row['crop_id']];ip=Path(c['rgb_path']);yp=Path(c['label_path'])
   if ip.parts[0]==raw.name:ip=Path(*ip.parts[1:])
   if yp.parts[0]==raw.name:yp=Path(*yp.parts[1:])
   path=raw/ip
   if cache['path']!=path:
    rgb=np.array(Image.open(path).convert('RGB'));mask=np.array(Image.open(raw/yp))
    if mask.ndim!=2 or rgb.shape[:2]!=mask.shape:raise ValueError(f'Image/mask geometry differs: {path}')
    cache.update(path=path,rgb=rgb,mask=mask)
    if row['scene_id'] not in geometries:
     import rasterio
     with rasterio.open(path) as ds:
      transform=tuple(ds.transform);crs=str(ds.crs) if ds.crs else None
      pixel_area=abs(ds.transform.a*ds.transform.e-ds.transform.b*ds.transform.d) if ds.crs and ds.crs.is_projected else None
      units=ds.crs.linear_units if ds.crs and ds.crs.is_projected else None
      geometries[row['scene_id']]=dict(width=ds.width,height=ds.height,crs=crs,transform=transform,pixel_area=pixel_area,linear_units=units)
   y,x=int(c['top']),int(c['left']);label=cache['mask'][y:y+128,x:x+128]
   if label.shape!=(128,128) or not np.isin(label,range(1,9)).all():raise ValueError(f'Unknown/incomplete labels in crop {row["crop_id"]}')
   return downsample(cache['rgb'][y:y+128,x:x+128]),(label==7).astype('uint8')
  records[split]=emit_split(out,split,rows,loader,manifest)
 write_json(out/'geometries.json',geometries)
 meta=dict(protocol,splits=records,geometries_sha256=sha256(out/'geometries.json'))
 write_json(out/'dataset_meta.json',meta)
 print('OEM_AGRICULTURE_READY',json.dumps({s:r['crops'] for s,r in records.items()}),flush=True)
 return out


def smoke(source,out):
 out=assert_output(out);out.mkdir(parents=True,exist_ok=True)
 x=np.load(source/'train_x.npy',mmap_mode='r');y=np.load(source/'train_y.npy',mmap_mode='r');ids=read(source/'train_ids.csv')
 by_region={}
 for i,row in enumerate(ids):by_region.setdefault(row['region'],[]).append(i)
 eligible=[]
 for region,indices in sorted(by_region.items()):
  indices=indices[:32];mask=np.asarray(y[indices]);n=mask.reshape(-1,32,4,32,4).sum((2,4));mixed=int(((n>0)&(n<16)).sum())
  if len(indices)>=8 and mixed>=64:eligible.append((region,indices,mixed))
 if len(eligible)<3:raise ValueError('Need three nonoverlapping training regions for a meaningful smoke check')
 summaries={}
 for split,(region,indices,mixed) in zip(['train','val','test'],eligible[:3],strict=True):
  np.save(out/f'{split}_x.npy',np.asarray(x[indices]));np.save(out/f'{split}_y.npy',np.asarray(y[indices]))
  rows=[dict(ids[i],split=split) for i in indices];write_csv(out/f'{split}_ids.csv',rows)
  summaries[split]=dict(crops=len(indices),region=region,mixed_blocks=mixed)
 write_json(out/'dataset_meta.json',dict(target='agriculture',scale=4,purpose='engineering_smoke_not_formal_results',source='original training geography only',splits=summaries))
 print('AGRICULTURE_SMOKE_DATA',json.dumps(summaries),flush=True)


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',choices=['oem'],default='oem')
 p.add_argument('--oem-raw',type=Path,default=Path('/data/OEM_FineDual_v6/raw/OpenEarthMap_wo_xBD'))
 p.add_argument('--output',type=Path,default=ROOT/'data/oem_v1');p.add_argument('--make-smoke',action='store_true')
 a=p.parse_args();data=oem(a.oem_raw,a.output)
 if a.make_smoke:smoke(data,ROOT/'data/oem_smoke')

if __name__=='__main__':main()
