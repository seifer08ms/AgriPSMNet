"""Freeze the complete confirmation panel before accessing the reserved outcomes."""
import argparse,csv,hashlib,json,time,subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
from agripsmnet.paths import ROOT
from agripsmnet.utils import sha256,write_json
A=ROOT/'audit/reviewer_experiments_20261128';G=ROOT/'audit/fbp_geographic_transfer_20261106';D=ROOT/'data/fbp_confirmation_r1_v1'
Image.MAX_IMAGE_PIXELS=150_000_000

def lock():
 from scripts.revision_eval_20261128 import PANEL,paths
 old=json.loads((A/'protocol.json').read_text());inventory=json.loads((A/'inventory.json').read_text());manifest=json.loads((G/'scene_manifest.json').read_text())
 assert not inventory['confirmation_existing_files'] and not inventory['confirmation_markers']
 checkpoints={}
 for seed in [17,42,73]:
  for method in PANEL:
   for p in paths('fbp_confirmation',seed,method):
    rel=str(p.relative_to(ROOT));h=sha256(p);assert h==old['checkpoints'][rel];checkpoints[rel]=h
 p=dict(frozen=True,time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),protocol_sha256=sha256(A/'protocol.json'),geographic_protocol_sha256=sha256(G/'protocol.json'),manifest_sha256=sha256(G/'scene_manifest.json'),source='AI4Boundaries',primary='agripsmnet/eight/marginal',seeds=[17,42,73],panel=PANEL+['hard','ps_srm','l2_srm'],checkpoints=checkpoints,preprocessing='Valid nonoverlapping 128x128 windows; positive labels2-5; all labels1-24 required. Stored RGB channels1,2,3 /255, 4x4 area mean; counts from labels.',sampling={'mixed_crops_per_scene':64,'pure_crops_per_scene':8,'selection_salt':'gf2-difficult-scout-v1:','rule':'Apply the previously used validation-cohort quotas and hash ordering separately in each of all15 reserved scenes, before inference. Retain all eligible cells within sampled tiles. Report available support per scene/group.'},scenes=15,groups=12,selection='No source, checkpoint, threshold, decoder, or hyperparameter changes based on confirmation outcomes. Original and matched inference conditions all reported.',access_audit='No reserved scene images or labels in the four recorded GF2 raw-data roots at inventory time; no confirmation markers. Historical split verification records excluded prior pilot geography and no label access. This audits the recorded project workflow.',sources={str(p.relative_to(ROOT)):sha256(p) for p in [Path(__file__),ROOT/'scripts/revision_eval_20261128.py',ROOT/'scripts/revision_classical_20261128.py',ROOT/'scripts/prepare_fbp_geographic_transfer.py']})
 dest=A/'confirmation_lock.json'
 if dest.exists():
  old=json.loads(dest.read_text());p['time_utc']=old['time_utc'];assert p==old
 else:write_json(dest,p)
 print('CONFIRMATION_LOCKED',len(checkpoints),flush=True)

def prepare():
 from scripts import prepare_fbp_geographic_transfer as prep
 p=json.loads((A/'confirmation_lock.json').read_text());assert p['frozen'] and p['sources']['scripts/revision_confirmation_20261128.py']==sha256(__file__)
 assert p['manifest_sha256']==sha256(G/'scene_manifest.json')
 marker=A/'confirmation_preparation.json'
 if marker.exists():assert json.loads(marker.read_text())['complete'];return
 scenes=json.loads((G/'scene_manifest.json').read_text())['splits']['confirmation'];D.mkdir(parents=True,exist_ok=True);(D/'raw').mkdir(exist_ok=True);prep.RAW=D/'raw'
 write_json(A/'confirmation_access_started.json',dict(time_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),lock_sha256=sha256(A/'confirmation_lock.json')))
 with ThreadPoolExecutor(max_workers=4) as pool:
  fut={(s['name'],kind):pool.submit(prep.download,s,kind) for s in scenes for kind in ['image','label']}
  files={k:v.result() for k,v in fut.items()}
 xs=[];ys=[];ids=[];support=[];rawhashes={};sampling=p['sampling']
 for s in scenes:
  ip,lp=[files[(s['name'],k)] for k in ['image','label']]
  with Image.open(ip) as im:assert im.mode=='CMYK' and list(im.size)==s['size'];pixels=np.array(im)
  with Image.open(lp) as im:labels=np.array(im)
  assert pixels.shape==(*labels.shape,4)
  eligible=[]
  for top in range(0,labels.shape[0]-127,128):
   for left in range(0,labels.shape[1]-127,128):
    tile=labels[top:top+128,left:left+128]
    if not ((tile>=1)&(tile<=24)).all():continue
    truth=np.isin(tile,[2,3,4,5]);n=truth.reshape(32,4,32,4).sum((1,3));mix=int(((n>0)&(n<16)).sum());key=f"{s['name']}:{top}:{left}"
    eligible.append(dict(crop_id=key,scene_id=s['name'],region=s['region'],split='confirmation',top=top,left=left,mixed_cells=mix,rank=hashlib.sha256((sampling['selection_salt']+key).encode()).hexdigest()))
  chosen=[]
  for mixed,key in [(True,'mixed_crops_per_scene'),(False,'pure_crops_per_scene')]:chosen+=sorted([r for r in eligible if (r['mixed_cells']>0)==mixed],key=lambda r:r['rank'])[:sampling[key]]
  chosen.sort(key=lambda r:(r['top'],r['left']));assert chosen
  for row in chosen:
   t,l=row['top'],row['left'];ys.append(np.isin(labels[t:t+128,l:l+128],[2,3,4,5]).astype('uint8'));xs.append(pixels[t:t+128,l:l+128,1:4].reshape(32,4,32,4,3).mean((1,3)).astype('float32')/255);ids.append(row)
  support.append(dict(scene=s['name'],region=s['region'],eligible=len(eligible),eligible_mixed=sum(r['mixed_cells']>0 for r in eligible),selected=len(chosen),selected_mixed=sum(r['mixed_cells']>0 for r in chosen),mixed_cells=sum(r['mixed_cells'] for r in chosen)))
  for f in [ip,lp]:rawhashes[str(f.relative_to(ROOT))]=sha256(f)
  print('CONFIRMATION_PREPARED_SCENE',support[-1],flush=True)
 for suffix,arr in [('x',np.stack(xs)),('y',np.stack(ys))]:np.save(D/f'test_{suffix}.npy',arr)
 with (D/'test_ids.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=ids[0]);w.writeheader();w.writerows(ids)
 write_json(marker,dict(complete=True,lock_sha256=sha256(A/'confirmation_lock.json'),per_scene=support,crops=len(ids),scenes=len(scenes),groups=len({r['region'] for r in ids}),raw_sha256=rawhashes,arrays_sha256={str((D/n).relative_to(ROOT)):sha256(D/n) for n in ['test_x.npy','test_y.npy','test_ids.csv']}))

def evaluate(seed,method):
 from scripts import revision_eval_20261128 as e
 p=json.loads((A/'confirmation_lock.json').read_text());assert p['frozen'];data=json.loads((A/'confirmation_preparation.json').read_text());assert data['complete'] and data['lock_sha256']==sha256(A/'confirmation_lock.json')
 for name,h in data['arrays_sha256'].items():assert sha256(ROOT/name)==h
 e.data_path=lambda ds:(D,'test')
 if method in ['hard','ps_srm','l2_srm']:
  from scripts import revision_classical_20261128 as c
  c.data_path=e.data_path;c.evaluate('fbp_confirmation',seed,method)
 else:e.evaluate('fbp_confirmation',seed,method,'clean')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['lock','prepare','evaluate']);p.add_argument('--seed',type=int);p.add_argument('--method');a=p.parse_args()
 if a.action=='lock':lock()
 elif a.action=='prepare':prepare()
 else:evaluate(a.seed,a.method)
