"""Prepare the geographically grouped GF-2 validation cohort."""
import argparse,csv,hashlib,json,subprocess,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from PIL import Image
R=Path(__file__).resolve().parents[1];A=R/'audit/fbp_geographic_transfer_20261106';D=R/'data/fbp_geographic_v2';RAW=D/'raw'
Image.MAX_IMAGE_PIXELS=150_000_000

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()

def download(row,kind):
 name=row['name' if kind=='image' else 'label_name'];key=row[kind+'_id'];dest=RAW/name
 old=R/'data/fbp_scene_retrain_v1/raw'/name
 if old.exists():return old
 if dest.exists():return dest
 part=dest.with_suffix(dest.suffix+'.partial')
 url=f'https://drive.usercontent.google.com/download?id={key}&export=download&confirm=t'
 subprocess.run(['curl','--http1.1','-L','--fail','--retry','4','--retry-all-errors','--max-time','1800','-C','-','-sS',url,'-o',str(part)],check=True)
 with part.open('rb') as f:head=f.read(8)
 assert head[:4]==b'II*\x00' if kind=='image' else head==b'\x89PNG\r\n\x1a\n'
 part.replace(dest);return dest

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--split',choices=['train','val','confirmation'],default='val');args=ap.parse_args();split=args.split
 protocol=json.loads((A/'protocol.json').read_text());manifest=json.loads((A/'scene_manifest.json').read_text())
 assert protocol['geographic_split_manifest_sha256']==sha(A/'scene_manifest.json')
 if split=='confirmation':
  locked=json.loads((A/'confirmation_lock.json').read_text());assert locked['protocol_sha256']==sha(A/'protocol.json') and locked['frozen']
 D.mkdir(parents=True,exist_ok=True);RAW.mkdir(exist_ok=True)
 marker=A/f'{split}_preparation.json'
 if marker.exists():
  old=json.loads(marker.read_text());assert old['complete'] and old['manifest_sha256']==sha(A/'scene_manifest.json') and old['source_sha256']==sha(__file__)
  for name,h in old['arrays_sha256'].items():assert sha(D/name)==h
  print('DATA_REUSE',split,flush=True);return
 scenes=manifest['splits'][split]
 with ThreadPoolExecutor(max_workers=4) as pool:
  futures={(row['name'],kind):pool.submit(download,row,kind) for row in scenes for kind in ['image','label']}
  files={key:f.result() for key,f in futures.items()}
 xs=[];ys=[];ids=[];summaries=[];rawhashes={};started=time.monotonic()
 for row in scenes:
  name=row['name'];ip=files[(name,'image')];lp=files[(name,'label')]
  with Image.open(ip) as image:
   assert image.mode=='CMYK' and list(image.size)==row['size'];pixels=np.asarray(image).copy()
  with Image.open(lp) as label:labels=np.asarray(label).copy()
  assert pixels.shape==(*labels.shape,4) and pixels.dtype==labels.dtype==np.uint8
  nrows=nmixed=active=0
  for top in range(0,labels.shape[0]-127,128):
   for left in range(0,labels.shape[1]-127,128):
    tile=labels[top:top+128,left:left+128]
    if not ((tile>=1)&(tile<=24)).all():continue
    truth=np.isin(tile,[2,3,4,5]).astype(np.uint8);counts=truth.reshape(32,4,32,4).sum((1,3));mixed=int(((counts>0)&(counts<16)).sum())
    rgb=pixels[top:top+128,left:left+128,1:4].reshape(32,4,32,4,3).mean((1,3)).astype(np.float32)/255.
    xs.append(rgb);ys.append(truth);ids.append(dict(crop_id=f'{name}:{top}:{left}',scene_id=name,region=row['region'],split=split,top=top,left=left,mixed_cells=mixed))
    nrows+=1;nmixed+=mixed;active+=int(mixed>0)
  assert nrows>0,(name,'no valid crops')
  summaries.append(dict(scene=name,region=row['region'],crops=nrows,mixed_cells=nmixed,mixed_crops=active))
  rawhashes[str(ip.relative_to(R))]=sha(ip);rawhashes[str(lp.relative_to(R))]=sha(lp)
  print(json.dumps(dict(stage='prepare',split=split,**summaries[-1],seconds=time.monotonic()-started)),flush=True)
 x=np.stack(xs);y=np.stack(ys);assert x.shape==(len(ids),32,32,3) and y.shape==(len(ids),128,128)
 for suffix,value in [('x',x),('y',y)]:
  with (D/f'{split}_{suffix}.npy.partial').open('wb') as f:np.save(f,value)
  (D/f'{split}_{suffix}.npy.partial').replace(D/f'{split}_{suffix}.npy')
 with (D/f'{split}_ids.csv.partial').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=ids[0]);w.writeheader();w.writerows(ids)
 (D/f'{split}_ids.csv.partial').replace(D/f'{split}_ids.csv')
 result=dict(complete=True,split=split,crops=len(ids),regions=len({i['region'] for i in ids}),scenes=len(scenes),mixed_cells=sum(i['mixed_cells'] for i in ids),mixed_crops=sum(int(i['mixed_cells'])>0 for i in ids),per_scene=summaries,arrays_sha256={f'{split}_{suffix}':sha(D/f'{split}_{suffix}') for suffix in ['x.npy','y.npy','ids.csv']},raw_sha256=rawhashes,protocol_sha256=sha(A/'protocol.json'),manifest_sha256=sha(A/'scene_manifest.json'),source_sha256=sha(__file__),confirmation_labels_read=split=='confirmation')
 marker.write_text(json.dumps(result,indent=2)+'\n');print('PREPARATION_COMPLETE',split,len(ids),flush=True)
if __name__=='__main__':main()
