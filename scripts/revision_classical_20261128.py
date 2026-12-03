"""Original classical reconstructions with an explicit fixed-count projection control."""
import argparse,hashlib,json,time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.ndimage import uniform_filter
from agripsmnet.paths import ROOT
from agripsmnet.utils import write_json
from agripsmnet.data import load_split
from agripsmnet.classical_spm import pixel_swapping,l2_regularization
from scripts.revision_eval_20261128 import data_path,score,save_results,O

def evaluate(ds,seed,method):
 folder=O/ds/f'seed_{seed}'/method/'clean';folder.mkdir(parents=True,exist_ok=True)
 if (folder/'done.json').exists():return
 d,split=data_path(ds);x,y,ids=load_split(d,split);start=time.monotonic()
 def run(i):
  truth=y[i];n=truth.reshape(32,4,32,4).sum((1,3)).astype('int64');f=n/16
  key=(seed+int.from_bytes(hashlib.sha256(ids[i]['crop_id'].encode()).digest()[:4],'little'))%(2**31-1000)
  if method=='hard':pred=np.repeat(np.repeat(f>=.5,4,0),4,1)
  elif method=='ps_srm':pred,_=pixel_swapping(n,key,iterations=120)
  else:pred,_=l2_regularization(f,key,iterations=120)
  pb=pred.reshape(32,4,32,4).transpose(0,2,1,3).reshape(-1,16)
  # Minimal projection: retain positives before negatives, stable row-major ties.
  order=np.argsort(-pb.astype('int8'),axis=1,kind='stable');p=np.zeros_like(pb,bool)
  np.put_along_axis(p,order,np.arange(16)[None]<n.reshape(-1,1),axis=1)
  proj=p.reshape(32,32,4,4).transpose(0,2,1,3).reshape(128,128)
  rows=[]
  for name,z in [('original',pred),('fixed_count',proj)]:rows.append(dict(condition='clean',orientation='single',decoder=name,**score(ids[i],truth,z,np.zeros((32,32)),n,f,n)))
  return rows
 # Numba kernels release the GIL; all jobs preserve their per-crop random seeds.
 with ThreadPoolExecutor(max_workers=8) as pool:
  rows=[]
  for i,r in enumerate(pool.map(run,range(len(ids)))):
   rows.extend(r)
   if i%128==0:print(json.dumps(dict(dataset=ds,seed=seed,method=method,crops=i,total=len(ids),seconds=time.monotonic()-start)),flush=True)
 save_results(folder,rows,dict(seconds=time.monotonic()-start,probabilistic_NLL_applicable=False,projection='Original positive sites precede negative sites; row-major ties; exact supplied count.'))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--method',choices=['hard','ps_srm','l2_srm'],required=True);a=p.parse_args();evaluate(a.dataset,a.seed,a.method)
