"""Isolated wall-clock latency and supported-operation FLOPs on fixed validation inputs."""
import json,time,math,argparse,subprocess,sys
import numpy as np
import torch
from agripsmnet.paths import ROOT
from agripsmnet.utils import configure,write_json,sha256
from agripsmnet.data import load_split,input_batch
from agripsmnet.cross_cell import target_blocks,unfold
from agripsmnet.flair_moe import FixedCount
from scripts.revision_eval_20261128 import PANEL,load_models,views,top_count,ORIENT
from agripsmnet.iou_refinement import dihedral,undo_dihedral
from agripsmnet.baseline import METHODS,configure_model
A=ROOT/'audit/reviewer_experiments_20261128'

@torch.no_grad()
def infer(nets,method,rgb,f,n,exact,num_views):
 if method=='agripsmnet':
  spatial,net=nets;native=spatial(f)[:,0];sym=torch.zeros_like(native,dtype=torch.float64)
  for t,h in ORIENT:sym+=undo_dihedral(spatial(dihedral(f,t,h))[:,0],t,h).double()/8
  sym=sym.float();mu=torch.zeros_like(native,dtype=torch.float64)
  for t,h in ORIENT[:num_views]:
   rr,nn,aa,bb=[dihedral(v,t,h) for v in [rgb,n,native,sym]]
   r=exact.predict(net(rr,nn,aa,bb),target_blocks(aa),target_blocks(bb),nn.flatten(),None)
   mu+=undo_dihedral(unfold(r['mu']),t,h)/num_views
  return top_count(target_blocks(mu),n)
 configure_model('agriculture','buildformer')
 from exact_count import marginals
 surrogate=unfold((torch.arange(16,device=n.device)[None]<n.flatten()[:,None]).float())[:,None]
 mu=torch.zeros_like(surrogate,dtype=torch.float64);first=None
 for t,h in ORIENT[:num_views]:
  ff=dihedral(f,t,h);logits=nets[0](dihedral(rgb,t,h),ff) if method in METHODS else nets[0](ff)
  if first is None:first=logits
  mu+=undo_dihedral(marginals(logits,dihedral(surrogate,t,h)),t,h).double()/num_views
 return top_count(target_blocks(first[:,0] if num_views==1 else mu[:,0]),n)

def run_case(dataset,method_name):
 device=configure();exact=FixedCount(device)
 records=json.loads((A/'cost.json').read_text())['records'] if (A/'cost.json').exists() else []
 complete={(r['dataset'],r['method'],r['outer_views']) for r in records}
 for ds in [dataset]:
  x,y,ids=load_split(ROOT/f'data/{ds}_training_v1','val')
  selected=[]
  for mixed in [True,False]:
   candidates=[i for i,r in enumerate(ids) if (int(r['mixed_cells'])>0)==mixed]
   import hashlib
   selected+=sorted(candidates,key=lambda i:hashlib.sha256(('revision-cost:'+ids[i]['crop_id']).encode()).hexdigest())[:8]
  for method in [method_name]:
   if all((ds,method,nv) in complete for nv in [1,8]):continue
   nets=load_models(ds,42,method,device);params=sum(p.numel() for net in nets for p in net.parameters());modelbytes=sum(p.numel()*p.element_size() for net in nets for p in net.parameters())
   for nv in [1,8]:
    if (ds,method,nv) in complete:continue
    durations=[];flops=[];peak=[]
    for i in selected:
     rgb,n,t=input_batch(x[i:i+1],y[i:i+1],device);f=n.float()/16
     for _ in range(3):infer(nets,method,rgb,f,n,exact,nv)
     torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
     times=[]
     for _ in range(5):
      torch.cuda.synchronize();start=time.perf_counter();r=infer(nets,method,rgb,f,n,exact,nv);torch.cuda.synchronize();times.append((time.perf_counter()-start)*1000)
     peak.append(torch.cuda.max_memory_allocated())
     with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],with_flops=True) as prof:infer(nets,method,rgb,f,n,exact,nv);torch.cuda.synchronize()
     count=sum(e.flops for e in prof.key_averages());flops.append(count)
     durations.append({'crop_id':ids[i]['crop_id'],'mixed_cells':int(ids[i]['mixed_cells']),'milliseconds':times,'profiled_FLOPs':count})
     print('COST_TILE',ds,method,nv,len(durations),len(selected),flush=True)
    flat=[v for q in durations for v in q['milliseconds']]
    records.append(dict(dataset=ds,method=method,outer_views=nv,source_sha256=sha256(__file__),parameters=params,parameter_bytes=modelbytes,median_ms=float(np.median(flat)),p90_ms=float(np.percentile(flat,90)),mean_profiled_GFLOPs=float(np.mean(flops)/1e9),max_allocated_MiB=max(peak)/2**20,measurements=durations))
    write_json(A/'cost.json',dict(hardware=torch.cuda.get_device_name(),torch=torch.__version__,cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,batch_size=1,network_precision='float32',configuration_precision='float64 for AgriPSMNet; original float32 coefficient DP for comparison networks',timing='Synchronized device-resident input to final binary decoder; excludes file IO, CPU-to-GPU input transfer, reference scoring; includes all inner and outer encoder passes and exact-count marginal inference. Three warmups and five repeats per tile, up to eight mixed plus eight pure validation tiles chosen by fixed hash.',FLOPs='PyTorch profiler counts supported convolution and matrix-product operations, including exact-count matrix products; nonlinear, softmax, sorting and indexing operations are excluded. This is a supported-operation count, not total instruction count.',source_sha256=sha256(__file__),records=records))
    print('COST',ds,method,nv,params,records[-1]['median_ms'],flush=True)
   del nets;torch.cuda.empty_cache()
def main():
 parser=argparse.ArgumentParser()
 parser.add_argument('--dataset',choices=['dynamic','ai4'])
 parser.add_argument('--method',choices=PANEL)
 args=parser.parse_args()
 if args.dataset or args.method:
  assert args.dataset and args.method
  run_case(args.dataset,args.method)
 else:
  for ds in ['dynamic','ai4']:
   for method in PANEL:
    records=json.loads((A/'cost.json').read_text())['records'] if (A/'cost.json').exists() else []
    keys={(r['dataset'],r['method'],r['outer_views']) for r in records}
    if all((ds,method,nv) in keys for nv in [1,8]):continue
    subprocess.run([sys.executable,'-B','-m','scripts.revision_cost_20261128','--dataset',ds,'--method',method],cwd=ROOT,check=True)
  assert len(json.loads((A/'cost.json').read_text())['records'])==40
if __name__=='__main__':main()
