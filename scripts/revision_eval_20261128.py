"""Reviewer-requested frozen inference experiments; no model selection on test outcomes."""
import argparse,csv,gzip,hashlib,json,math,time,importlib
from pathlib import Path
import numpy as np
import torch
from agripsmnet.paths import ROOT
from agripsmnet.utils import configure,sha256,write_json
from agripsmnet.data import load_split,input_batch
from agripsmnet.cross_cell import target_blocks,unfold
from agripsmnet.flair_moe import ContextMoE,FixedCount
from agripsmnet.professional_spm import make_model
from agripsmnet.baseline import METHODS,configure_model
from agripsmnet.iou_refinement import dihedral,undo_dihedral
A=ROOT/'audit/reviewer_experiments_20261128';O=ROOT/'runs/reviewer_experiments_20261128'
ORIENT=[(t,f) for f in [False,True] for t in range(4)]
CONDITIONS={'clean':(0.,0.),'random025':(0.,.025),'random05':(0.,.05),'random10':(0.,.1),'biased20':(.2,.1)}
PANEL=['agripsmnet','jia_mfunet','jia_mfunet_noise','gan_srm']+list(METHODS)

def paths(ds,seed,method):
 source='ai4' if ds.startswith('fbp') else ds;date={'ai4':'20261106','dynamic':'20261105'}[source]
 b=ROOT/f'runs/{source}_training_{date}'
 if method=='agripsmnet':return [b/f'professional/jia_mfunet/seed_{seed}/best.pt',ROOT/f'runs/{source}_context_moe_{date}/seed_{seed}/without_meso/best.pt']
 return [b/f'{"baselines" if method in METHODS else "professional"}/{method}/seed_{seed}/best.pt']

def data_path(ds):
 if ds=='fbp':return ROOT/'data/fbp_difficult_scout_v1','test'
 if ds=='fbp_confirmation':return ROOT/'data/fbp_geographic_v2','confirmation'
 return ROOT/f'data/{ds}_training_v1','test'

def lock():
 inventory=json.loads((A/'inventory.json').read_text())
 p={'seeds':[17,42,73],'datasets':['dynamic','ai4'],'panel':PANEL,'conditions':CONDITIONS,'perturbation':'Per crop standard normal draws keyed only by crop ID and replicate (model seed); common to all methods and nested across levels. Clip fractions to [0,1], count=floor(16*f+0.5). Input fraction remains continuous; support uses rounded count. Reference mixed-cell mask is fixed.','orientation':'All learned models: one and eight outer probability views on clean input. Uncertainty: one view for comparison networks; AgriPSMNet one and eight views. AgriPSMNet has native plus eight inner encoder calls in both modes.','decoders':'Marginal top-count and MAP of the same aligned complete-configuration distribution for AgriPSMNet; stable top-count for comparison models; original threshold scores additionally retained for fraction-only networks.','nll':'Reference count mismatch gives infinite NLL; report infeasible rate and finite matched-count subtotal without substituting an epsilon.','checkpoints':inventory['checkpoints'],'data':inventory['data'],'sources':{p:sha256(ROOT/p) for p in ['scripts/revision_eval_20261128.py','code/agripsmnet/flair_moe.py','code/agripsmnet/data.py','code/agripsmnet/professional_spm.py']},'primary_unchanged':'AI4-fitted without_meso, D4, marginal top-count, seeds17/42/73. Confirmation last; no selection from additional test scores.'}
 dest=A/'protocol.json'
 if dest.exists():assert json.loads(dest.read_text())==p
 else:write_json(dest,p)
 print('LOCKED',len(p['checkpoints']),flush=True)

def load_models(ds,seed,method,device):
 protocol=json.loads((A/'protocol.json').read_text());ps=paths(ds,seed,method)
 for p in ps:assert sha256(p)==protocol['checkpoints'][str(p.relative_to(ROOT))]
 if method=='agripsmnet':nets=[make_model('jia_mfunet'),ContextMoE('without_meso')]
 elif method in METHODS:
  configure_model('agriculture',method)
  from models import ModelForOEM
  net=ModelForOEM(method).to(device).eval()
  with torch.no_grad():net(torch.zeros(1,3,32,32,device=device),torch.zeros(1,1,32,32,device=device))
  nets=[net]
 else:nets=[make_model('gan_srm' if method=='gan_srm' else 'jia_mfunet')]
 for net,p in zip(nets,ps):net.to(device).eval().requires_grad_(False);net.load_state_dict(torch.load(p,map_location=device,weights_only=True)['model'])
 return nets

def perturb(n,identities,seed,condition):
 mean,std=CONDITIONS[condition];f=n.float()/16
 if condition=='clean':return f,n
 arrays=[]
 for row in identities:
  key=int.from_bytes(hashlib.sha256(f"r1-fraction/{seed}/{row['crop_id']}".encode()).digest()[:8],'little')
  arrays.append(np.random.default_rng(key).standard_normal((1,32,32)))
 eps=torch.as_tensor(np.stack(arrays),device=n.device,dtype=f.dtype)
 f=(f+mean+std*eps).clamp(0,1);return f,(f*16+.5).floor().long()

def top_count(mu,n):
 order=mu.argsort(dim=1,descending=True,stable=True);p=torch.zeros_like(mu,dtype=torch.bool)
 return p.scatter(1,order,torch.arange(16,device=n.device)[None]<n.flatten()[:,None])

def align_cells(v,turn,flip):
 b=len(v)//1024;last=v.shape[1:];channels=math.prod(last) if last else 1
 q=v.reshape(b,32,32,channels).permute(0,3,1,2)
 return undo_dihedral(q,turn,flip).permute(0,2,3,1).reshape((len(v),)+last)

@torch.no_grad()
def views(nets,method,rgb,f,n,orientations=8):
 out=[];gate=[]
 if method=='agripsmnet':
  spatial,net=nets;native=spatial(f)[:,0];symmetric=torch.zeros_like(native,dtype=torch.float64)
  for t,h in ORIENT:symmetric+=undo_dihedral(spatial(dihedral(f,t,h))[:,0],t,h).double()/8
  symmetric=symmetric.float()
  for t,h in ORIENT[:orientations]:
   ri,fi,ai,bi=[dihedral(q,t,h) for q in [rgb,f,native,symmetric]]
   p=net(ri,fi*16,ai,bi);p={k:align_cells(v,t,h) for k,v in p.items()}
   out.append((p,align_cells(target_blocks(ai),t,h),align_cells(target_blocks(bi),t,h),t,h));gate.append(p['logw'].exp())
 else:
  for t,h in ORIENT[:orientations]:
   fi=dihedral(f,t,h)
   logits=nets[0](dihedral(rgb,t,h),fi) if method in METHODS else nets[0](fi)
   if logits.ndim==4:logits=logits[:,0]
   out.append((None,align_cells(target_blocks(logits),t,h),None,t,h))
 return out,torch.stack(gate).mean(0) if gate else None

@torch.no_grad()
def distributions(vs,n,target,exact,include_map=True):
 nf=n.flatten();truth=target_blocks(target);true_n=truth.sum(1).long();pure=(nf==16).double()[:,None].expand(-1,16)
 mu1=pure.clone();mu8=pure.clone();map1=pure.bool().clone();map8=pure.bool().clone()
 nll1=torch.where(nf==true_n,0.,torch.inf).double();nll8=nll1.clone()
 for ix,z,edge,codes in exact.groups(nf,chunk=128):
  prob=None;first=None
  for j,(params,a,b,t,h) in enumerate(vs):
   if t==0 and not h:zt,et=z,edge
   else:
    zt=dihedral(z.reshape(-1,4,4),t,h).reshape(-1,16)
    q=zt.reshape(-1,2,2,2,2).sum((2,4)).reshape(-1,4)/4
    import itertools
    et=torch.cat([(zt[:,exact.a]-zt[:,exact.b]).abs(),torch.stack([(q[:,i]-q[:,k]).square() for i,k in itertools.combinations(range(4),2)],1)],1)
   lp=(a[ix].double()@zt.T).log_softmax(1) if params is None else exact.logprob(params,a,b,ix,zt,et)
   if first is None:first=lp;prob=lp.exp()/len(vs)
   else:prob.add_(lp.exp(),alpha=1/len(vs))
  assert (prob.sum(1)-1).abs().max()<1e-9
  mu1[ix]=first.exp()@z;mu8[ix]=prob@z
  if include_map:map1[ix]=z[first.argmax(1)].bool();map8[ix]=z[prob.argmax(1)].bool()
  match=true_n[ix]==nf[ix]
  if match.any():
   ii=ix[match];code=(truth[ii].long()*exact.power).sum(1);pos=torch.searchsorted(codes,code);assert torch.equal(codes[pos],code)
   nll1[ii]=-first[match].gather(1,pos[:,None])[:,0]
   nll8[ii]=-prob[match].gather(1,pos[:,None])[:,0].log()
 result={}
 for label,mu,mp,nll in [('single',mu1,map1,nll1),('eight',mu8,map8,nll8)]:
  assert (mu.sum(1)-nf).abs().max()<1e-8
  result[label]={'mu':mu,'pred':top_count(mu,n),'map':mp,'nll':nll}
 return result


@torch.no_grad()
def unary_distributions(vs,n,target):
 # Preserve the comparison architectures' coefficient-DP implementation.
 configure_model('agriculture','buildformer')
 from exact_count import blocks,log_partition,marginals
 truth=target_blocks(target);nf=n.flatten();surrogate=unfold((torch.arange(16,device=n.device)[None]<nf[:,None]).float())[:,None]
 mus=[];lps=[];first_scores=None
 for _,a,_,turn,flip in vs:
  scores=undo_dihedral(a.reshape(-1,4,4),turn,flip).reshape(-1,16)
  logits=unfold(scores)[:,None]
  if first_scores is None:first_scores=scores
  mus.append(target_blocks(marginals(logits,surrogate)[:,0]).double())
  lp=(scores*truth).sum(1)-log_partition(blocks(logits),n.reshape(len(n),-1)).flatten()
  lp=torch.where(truth.sum(1).long()==nf,lp,torch.full_like(lp,-torch.inf));lps.append(lp.double())
 out={}
 for label,mu,lp in [('single',mus[0],lps[0]),('eight',torch.stack(mus).mean(0),torch.logsumexp(torch.stack(lps),0)-math.log(len(vs)))]:
  pred=top_count(first_scores if label=='single' else mu,n)
  out[label]={'mu':mu,'pred':pred,'map':pred,'nll':-lp}
 return out

def score(identity,y,p,nll,counts,f,nref):
 y=np.asarray(y,bool);p=np.asarray(p,bool);yb=y.reshape(32,4,32,4).transpose(0,2,1,3).reshape(32,32,16);pb=p.reshape(32,4,32,4).transpose(0,2,1,3).reshape(32,32,16)
 mixed=(nref>0)&(nref<16);a=yb[mixed];b=pb[mixed]
 yt=np.r_[(y[1:]!=y[:-1]).ravel(),(y[:,1:]!=y[:,:-1]).ravel()];pt=np.r_[(p[1:]!=p[:-1]).ravel(),(p[:,1:]!=p[:,:-1]).ravel()]
 finite=np.isfinite(nll)&mixed;err=(f-nref/16)
 return dict(crop_id=identity['crop_id'],region=identity['region'],mixed_cells=int(mixed.sum()),tp=int((a&b).sum()),fp=int((~a&b).sum()),fn=int((a&~b).sum()),exact=int((a==b).all(1).sum()),edge_tp=int((yt&pt).sum()),edge_fp=int((~yt&pt).sum()),edge_fn=int((yt&~pt).sum()),nll_finite_sum=float(nll[finite].sum()),nll_infinite_cells=int((~np.isfinite(nll)&mixed).sum()),count_abs_error=int(np.abs(counts-nref).sum()),count_correct=int((counts==nref).sum()),cells=int(nref.size),decoded_count_error_max=int(np.abs(pb.sum(-1)-counts).max()),fraction_error_sum=float(err.sum()),fraction_squared_error_sum=float((err**2).sum()))

def pooled(rows):
 total=lambda k:sum(r[k] for r in rows);tp,fp,fn=[total(k) for k in ['tp','fp','fn']];n=total('mixed_cells');inf=total('nll_infinite_cells');cells=total('cells');et,ef,en=[total(k) for k in ['edge_tp','edge_fp','edge_fn']]
 return dict(crops=len(rows),mixed_cells=n,IoU=tp/(tp+fp+fn) if tp+fp+fn else None,F1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,EMR=total('exact')/n if n else None,TEF1=2*et/(2*et+ef+en) if 2*et+ef+en else None,NLL=total('nll_finite_sum')/n if n and not inf else None,NLL_is_infinite=bool(inf),infeasible_rate=inf/n if n else None,matched_count_NLL=total('nll_finite_sum')/(n-inf) if n>inf else None,count_MAE=total('count_abs_error')/cells,count_accuracy=total('count_correct')/cells,decoded_count_error_max=max(r['decoded_count_error_max'] for r in rows),realized_fraction_bias=total('fraction_error_sum')/cells,realized_fraction_RMSE=math.sqrt(total('fraction_squared_error_sum')/cells))

def save_results(folder,rows,extra):
 with gzip.open(folder/'per_crop.csv.gz','wt',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 keys=sorted({(r['condition'],r['orientation'],r['decoder']) for r in rows});summary={}
 for key in keys:
  group=[r for r in rows if (r['condition'],r['orientation'],r['decoder'])==key]
  summary['/'.join(key)]={'pooled':pooled(group),'per_region':{reg:pooled([r for r in group if r['region']==reg]) for reg in sorted({r['region'] for r in group})}}
 write_json(folder/'summary.json',summary);write_json(folder/'done.json',dict(complete=True,rows=len(rows),per_crop_sha256=sha256(folder/'per_crop.csv.gz'),**extra))

@torch.no_grad()
def evaluate(ds,seed,method,condition):
 protocol=json.loads((A/'protocol.json').read_text());assert protocol['sources']['scripts/revision_eval_20261128.py']==sha256(__file__)
 folder=O/ds/f'seed_{seed}'/method/condition;folder.mkdir(parents=True,exist_ok=True)
 if (folder/'done.json').exists():assert json.loads((folder/'done.json').read_text())['per_crop_sha256']==sha256(folder/'per_crop.csv.gz');return
 device=configure();d,split=data_path(ds);x,y,ids=load_split(d,split);nets=load_models(ds,seed,method,device);exact=FixedCount(device)
 if ds=='fbp_confirmation':assert json.loads((A/'confirmation_lock.json').read_text())['frozen']
 orientations=8 if condition=='clean' or method=='agripsmnet' else 1
 rows=[];gate_sum=torch.zeros(3,device=device,dtype=torch.float64);gate_sq=gate_sum.clone();gate_n=0;start=time.monotonic()
 for startix in range(0,len(ids),4):
  ix=list(range(startix,min(len(ids),startix+4)));ident=[ids[i] for i in ix];rgb,nref,target=input_batch(x[ix],y[ix],device);f,n=perturb(nref,ident,seed,condition)
  vs,gate=views(nets,method,rgb,f,n,orientations);outs=distributions(vs,n,target,exact,True) if method=='agripsmnet' else unary_distributions(vs,n,target)
  if gate is not None:
   g=gate[((nref>0)&(nref<16)).flatten()];gate_sum+=g.sum(0);gate_sq+=(g*g).sum(0);gate_n+=len(g)
  for orient in ['single','eight'][:1 if orientations==1 else 2]:
   r=outs[orient];mu=r['mu'];loss=r['nll'].reshape(-1,32,32).cpu().numpy()
   for decoder in ['marginal','MAP'] if method=='agripsmnet' else ['marginal']:
    pred=unfold(r['map'] if decoder=='MAP' else r['pred']).cpu().numpy()
    for j,i in enumerate(ix):rows.append(dict(condition=condition,orientation=orient,decoder=decoder,**score(ids[i],y[i],pred[j],loss[j],n[j,0].cpu().numpy(),f[j,0].cpu().numpy(),nref[j,0].cpu().numpy())))
  if method not in METHODS and method!='agripsmnet':
   # Original fraction-only binary threshold, retained alongside the count-preserving control.
   pred=unfold(vs[0][1]>=0).cpu().numpy()
   for j,i in enumerate(ix):rows.append(dict(condition=condition,orientation='single',decoder='threshold',**score(ids[i],y[i],pred[j],np.zeros((32,32)),n[j,0].cpu().numpy(),f[j,0].cpu().numpy(),nref[j,0].cpu().numpy())))
  if startix%128==0:print(json.dumps(dict(dataset=ds,seed=seed,method=method,condition=condition,crops=startix,total=len(ids),seconds=time.monotonic()-start)),flush=True)
 gates=None
 if gate_n:
  mean=gate_sum/gate_n;gates={'mixed_cells':gate_n,'mean':mean.tolist(),'SD':(gate_sq/gate_n-mean.square()).clamp_min(0).sqrt().tolist(),'experts':['native','symmetric','contextual'],'orientation_averaged':True}
 save_results(folder,rows,dict(seconds=time.monotonic()-start,gate=gates,protocol_sha256=sha256(A/'protocol.json')))
 print('COMPLETE',ds,seed,method,condition,flush=True)

@torch.no_grad()
def smoke():
 from scripts.diagnose_flair2_d4 import predict
 device=configure();exact=FixedCount(device);reports=[]
 for ds in ['dynamic','ai4']:
  x,y,ids=load_split(ROOT/f'data/{ds}_training_v1','val');ix=[i for i,r in enumerate(ids) if int(r['mixed_cells'])>0][:2]
  nets=load_models(ds,42,'agripsmnet',device);rgb,n,t=input_batch(x[ix],y[ix],device);f=n.float()/16
  vs,g=views(nets,'agripsmnet',rgb,f,n,8);out=distributions(vs,n,t,exact)
  native=unfold(vs[0][1]);symmetric=unfold(vs[0][2]);ref=predict(nets[1],rgb,n,t,native,symmetric,exact)
  errors={}
  for key,r in zip(['single','eight'],ref):
   errors[key+'_mu']=float((r['mu']-out[key]['mu']).abs().max());errors[key+'_nll']=float((r['nll']-out[key]['nll']).abs().max())
   assert errors[key+'_mu']<1e-9 and errors[key+'_nll']<1e-8,errors
   assert torch.equal(r['pred'],out[key]['pred']);assert torch.equal(out[key]['map'].sum(1),n.flatten())
  # Rotate all inputs and compare the aligned averaged probabilities/MAP score behavior.
  rr,ff,nn,tt,aa,bb=[dihedral(q,1,True) for q in [rgb,f,n,t,native,symmetric]]
  vv=[]
  for turn,flip in ORIENT:
   ri,fi,ai,bi=[dihedral(q,turn,flip) for q in [rr,ff,aa,bb]]
   pp=nets[1](ri,fi*16,ai,bi);pp={k:align_cells(v,turn,flip) for k,v in pp.items()}
   vv.append((pp,align_cells(target_blocks(ai),turn,flip),align_cells(target_blocks(bi),turn,flip),turn,flip))
  rot=distributions(vv,nn,tt,exact)
  error=float((undo_dihedral(unfold(rot['eight']['mu']),1,True)-unfold(out['eight']['mu'])).abs().max());assert error<1e-6,error
  fn,nn=perturb(n,[ids[i] for i in ix],42,'biased20');vv,_=views(nets,'agripsmnet',rgb,fn,nn,1);noisy=distributions(vv,nn,t,exact)
  assert torch.equal(torch.isinf(noisy['single']['nll']),nn.flatten()!=n.flatten())
  # Changing target arrangements cannot change marginals or MAP.
  alt=unfold(target_blocks(t).roll(1,1));altout=distributions(vs,n,alt,exact)
  assert torch.equal(altout['eight']['map'],out['eight']['map']) and torch.equal(altout['eight']['mu'],out['eight']['mu'])
  reports.append(dict(dataset=ds,original_replay_errors=errors,d4_equivariance_error=error,count_mismatch_infinite_nll=True,label_independence=True))
 # Independently check the coefficient-DP comparison path against enumeration.
 nets=load_models('ai4',42,'buildformer',device);rgb,n,t=input_batch(x[ix[:1]],y[ix[:1]],device);f=n.float()/16
 vs,_=views(nets,'buildformer',rgb,f,n,8);dp=unary_distributions(vs,n,t);enum=distributions(vs,n,t,exact)
 dp_errors={k:float((dp[k]['mu']-enum[k]['mu']).abs().max()) for k in ['single','eight']}
 assert max(dp_errors.values())<2e-5,dp_errors
 write_json(A/'smoke.json',dict(passed=True,reports=reports,baseline_dp_mu_errors=dp_errors,source_sha256=sha256(__file__)));print('SMOKE_PASSED',reports,dp_errors,flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['lock','smoke','evaluate']);p.add_argument('--dataset');p.add_argument('--seed',type=int);p.add_argument('--method');p.add_argument('--condition',default='clean');a=p.parse_args()
 if a.action=='lock':lock()
 elif a.action=='smoke':smoke()
 else:
  assert json.loads((A/'smoke.json').read_text())['passed'];evaluate(a.dataset,a.seed,a.method,a.condition)
