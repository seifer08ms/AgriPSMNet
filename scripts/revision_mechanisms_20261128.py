"""Matched, retrained single-mechanism removals requested in R2-5."""
import argparse,importlib,json,time
import torch
from agripsmnet.paths import ROOT
from agripsmnet.utils import configure,sha256,write_json,seed_all
from agripsmnet.flair_moe import ContextMoE,FixedCount
from agripsmnet.cross_cell import target_blocks
A=ROOT/'audit/reviewer_experiments_20261128/mechanisms';O=ROOT/'runs/reviewer_experiments_20261128/mechanisms'
VARIANTS=['no_unary','fixed_scale','uniform_gate']
class MechanismContext(ContextMoE):
 def __init__(self,variant):
  super().__init__('without_meso');assert variant in VARIANTS;self.removal=variant
 def forward(self,*args):
  p=super().forward(*args)
  if self.removal=='no_unary':p['delta']=p['delta']*0
  if self.removal=='fixed_scale':p['beta']=p['beta']*0+1
  if self.removal=='uniform_gate':p['logw']=torch.zeros_like(p['logw']).log_softmax(1)
  return p

def lock():
 p={'seeds':[17,42,73],'datasets':['dynamic','ai4'],'variants':VARIANTS,'reference':'Original without_meso checkpoint; identical architecture and frozen spatial encoder, initialization seed, train/val arrays, 40 update epochs, optimizer, augmentations and validation rank selection. Only one mechanism disabled per retrained variant. No selection on test or confirmation.','source_sha256':sha256(__file__),'parent_protocol_sha256':sha256(A.parent/'protocol.json'),'sources':{str(p.relative_to(ROOT)):sha256(p) for p in [ROOT/'scripts/train_dynamic_moe.py',ROOT/'scripts/train_ai4_moe.py',ROOT/'code/agripsmnet/flair_moe.py']}}
 if (A/'protocol.json').exists():assert json.loads((A/'protocol.json').read_text())==p
 else:write_json(A/'protocol.json',p)
 print('MECHANISM_LOCKED',flush=True)

def fit(ds,seed,variant):
 device=configure();trainer=importlib.import_module('scripts.train_'+ds+'_moe');p=json.loads((A/'protocol.json').read_text());assert p['source_sha256']==sha256(__file__)
 train=trainer.cache(seed,'train',device);val=trainer.cache(seed,'val',device)
 # Check the disabled output and its gradient before any updates.
 ix=[i for i,r in enumerate(val['ids']) if int(r['mixed_cells'])>0][:1];rgb,n,y,a,b=trainer.batch(val,ix,device)
 seed_all(seed+8191);net=MechanismContext(variant).to(device);params=net(rgb,n,a,b);exact=FixedCount(device);loss,_=exact.loss(params,target_blocks(a),target_blocks(b),n.flatten(),target_blocks(y));loss.backward()
 grad=net.head.weight.grad
 if variant=='no_unary':assert params['delta'].abs().max()==0 and grad[:16].abs().max()==0
 if variant=='fixed_scale':assert torch.equal(params['beta'],torch.ones_like(params['beta'])) and grad[49].abs().max()==0
 if variant=='uniform_gate':assert (params['logw'].exp()-1/3).abs().max()<1e-12 and grad[46:49].abs().max()==0
 assert params['meso'].abs().max()==0
 del net,exact;torch.cuda.empty_cache()
 trainer.ContextMoE=MechanismContext;trainer.O=O/ds;trainer.A=A
 trainer.fit(seed,variant,train,val,device)

def evaluate(ds,seed,variant):
 from scripts import revision_eval_20261128 as e
 original_loader=e.load_models
 def load(dataset,s,method,device):
  nets=original_loader(dataset,s,method,device);p=O/ds/f'seed_{s}/{variant}/best.pt';done=json.loads(p.with_name('done.json').read_text());assert sha256(p)==done['checkpoint_sha256']
  net=MechanismContext(variant).to(device).eval().requires_grad_(False);net.load_state_dict(torch.load(p,map_location=device,weights_only=True)['model']);return [nets[0],net]
 e.load_models=load;e.O=O/'evaluation'/variant;e.evaluate(ds,seed,'agripsmnet','clean')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['lock','fit','evaluate']);p.add_argument('--dataset');p.add_argument('--seed',type=int);p.add_argument('--variant',choices=VARIANTS);a=p.parse_args()
 if a.action=='lock':lock()
 elif a.action=='fit':fit(a.dataset,a.seed,a.variant)
 else:evaluate(a.dataset,a.seed,a.variant)
