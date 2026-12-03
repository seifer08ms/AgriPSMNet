"""Exact-cardinality 4x4 Gibbs baseline, count-constrained MADE and deterministic CNN.
Full learned models receive only 32x32 RGB and 4x4 *total* integer counts.
"""
from __future__ import annotations
from functools import lru_cache
import math
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np

L=16
EDGES=[(4*i+j,4*i+j+1) for i in range(4) for j in range(3)]+[(4*i+j,4*(i+1)+j) for i in range(3) for j in range(4)]
assert len(EDGES)==24

def tblocks(y):
 B,H,W=y.shape
 return y.reshape(B,H//4,4,W//4,4).permute(0,1,3,2,4).reshape(B,H//4,W//4,16)

def n_from_input(x):
 v=x[:,3]*16;n=v.round().long()
 if torch.max(torch.abs(v-n))>1e-5:raise ValueError('Input count fraction is not an exact integer / 16')
 return n

def unpack(x,y):
 n=n_from_input(x);z=tblocks(y).float();mixed=(n>0)&(n<16)
 if not torch.equal(z.sum(-1).long(),n):raise ValueError('Fine mask incompatible with observed exact count')
 return n,z,mixed

class DoubleConv(nn.Module):
 def __init__(self,a,b):
  super().__init__();self.net=nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.GroupNorm(4,b),nn.SiLU(),
              nn.Conv2d(b,b,3,padding=1),nn.GroupNorm(4,b),nn.SiLU())
 def forward(self,x):return self.net(x)

class Backbone(nn.Module):
 def __init__(self,base=16,feat=32):
  super().__init__();self.a=DoubleConv(4,base);self.b=DoubleConv(base,base*2)
  self.c=DoubleConv(base*2,base*4);self.d=DoubleConv(base*6,base*2)
  self.e=DoubleConv(base*3,base);self.final=nn.Conv2d(base,feat,1)
 def forward(self,x):
  a=self.a(x);b=self.b(F.avg_pool2d(a,2));c=self.c(F.avg_pool2d(b,2))
  d=self.d(torch.cat([F.interpolate(c,size=b.shape[-2:],mode='bilinear',align_corners=False),b],dim=1))
  e=self.e(torch.cat([F.interpolate(d,size=a.shape[-2:],mode='bilinear',align_corners=False),a],dim=1))
  return self.final(e).permute(0,2,3,1)

class MaskedLinear(nn.Linear):
 def __init__(self,a,b,mask,bias=True):
  super().__init__(a,b,bias=bias)
  if tuple(mask.shape)!=(b,a):raise ValueError('Mask shape mismatch')
  self.register_buffer('mask',mask.float().clone())
 def forward(self,x):return F.linear(x,self.weight*self.mask,self.bias)

class CausalMADEHead(nn.Module):
 """Two masked layers. Position t can only see z indices < t. Context always available."""
 def __init__(self,context=32,hidden=96):
  super().__init__()
  d1=torch.arange(hidden)%16;d2=(torch.arange(hidden)*7)%16
  minp=torch.arange(16)
  self.first=MaskedLinear(16,hidden,minp[None,:]<d1[:,None],bias=False)
  self.cond=nn.Linear(context,hidden)
  self.second=MaskedLinear(hidden,hidden,d1[None,:]<=d2[:,None],bias=True)
  self.third=MaskedLinear(hidden,16,d2[None,:]<=minp[:,None],bias=False)
  self.out_context=nn.Linear(context,16)
  nn.init.zeros_(self.third.weight);nn.init.zeros_(self.out_context.weight);nn.init.zeros_(self.out_context.bias)
 def forward(self,h,z):
  h1=F.silu(self.first(z)+self.cond(h))
  h2=F.silu(self.second(h1))
  return self.third(h2)+self.out_context(h)

class MadeModel(nn.Module):
 name='Constrained_MADE'
 def __init__(self,base=16,feat=32,hidden=96):
  super().__init__();self.backbone=Backbone(base,feat);self.head=CausalMADEHead(feat,hidden)
 def logits(self,h,z,n):
  B=len(z);K=16
  prefix=z.long().cumsum(1)-z.long()
  remaining=n[:,None]-prefix
  left=torch.arange(K,0,-1,device=z.device)[None,:]
  free=(remaining>0)&(remaining<left)
  # Hypergeometric prior makes residual zero exactly uniform on fixed-count support.
  prior=torch.log(remaining.float().clamp_min(1))-torch.log((left-remaining).float().clamp_min(1))
  return prior+self.head(h,z),free
 def loss(self,x,y):
  n,z,mix=unpack(x,y);N=int(mix.sum())
  if N==0:return None,0
  h=self.backbone(x)[mix];counts=n[mix];target=z[mix]
  scores,free=self.logits(h,target,counts)
  terms=F.binary_cross_entropy_with_logits(scores,target,reduction='none')
  return (terms*free).sum(),N
 @torch.no_grad()
 def per_crop_nll(self,x,y):
  n,z,mix=unpack(x,y);B=x.shape[0];nll=torch.zeros_like(n,dtype=torch.float32)
  if mix.any():
   h=self.backbone(x)[mix];scores,free=self.logits(h,z[mix],n[mix]);loss=(F.binary_cross_entropy_with_logits(scores,z[mix],reduction='none')*free).sum(1)
   nll[mix]=loss
  return nll
 @torch.no_grad()
 def sample(self,x,S,seed=0,greedy=False):
  n=n_from_input(x);B,H,W=n.shape;h=self.backbone(x);mix=(n>0)&(n<16)
  if greedy:S=1
  arr=torch.zeros((S,B,H,W,16),device=x.device,dtype=torch.float32)
  arr[:]=(n==16)[None,:,:,:,None]
  if mix.any():
   hh=h[mix];counts=n[mix];N=len(counts)
   context=hh.unsqueeze(0).expand(S,-1,-1).reshape(S*N,-1)
   cc=counts[None].expand(S,-1).reshape(-1)
   z=context.new_zeros((S*N,16));remain=cc.clone()
   generator=torch.Generator(device=x.device).manual_seed(int(seed))
   for t in range(16):
    slots=16-t
    raw=self.head(context,z)[:,t]
    prior=torch.log(remain.float().clamp_min(1))-torch.log((slots-remain).float().clamp_min(1))
    pr=torch.sigmoid(prior+raw)
    if greedy:bit=(pr>=.5).long()
    else:bit=(torch.rand(pr.shape,device=x.device,generator=generator)<pr).long()
    bit=torch.where(remain==0,0,torch.where(remain==slots,1,bit))
    z[:,t]=bit;remain-=bit
   if (remain!=0).any():raise RuntimeError('Sample remaining count not zero')
   arr[:,mix,:]=z.reshape(S,N,16)
  return arr

@lru_cache(maxsize=1)
def _cpu_tables():
 ids=torch.arange(1<<16,dtype=torch.long)
 bits=((ids[:,None]>>torch.arange(16)[None,:])&1).float()
 count=bits.sum(1).long();pair=bits[:,[u for u,v in EDGES]]*bits[:,[v for u,v in EDGES]]
 return {k:(bits[count==k].contiguous(),pair[count==k].contiguous()) for k in range(17)}

class IsingModel(nn.Module):
 name='Count_Ising'
 def __init__(self,base=16,feat=32,chunk=32):
  super().__init__();self.backbone=Backbone(base,feat);self.head=nn.Linear(feat,40)
  nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
  self.chunk=int(chunk);self._table_cache={}
 def tables(self,device):
  key=str(device)
  if key not in self._table_cache:
   # Validation may call this under inference_mode. Autograd later needs ordinary
   # constant tensors for the exact Ising matrix products.
   with torch.inference_mode(False), torch.no_grad():
    self._table_cache[key]={k:(b.to(device).clone(),p.to(device).clone()) for k,(b,p) in _cpu_tables().items()}
  return self._table_cache[key]
 def energies(self,output,z):
  pairs=z[:,[u for u,v in EDGES]]*z[:,[v for u,v in EDGES]]
  return (output[:,:16]*z).sum(-1)+(output[:,16:]*pairs).sum(-1)
 def nll(self,outputs,counts,z):
  """Exact conditional log probability, grouped by count & in small CUDA chunks.
  Keep autograd graph for exact logsumexp. No approximation in the partition.
  """
  tables=self.tables(outputs.device);y=(outputs.new_zeros(len(z)))
  actual=self.energies(outputs,z);terms=[]
  for k in range(1,16):
   ids=torch.nonzero(counts==k,as_tuple=False).ravel()
   if ids.numel()==0:continue
   bits,pairs=tables[k]
   for idx in ids.split(self.chunk):
    o=outputs[idx]
    E=o[:,:16]@bits.T+o[:,16:]@pairs.T
    logz=torch.logsumexp(E,dim=1)
    terms.append((idx,logz-actual[idx]))
  if terms:
   for idx,val in terms:y=y.index_copy(0,idx,val)
  return y
 def loss(self,x,y):
  n,z,mix=unpack(x,y);N=int(mix.sum())
  if not N:return None,0
  feats=self.backbone(x)[mix];pred=self.head(feats)
  nll=self.nll(pred,n[mix],z[mix]);return nll.sum(),N
 @torch.no_grad()
 def per_crop_nll(self,x,y):
  n,z,mix=unpack(x,y);out=torch.zeros_like(n,dtype=torch.float32)
  if mix.any():out[mix]=self.nll(self.head(self.backbone(x)[mix]),n[mix],z[mix])
  return out
 @torch.no_grad()
 def sample(self,x,S,seed=0,greedy=False):
  n=n_from_input(x);B,H,W=n.shape;h=self.backbone(x);mix=(n>0)&(n<16)
  if greedy:S=1
  samples=torch.zeros((S,B,H,W,16),device=x.device)
  samples[:]=(n==16)[None,:,:,:,None]
  if mix.any():
   o=self.head(h[mix]);ns=n[mix];tables=self.tables(x.device)
   generator=torch.Generator(device=x.device).manual_seed(int(seed))
   dest=samples[:,mix,:]
   for k in range(1,16):
    idx=torch.nonzero(ns==k,as_tuple=False).ravel()
    if not idx.numel():continue
    b,p=tables[k]
    for jj in idx.split(self.chunk):
     a=o[jj]
     e=a[:,:16]@b.T+a[:,16:]@p.T
     if greedy:pick=e.argmax(1)[None]
     else:pick=torch.multinomial(torch.softmax(e,dim=1),S,replacement=True,generator=generator).T
     dest[:,jj,:]=b[pick]
   samples[:,mix,:]=dest
  return samples

class UNetTopK(nn.Module):
 name='UNet_TopK'
 def __init__(self,base=16,feat=32):
  super().__init__();self.backbone=Backbone(base,feat);self.head=nn.Linear(feat,16)
 def scores(self,x):return self.head(self.backbone(x))
 def loss(self,x,y):
  n,z,mix=unpack(x,y);N=int(mix.sum())
  if not N:return None,0
  s=self.scores(x)[mix]
  loss=F.binary_cross_entropy_with_logits(s,z[mix],reduction='sum')/16
  return loss,N
 @torch.no_grad()
 def per_crop_nll(self,x,y):
  # Deterministic probability is not defined: do NOT fake exact NLL.
  raise TypeError('UNet_TopK is deterministic; no calibrated 16-bit joint distribution / NLL')
 @torch.no_grad()
 def sample(self,x,S,seed=0,greedy=False):
  n=n_from_input(x);scores=self.scores(x)
  order=torch.argsort(scores,dim=-1,descending=True,stable=True)
  B,H,W=n.shape
  picks=torch.arange(16,device=x.device)[None,None,None,:]<n[:,:,:,None]
  arr=torch.zeros_like(scores).scatter_(-1,order,picks.float())
  return arr[None].expand(1 if greedy else S,-1,-1,-1,-1).clone()

def create_model(name,chunk=32):
 if name=='Count_Ising':return IsingModel(chunk=chunk)
 if name=='Constrained_MADE':return MadeModel()
 if name=='UNet_TopK':return UNetTopK()
 raise ValueError(f'Unknown trainable model {name}')
