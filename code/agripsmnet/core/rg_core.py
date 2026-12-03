"""Exact differentiable coarse marginal of a fixed-count 4x4 Gibbs model.

The 16 binary fine pixels are aggregated into four 2x2 *integer counts*.
No assumption of thermal equilibrium, physical temperature, or RG fixed points.
"""
from __future__ import annotations
import itertools, math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

QUADRANTS=((0,1,4,5),(2,3,6,7),(8,9,12,13),(10,11,14,15))
PAIRS=tuple(itertools.combinations(range(4),2))
TRIPLES=tuple(itertools.combinations(range(4),3))
EDGES=((0,1),(0,2),(1,3),(2,3))
MAX_MESO=85
BASIS_DIM=31


def micro_to_meso(z):
    """z[...,16] -> m[...,4] in raster order of 2x2 quadrants."""
    return torch.stack([z[...,tuple(q)].sum(-1) for q in QUADRANTS],-1).long()


def meso_code(m):
    code=m.long();return code[...,0]+5*code[...,1]+25*code[...,2]+125*code[...,3]


def meso_basis(m):
    """31 bounded, interpretable statistics of 4 counts, not a physics claim."""
    x=m.float()/4.
    parts=[x, (m*(m-1)).float()/12.,
      (m*(m-1)*(m-2)).float()/24.,
      (m*(m-1)*(m-2)*(m-3)).float()/24.]
    parts += [torch.stack([x[...,i]*x[...,j] for i,j in PAIRS],-1)]
    parts += [torch.stack([torch.abs(x[...,i]-x[...,j]) for i,j in EDGES],-1)]
    parts += [torch.stack([x[...,i]*x[...,j]*x[...,k] for i,j,k in TRIPLES],-1)]
    parts += [torch.prod(x,-1,keepdim=True)]
    out=torch.cat(parts,-1)
    if out.shape[-1]!=BASIS_DIM:raise AssertionError(out.shape)
    return out


class MesoTable:
    def __init__(self,base_tables):
        self.cpu={};self.device={}
        for n in range(17):
            source=base_tables.cpu[n]
            z=source['states'].float().cpu()
            m=micro_to_meso(z)
            code=meso_code(m)
            unique,group=torch.unique(code,sorted=True,return_inverse=True)
            # reconstruct the 4 counts from base-5 code; canonical ascending order.
            arr=torch.stack([(unique//(5**j))%5 for j in range(4)],-1)
            assert torch.equal(arr.sum(-1),torch.full((len(unique),),n))
            assert len(unique)<=MAX_MESO
            logcomb=torch.log(torch.tensor([math.comb(4,int(t)) for t in arr.reshape(-1)],dtype=torch.double)).reshape(-1,4).sum(-1)
            logcomb-=math.log(math.comb(16,n))
            assert abs(torch.logsumexp(logcomb,0).item())<1e-12
            tb={'m':arr.float(),'codes':unique.long(),'group':group.long(),
                'comb_logp':logcomb.float(),'basis':meso_basis(arr),
                'micro_state_ids':(z.long()*(2**torch.arange(16))[None]).sum(-1)}
            self.cpu[n]=tb
        assert len(self.cpu[8]['m'])==85

    def get(self,n,device):
        key=(int(n),str(device))
        if key not in self.device:
            with torch.inference_mode(False),torch.no_grad():
                self.device[key]={k:t.to(device).clone() for k,t in self.cpu[int(n)].items()}
        return self.device[key]


class ExactRG:
    """Fine scores -> exact coarse joint distribution. Differentiable w.r.t. fine energies.

    Micro energies should be unnormalized log weights of 16-bit configurations.
    Group normalized fine probabilities by their 4 sub-block counts. Computing
    an exact coarse marginal is a mathematical identity, NOT evidence of useful
    independent multiscale composition.
    """
    def __init__(self,micro_tables,chunk=16):
        self.micro=micro_tables;self.meso=MesoTable(micro_tables);self.chunk=int(chunk)

    def base_energy(self,o,c,z=None,base_pairs=None,extra_pairs=None):
        # All coefficients inherited from the ORIGINAL OEM Count-Ising+ExtraPair.
        if z is None or base_pairs is None or extra_pairs is None:raise ValueError('Missing state features')
        return o[:,:16]@z.T+o[:,16:]@base_pairs.T+c@extra_pairs.T

    def coarse(self,energy,group,mcount):
        """Return log p_0(m) & log Z_n; float64 accumulation for exactness.
        Shape energy=[batch, number_of_valid_fine_states].
        """
        # logsumexp of micro energies = exact fine partition; probability mass
        # accumulation in float64 mitigates catastrophic cancellation.
        e=energy.double()
        logz=torch.logsumexp(e,dim=1)
        micro_prob=torch.exp(e-logz[:,None])
        mass=torch.zeros((len(e),int(mcount)),device=e.device,dtype=torch.double)
        mass=mass.scatter_add(1,group[None,:].expand(len(e),-1),micro_prob)
        if torch.max(torch.abs(mass.sum(1)-1)).item()>2e-10:raise RuntimeError('RG mass lost')
        if torch.any(mass<=0):raise FloatingPointError('RG meso cell has zero machine-precision mass')
        return torch.log(mass),logz

    def from_frozen(self,o,coeff,n,true_z=None):
        """Returns per-block log p0(m) (padded), truth indices, and base fine NLL.
        Only call with observed z when creating training/scoring cache; sampler
        needs no true_z.
        """
        B=len(n);dev=o.device
        log_mass=torch.full((B,MAX_MESO),-1e20,device=dev,dtype=torch.float64)
        target=torch.zeros(B,device=dev,dtype=torch.long)
        base_nll=torch.zeros(B,device=dev,dtype=torch.float64)
        base_m_nll=torch.zeros(B,device=dev,dtype=torch.float64)
        for k in range(1,16):
            ids=torch.nonzero(n==k,as_tuple=False).ravel()
            if not len(ids):continue
            tab0=self.micro.get(k,dev);tab=self.meso.get(k,dev)
            if true_z is not None:
                truth_code=meso_code(micro_to_meso(true_z[ids]))
                idx=torch.searchsorted(tab['codes'],truth_code)
                if not torch.equal(tab['codes'][idx],truth_code):raise ValueError('Illegal true meso state')
                target[ids]=idx
            for batch_idx in ids.split(self.chunk):
                E=self.base_energy(o[batch_idx],coeff[batch_idx],tab0['states'],tab0['base_pairs'],tab0['pair'])
                lp,lz=self.coarse(E,tab['group'],len(tab['m']))
                log_mass[batch_idx,:lp.shape[1]]=lp
                if true_z is not None:
                    z=true_z[batch_idx]
                    # compute target micro energy via matching enumeration index to avoid
                    # duplicate feature implementations: bits little-endian code.
                    micro_id=(z.long()*((2**torch.arange(16,device=dev))[None])).sum(-1)
                    micro_index=micro_id
                    # The micro table ordering follows ascending 16-bit IDs.
                    # Search within each count's original sorted state IDs.
                    allids=tab['micro_state_ids']
                    j=torch.searchsorted(allids,micro_index)
                    if not torch.equal(allids[j],micro_index):raise ValueError('Truth not in fixed count state table')
                    base_nll[batch_idx]=lz-E.gather(1,j[:,None]).squeeze(1)
                    base_m_nll[batch_idx]=-lp.gather(1,target[batch_idx,None]).squeeze(1)
        return {'logp_m':log_mass,'meso_target':target,'micro_base_nll':base_nll,'meso_base_nll':base_m_nll}


class MesoEnergyHead(nn.Module):
    """Same 73->64->64->31 parameters for RG and combinatorial controls."""
    def __init__(self,hidden=64):
        super().__init__()
        self.register_buffer('mean',torch.zeros(73))
        self.register_buffer('std',torch.ones(73))
        self.net=nn.Sequential(nn.Linear(73,hidden),nn.SiLU(),nn.Linear(hidden,hidden),nn.SiLU(),nn.Linear(hidden,BASIS_DIM))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,h,o,n):
        data=(torch.cat([h,o,n.float()[:,None]/16.],-1)-self.mean)/self.std
        return 2.*torch.tanh(self.net(data)/2.)


def meso_logp(head,h,o,n,table,base_logp,mode):
    """Fully normalized categorical meso conditional, no Monte Carlo NLL.
    RG: p_R(m) proportional to p0(m)*exp(delta); Direct: p_D(m) to p_comb(m)*exp(delta).
    """
    if mode not in ('RGResidual','DirectMeso'):raise ValueError(mode)
    coeff=head(h,o,n)
    delta=coeff@table['basis'].T
    prior=base_logp[:,:len(table['m'])] if mode=='RGResidual' else table['comb_logp'][None].expand(len(h),-1)
    logits=prior.double()+delta.double()
    return logits-torch.logsumexp(logits,-1,keepdim=True)


def meso_nll(head,h,o,n,base_logp,target,lookup,mode):
    """Batch of mixed blocks. Per n grouped softmax exact over <=85 states."""
    ans=torch.empty(len(n),device=h.device,dtype=torch.float64)
    for k in range(1,16):
        ids=torch.nonzero(n==k,as_tuple=False).ravel()
        if not len(ids):continue
        table=lookup.get(k,h.device)
        logq=meso_logp(head,h[ids],o[ids],n[ids],table,base_logp[ids],mode)
        ans=ans.index_copy(0,ids,-logq.gather(1,target[ids,None]).squeeze(-1))
    return ans


def meso_full_micro_nll(meso_nll_values,base_micro_nll,base_meso_nll):
    return base_micro_nll+meso_nll_values-base_meso_nll


def tests():
    from math import comb
    class Simple:
        def __init__(self):
            self.cpu={}
            for k in range(17):
                ids=torch.arange(2**16)
                z=((ids[:,None]>>torch.arange(16))&1).float()
                z=z[z.sum(1)==k]
                from itertools import combinations
                e=[(4*i+j,4*i+j+1) for i in range(4) for j in range(3)]+[(4*i+j,4*(i+1)+j) for i in range(3) for j in range(4)]
                p=torch.stack([z[:,a]*z[:,b] for a,b in e],-1)
                allp=[(a,b) for a,b in combinations(range(16),2) if (a,b) not in e]
                allp=sorted(allp,key=lambda pair:((pair[0]//4-pair[1]//4)**2+(pair[0]%4-pair[1]%4)**2,*pair))[:45]
                ext=torch.stack([z[:,a]*z[:,b] for a,b in allp],-1)
                self.cpu[k]={'states':z,'base_pairs':p,'pair':ext}
                assert len(z)==comb(16,k)
                del ids
            self.device={}
        def get(self,n,device):return {a:b.to(device) for a,b in self.cpu[n].items()}
    s=Simple();rg=ExactRG(s,chunk=8)
    v={}
    for n in range(17):
        tab=rg.meso.cpu[n];sums=tab['m'].sum(1)
        assert bool((sums==n).all())
        assert len(tab['codes'])<=85
        assert abs(torch.logsumexp(tab['comb_logp'].double(),0).item())<1e-6
    torch.manual_seed(20261019)
    k=8;T=s.get(8,'cpu');q=rg.meso.get(8,'cpu')
    o=torch.randn(2,40,dtype=torch.float64,requires_grad=True)
    c=torch.randn(2,45,dtype=torch.float64,requires_grad=True)
    E=rg.base_energy(o,c,T['states'].double(),T['base_pairs'].double(),T['pair'].double())
    lp,lz=rg.coarse(E,q['group'],len(q['m']))
    # exact check against independent group logsumexp
    for g in [0,17,84]:
        exact=torch.logsumexp(E[:,q['group']==g],dim=1)-torch.logsumexp(E,dim=1)
        assert float((exact.detach()-lp.detach()[:,g]).abs().max())<1e-11
    loss=lp[:,17].sum();loss.backward()
    assert torch.isfinite(o.grad).all() and torch.isfinite(c.grad).all()
    # Fixed-count micro distribution is recovered exactly when meso head=0.
    mnet=MesoEnergyHead();h=torch.randn(2,32);oc=o.detach().float();n=torch.full((2,),8,dtype=torch.long)
    logrg=meso_logp(mnet,h,oc,n,q,lp.detach(),'RGResidual')
    assert float((logrg.detach()-lp.detach()).abs().max())<1e-11
    combnet=MesoEnergyHead();combnet.load_state_dict(mnet.state_dict())
    assert sum(a.numel() for a in mnet.parameters())==sum(a.numel() for a in combnet.parameters())
    lcomb=meso_logp(combnet,h,oc,n,q,lp.detach(),'DirectMeso')
    assert float((lcomb.detach().exp()-q['comb_logp'].exp()[None]).abs().max())<1e-7
    # Both zero and NONZERO corrections must give normalized fine probabilities.
    for head,mode in [(mnet,'RGResidual'),(combnet,'DirectMeso')]:
        for nonzero in (False,True):
            if nonzero:
                with torch.no_grad():
                    head.net[-1].weight.normal_(0,.12)
                    head.net[-1].bias.normal_(0,.03)
            candidate=meso_logp(head,h,oc,n,q,lp.detach(),mode)
            micro_lp=E.detach()-lz[:,None]+(candidate-lp.detach()).gather(1,q['group'][None].expand(2,-1))
            assert float(torch.logsumexp(micro_lp,dim=1).detach().abs().max())<5e-10
    return {'micro_states_for_n8':int(len(T['states'])),'meso_states_for_n8':int(len(q['m'])),
       'partition_mass_error':float((lp.detach().exp().sum(1)-1).abs().max()),
       'RG_initial_inheritance_error':float((logrg.detach()-lp.detach()).abs().max()),
       'torch_autograd_through_exact_RG_layer':True,'meso_bases_equally_parameterized':True,
       'no_performance_numbers_are_real_remote_sensing_results':True}
