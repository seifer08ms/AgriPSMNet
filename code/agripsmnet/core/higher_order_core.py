"""Frozen Count-Ising + exact-cardinality pairwise vs 3/4-body residual energy.

No test data are required to create the model, train it, or select a checkpoint.
All 4x4 legal states are summed exactly, by observed count n in [1,15].
"""
from __future__ import annotations
import math
import torch
from torch import nn
import torch.nn.functional as F

N=16
BASE_EDGES=[(4*i+j,4*i+j+1) for i in range(4) for j in range(3)] + [
    (4*i+j,4*(i+1)+j) for i in range(3) for j in range(4)]
assert len(BASE_EDGES)==24

# 45 additional PAIR interactions: deterministically choose the shortest pairs
# not already present in the original 24 nearest-neighbour Ising edges.
all_pairs=[(i,j) for i in range(N) for j in range(i+1,N)]
remaining_pairs=[p for p in all_pairs if p not in set(BASE_EDGES)]
def dist2(p):
    u,v=p
    return ((u//4-v//4)**2+(u%4-v%4)**2,u,v)
PAIR_FEATURES=tuple((u,v) for u,v in sorted(remaining_pairs,key=dist2)[:45])

# 9 plaquettes; on each, four L-shaped triples + one 4-spin plaquette.
plaquettes=[]
for i in range(3):
    for j in range(3):
        a=4*i+j
        plaquettes.append((a,a+1,a+4,a+5))
TRIPLE_FEATURES=tuple(tuple(q[k] for k in range(4) if k!=omit)
    for q in plaquettes for omit in range(4))
QUAD_FEATURES=tuple(tuple(q) for q in plaquettes)
HIGHER_FEATURES=TRIPLE_FEATURES+QUAD_FEATURES
assert len(PAIR_FEATURES)==len(HIGHER_FEATURES)==45
assert not any(f in BASE_EDGES for f in PAIR_FEATURES)


def monomials(z,features):
    """All binary monomials. z[...,16] -> [...,45]."""
    v=z[...,None,[f[0] for f in features]]
    for k in range(1,max(map(len,features))):
        indices=[f[k] if k<len(f) else f[0] for f in features]
        term=z[...,None,indices]
        active=torch.tensor([len(f)>k for f in features],device=z.device)
        v=v*torch.where(active,term,torch.ones_like(term))
    return v.squeeze(-2)


def states_table(dtype=torch.float32):
    ids=torch.arange(1<<16,dtype=torch.int64)
    z=((ids[:,None]>>torch.arange(16)[None,:])&1).to(dtype)
    counts=z.sum(1).to(torch.int64)
    return {k:z[counts==k].contiguous() for k in range(17)}

class FixedSupportTables:
    def __init__(self):
        Z=states_table()
        self.cpu={}
        for k,z in Z.items():
            self.cpu[k]={'states':z, 'base_pairs':monomials(z,BASE_EDGES),
                'pair':monomials(z,PAIR_FEATURES),'higher':monomials(z,HIGHER_FEATURES)}
        self.gpu={}
    def get(self,k,device):
        d=str(device)
        if d not in self.gpu:self.gpu[d]={}
        if k not in self.gpu[d]:
            with torch.inference_mode(False), torch.no_grad():
                self.gpu[d][k]={name:val.to(device).clone() for name,val in self.cpu[k].items()}
        return self.gpu[d][k]

class EnergyCorrection(nn.Module):
    """Same architecture, parameter count and initial weights for both feature sets.

    Inputs: frozen Ising feature vector (32), frozen Ising scores (40), n/16 (1).
    Output: 45 image-conditioned coefficients, all zero at initialization.
    """
    def __init__(self,hidden=64,limit=2.0):
        super().__init__()
        self.register_buffer('mean',torch.zeros(73))
        self.register_buffer('std',torch.ones(73))
        self.net=nn.Sequential(nn.Linear(73,hidden),nn.SiLU(),
                 nn.Linear(hidden,hidden),nn.SiLU(),nn.Linear(hidden,45))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
        self.limit=float(limit)
    def forward(self,h,o,n):
        inp=torch.cat([h,o,n.float()[:,None]/16],dim=-1)
        inp=(inp-self.mean)/self.std
        v=self.net(inp)
        return self.limit*torch.tanh(v/self.limit)

class CountEnergyKernel:
    def __init__(self,chunk=32):
        self.chunk=int(chunk);self.tab=FixedSupportTables()
    def _base(self,o,z,pairs):
        return o[:,:16]@z.T+o[:,16:]@pairs.T
    def nll(self,h,o,n,z,head,kind):
        """Returns exact conditional NEGATIVE log-likelihood for every mixed block.
        Gradient flows ONLY into head, frozen h/o are treated as constants.
        """
        if kind not in ('pair','higher','base'):raise ValueError(kind)
        if not torch.equal(z.sum(-1).long(),n.long()):raise ValueError('Observed count inconsistent with fine truth')
        if torch.any((n<1)|(n>15)):raise ValueError('Only mixed blocks here')
        coeff=None if kind=='base' else head(h,o,n)
        feature=None if kind=='base' else (PAIR_FEATURES if kind=='pair' else HIGHER_FEATURES)
        observed_energy=(o[:,:16]*z).sum(1)+(o[:,16:]*monomials(z,BASE_EDGES)).sum(1)
        if coeff is not None:
            observed_energy=observed_energy+(coeff*monomials(z,feature)).sum(1)
        # Differentiable list of chunks, then scatter; no all-batch 12,870 expansion.
        rows=[];indexes=[]
        for k in range(1,16):
            ids=torch.nonzero(n==k,as_tuple=False).flatten()
            if len(ids)==0:continue
            tab=self.tab.get(k,o.device)
            for idx in ids.split(self.chunk):
                raw=self._base(o[idx],tab['states'],tab['base_pairs'])
                if coeff is not None:
                    raw=raw+coeff[idx]@tab[kind].T
                rows.append(torch.logsumexp(raw,dim=1)-observed_energy[idx])
                indexes.append(idx)
        vals=torch.cat(rows);all_idx=torch.cat(indexes)
        # Preserve original order for per-block/per-scene evaluation.
        return torch.empty_like(vals).scatter(0,all_idx,vals)

    @torch.no_grad()
    def sample(self,h,o,n,head,kind,S=16,seed=0):
        """Draws from full exact energy, not a score-topk surrogate.
        No truth z is an argument: random maps cannot read a test label.
        """
        if kind not in ('pair','higher','base'):raise ValueError(kind)
        if torch.any((n<1)|(n>15)):raise ValueError('Only mixed blocks')
        coeff=None if kind=='base' else head(h,o,n)
        samples=torch.zeros((S,len(n),16),device=o.device,dtype=o.dtype)
        point=torch.zeros_like(samples[0]);
        gen=torch.Generator(device=o.device).manual_seed(int(seed))
        for k in range(1,16):
            ids=torch.nonzero(n==k,as_tuple=False).flatten()
            if not len(ids):continue
            tab=self.tab.get(k,o.device)
            for idx in ids.split(self.chunk):
                energy=self._base(o[idx],tab['states'],tab['base_pairs'])
                if coeff is not None:energy=energy+coeff[idx]@tab[kind].T
                pick=torch.multinomial(torch.softmax(energy,dim=1),S,replacement=True,generator=gen).T
                samples[:,idx]=tab['states'][pick]
                point[idx]=tab['states'][energy.argmax(1)]
        assert torch.equal(samples.sum(-1).long(),n[None].expand(S,-1))
        assert torch.equal(point.sum(-1).long(),n)
        return samples,point


def test_math():
    """Synthetic finite lattice, no real remote-sensing performance involved."""
    torch.set_num_threads(min(torch.get_num_threads(),4))
    tabs=FixedSupportTables();K=CountEnergyKernel(chunk=8)
    assert tuple(map(len,PAIR_FEATURES)).count(2)==45
    assert len(TRIPLE_FEATURES)==36 and len(QUAD_FEATURES)==9
    for count in range(17):
        z=tabs.cpu[count]['states'];assert len(z)==math.comb(16,count)
        assert bool((z.sum(-1)==count).all())
        for f in ('pair','higher'):
            got=tabs.cpu[count][f]
            assert got.shape==(len(z),45)
            # A few manually evaluated monomials, avoiding reliance on the same code path.
            for t in [0,min(11,len(z)-1),len(z)-1]:
                for feature_i in [0,17,44]:
                    feat=(PAIR_FEATURES if f=='pair' else HIGHER_FEATURES)[feature_i]
                    val=float(torch.prod(z[t,list(feat)]))
                    assert got[t,feature_i].item()==val
    # Exact n=8 normalization on all 12,870 legal configurations, with a
    # nonzero randomly initialized correction. At zero, exact base inheritance.
    torch.manual_seed(11)
    h=torch.randn(1,32);o=torch.randn(1,40);n=torch.tensor([8]);t=tabs.cpu[8]
    z=t['states'];model=EnergyCorrection();model.eval()
    checks={}
    with torch.no_grad():
        a=K.nll(h,o,n,z[:1],None,'base')
        for mode in ['pair','higher']:
            zero=K.nll(h,o,n,z[:1],model,mode)
            checks[f'{mode}_inheritance']=float((zero-a).abs().max())
            model.net[-1].weight.normal_(std=.1);model.net[-1].bias.normal_(std=.1)
            totals=[]
            for start in range(0,len(z),64):
                zz=z[start:start+64];hh=h.expand(len(zz),-1);oo=o.expand(len(zz),-1);nn=n.expand(len(zz))
                totals.append((-K.nll(hh,oo,nn,zz,model,mode)).exp().sum())
            checks[f'{mode}_total_mass_error']=abs(float(torch.stack(totals).sum())-1)
            model.net[-1].weight.zero_();model.net[-1].bias.zero_()
    # Test exact derivative formula against finite difference for a single
    # coefficient: d(NLL)/d coeff = E_model[feature] - feature(truth).
    coeff=torch.randn(1,45,requires_grad=True)
    for mode in ['pair','higher']:
        truth=z[219:220]
        E=K._base(o,t['states'],t['base_pairs'])+coeff@t[mode].T
        Ftruth=monomials(truth,PAIR_FEATURES if mode=='pair' else HIGHER_FEATURES)
        nll=(torch.logsumexp(E,dim=1)-(o[:,:16]*truth).sum(1)-
             (o[:,16:]*monomials(truth,BASE_EDGES)).sum(1)-(coeff*Ftruth).sum(1)).sum()
        gradient=torch.autograd.grad(nll,coeff)[0]
        mean=torch.softmax(E,dim=1)@t[mode]
        checks[f'{mode}_grad_error']=float(torch.max(abs(gradient-(mean-Ftruth))).detach())
    # Check that higher monomials are not all equivalent to constant, 1-body,
    # and 2-body terms in the fixed n=8 subspace (a linear-algebra fact).
    with torch.no_grad():
        states=t['states'][:480]
        allp=[(i,j) for i in range(16) for j in range(i+1,16)]
        basis=torch.cat([torch.ones(len(states),1),states,monomials(states,allp)],1).numpy()
        terms=monomials(states,[HIGHER_FEATURES[0],HIGHER_FEATURES[-1]]).numpy()
        import numpy as np
        residual=terms-basis@np.linalg.lstsq(basis,terms,rcond=None)[0]
        checks['higher_non_pairwise_max_residual']=float(np.abs(residual).max())
    assert all(checks[f'{j}_inheritance']<1e-6 and checks[f'{j}_total_mass_error']<5e-5
        and checks[f'{j}_grad_error']<5e-5 for j in ('pair','higher'))
    assert checks['higher_non_pairwise_max_residual']>.1
    return {'only_synthetic_math':True,'legal_n8_states':len(z),'n_extra_features':45,
            'trainable_params_each':sum(p.numel() for p in model.parameters()),**checks}
