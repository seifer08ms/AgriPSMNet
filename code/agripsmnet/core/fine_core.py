"""Fine-lattice energy residual vs exact marginal (RG) residual.

The base 4x4 exact-count Gibbs model is identical for both; this control uses
31 microscopic monomials with 10,911 trainable head parameters. It tests an
inductive bias, not the mathematical identity of RG partial trace itself.
"""
from __future__ import annotations
import itertools, math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

# Micro lattice is raster-ordered, 4x4. Original learned base already contains
# the 24 nearest-neighbour bonds and 45 additional shortest non-NN bonds.
NN_PAIRS=tuple((4*r+c,4*r+c+1) for r in range(4) for c in range(3))+tuple(
    (4*r+c,4*(r+1)+c) for r in range(3) for c in range(4))
NEIGHBOUR_REM=sorted([p for p in itertools.combinations(range(16),2)
    if p not in set(NN_PAIRS)], key=lambda p:((p[0]//4-p[1]//4)**2+(p[0]%4-p[1]%4)**2,*p))
PRIOR_EXTRA=tuple(NEIGHBOUR_REM[:45])
# Fifteen pairwise interactions outside *both* frozen components; they may be
# long-range, but this is a fixed basis (not chosen by test performance).
NEW_PAIR15=tuple(NEIGHBOUR_REM[45:60])
QUADRANTS=((0,1,4,5),(2,3,6,7),(8,9,12,13),(10,11,14,15))
# Four L triplets from each 2x2 fine quadrant, 16 microscopic 3-body motifs.
L3_16=tuple(tuple(j for j in q if j!=drop) for q in QUADRANTS for drop in q)
MICRO_31=NEW_PAIR15+L3_16
assert len(NN_PAIRS)==24 and len(PRIOR_EXTRA)==45 and len(NEW_PAIR15)==15 and len(L3_16)==16 and len(MICRO_31)==31
assert not set(NEW_PAIR15).intersection(NN_PAIRS+PRIOR_EXTRA)


def monomials(z,features=MICRO_31):
    """z[...,16] in [0,1] -> z-product features[...,31]"""
    pieces=[torch.prod(z[...,list(f)],dim=-1) for f in features]
    return torch.stack(pieces,dim=-1)

class MicroFineKernel:
    """Exact fixed-cardinality normalization, grouped by n and CUDA-chunked."""
    def __init__(self,rg,chunk=16):
        self.rg=rg;self.chunk=int(chunk);self._cache={}

    def features(self,n,device):
        key=(int(n),str(device))
        if key not in self._cache:
            z=self.rg.micro.get(int(n),device)['states']
            with torch.inference_mode(False),torch.no_grad():
                self._cache[key]=monomials(z).clone()
        return self._cache[key]

    def nll(self,head,d,inds=None):
        """Frozen features + truth bits, exact micro conditional NLL for all mixed blocks.

        Base micro NLL is cached from the very same fine Gibbs distribution;
        only the 31 correction coefficients have gradients. Critical formula:
        NLL=base_NLL + log Z_new - log Z_base - deltaE(truth).
        """
        if inds is None:inds=slice(None)
        h=d['h'][inds];o=d['o'][inds];n=d['n'][inds].long()
        c=d['c'][inds];z=d['z'][inds]
        base_nll=d['micro_base_nll'][inds].double()
        if not torch.equal(z.long().sum(-1),n):raise ValueError('Fine true count violates coarse observation')
        if torch.any((n<1)|(n>15)):raise ValueError('Only mixed cells are expected')
        coeff=head(h,o,n)
        truth_delta=(coeff.double()*monomials(z).double()).sum(-1)
        answer=base_nll.new_empty(len(n))
        for k in range(1,16):
            ix=torch.nonzero(n==k,as_tuple=False).reshape(-1)
            if len(ix)==0:continue
            micro=self.rg.micro.get(k,h.device)
            feats=self.features(k,h.device)
            for jj in ix.split(self.chunk):
                E=self.rg.base_energy(o[jj],c[jj],micro['states'],micro['base_pairs'],micro['pair']).double()
                delta=coeff[jj].double()@feats.double().T
                logz_new=torch.logsumexp(E+delta,dim=-1)
                logz_old=torch.logsumexp(E,dim=-1)
                val=base_nll[jj]+logz_new-logz_old-truth_delta[jj]
                answer=answer.index_copy(0,jj,val)
        if torch.any(~torch.isfinite(answer)) or float(answer.min().detach())< -1e-7:
            raise FloatingPointError('Invalid finite-cardinality fine NLL')
        return answer

    @torch.no_grad()
    def state_nll_and_meso(self,head,h,o,c,n,true_z,meso_target):
        """Exact fine and meso NLL on observed micro label; used only in scoring."""
        coeff=head(h,o,n);micro_loss=torch.empty(len(n),device=h.device,dtype=torch.float64)
        meso_loss=torch.empty_like(micro_loss)
        for k in range(1,16):
            ids=torch.nonzero(n==k,as_tuple=False).flatten()
            if not len(ids):continue
            tab=self.rg.micro.get(k,h.device);mtab=self.rg.meso.get(k,h.device)
            z=tab['states'];states_phi=self.features(k,h.device)
            codes=(true_z.long()*((2**torch.arange(16,device=h.device))[None])).sum(-1)
            allids=mtab['micro_state_ids']
            for ix in ids.split(self.chunk):
                E=self.rg.base_energy(o[ix],c[ix],z,tab['base_pairs'],tab['pair']).double()
                delta=coeff[ix].double()@states_phi.double().T
                energ=E+delta;logz=torch.logsumexp(energ,dim=-1)
                jj=torch.searchsorted(allids,codes[ix])
                if not torch.equal(allids[jj],codes[ix]):raise ValueError('Observed fine state not in support')
                micro_loss[ix]=logz-energ.gather(1,jj[:,None]).squeeze(1)
                probs=torch.softmax(energ,dim=1)
                mass=energ.new_zeros((len(ix),len(mtab['m'])))
                mass.scatter_add_(1,mtab['group'][None,:].expand(len(ix),-1),probs)
                # Numerical accumulation in double, no invented score for zero mass.
                meso_loss[ix]=-torch.log(mass.gather(1,meso_target[ix,None]).squeeze(1))
        if torch.any(micro_loss+1e-8<meso_loss):raise AssertionError('Fine likelihood must not exceed meso event likelihood')
        return micro_loss,meso_loss

    @torch.no_grad()
    def sample(self,head,h,o,c,n,S,seed):
        """Draw exact microstates. No ground-truth fine labels are accepted here."""
        coeff=head(h,o,n)
        draws=torch.zeros((S,len(n),16),device=h.device,dtype=torch.uint8)
        MAP=torch.zeros_like(draws[0]);gen=torch.Generator(device=h.device).manual_seed(int(seed))
        for k in range(1,16):
            ids=torch.nonzero(n==k,as_tuple=False).flatten()
            if not len(ids):continue
            tab=self.rg.micro.get(k,h.device);features=self.features(k,h.device)
            for ix in ids.split(self.chunk):
                E=self.rg.base_energy(o[ix],c[ix],tab['states'],tab['base_pairs'],tab['pair']).double()
                E=E+coeff[ix].double()@features.double().T
                probs=torch.softmax(E,dim=1)
                chosen=torch.multinomial(probs,S,replacement=True,generator=gen).T
                draws[:,ix,:]=tab['states'][chosen].byte()
                MAP[ix]=tab['states'][E.argmax(1)].byte()
        if not torch.equal(draws.long().sum(-1),n[None].expand(S,-1)) or not torch.equal(MAP.long().sum(-1),n):
            raise AssertionError('Strict count conservation broken')
        return draws,MAP


def meso_lift_identity(rg,coef,o,c,k=8,chunk=5):
    """Proof/sanity: any correction depending only on meso counts is exactly an
    ordinary fine-energy correction phi(Bz). RG is not itself a new hypothesis."""
    tab=rg.micro.get(k,o.device);mt=rg.meso.get(k,o.device)
    assert len(o)==len(coef)==len(c)
    energy=rg.base_energy(o,c,tab['states'],tab['base_pairs'],tab['pair']).double()
    coarse_logp,_=rg.coarse(energy,mt['group'],len(mt['m']))
    correction=coef.double()@mt['basis'].double().T
    rg_logit=coarse_logp+correction
    rg_logp=rg_logit-torch.logsumexp(rg_logit,dim=1,keepdim=True)
    micro_delta=correction.gather(1,mt['group'][None,:].expand(len(o),-1))
    direct=energy+micro_delta
    direct_logp=direct-torch.logsumexp(direct,dim=1,keepdim=True)
    # Extra decomposition inside each meso fiber is invariant.
    base_logp=energy-torch.logsumexp(energy,dim=1,keepdim=True)
    factored=base_logp+rg_logp.gather(1,mt['group'][None,:].expand(len(o),-1))-coarse_logp.gather(1,mt['group'][None,:].expand(len(o),-1))
    return float((factored-direct_logp).abs().max())


def mathematical_tests(rg,head_class):
    torch.manual_seed(20261019);kernel=MicroFineKernel(rg,chunk=8)
    assert len(MICRO_31)==31 and len(set(MICRO_31))==31
    # Each micro fine basis has at least one degree of variation within fixed n,
    # which means it is NOT just a reparameterization of RG meso-only correction.
    k=8;fine=rg.micro.get(k,'cpu')['states'];mt=rg.meso.get(k,'cpu')
    basis=monomials(fine).double();microgroup=mt['group']
    within=max(float((basis[microgroup==i]-basis[microgroup==i].mean(0)).abs().max())
               for i in range(len(mt['m'])) if (microgroup==i).sum()>1)
    assert within>0.1
    h=torch.randn(4,32);o=torch.randn(4,40);c=torch.randn(4,45);n=torch.tensor([1,3,8,15])
    z=torch.stack([rg.micro.get(int(nn),'cpu')['states'][0] for nn in n])
    # Base NLL exact from enumeration, independent of correction.
    base=[]
    for ii,nn in enumerate(n):
        t=rg.micro.get(int(nn),'cpu');ener=rg.base_energy(o[ii:ii+1],c[ii:ii+1],t['states'],t['base_pairs'],t['pair'])
        base.append(torch.logsumexp(ener.double(),1)[0]-ener.double()[0,0])
    d={'h':h,'o':o,'n':n,'c':c,'z':z,'micro_base_nll':torch.stack(base)}
    a=head_class();b=head_class();b.load_state_dict(a.state_dict())
    kernel_loss=kernel.nll(a,d);err=float((kernel_loss-d['micro_base_nll']).abs().max())
    assert err<1e-8
    with torch.no_grad():
        a.net[-1].weight.normal_(0,.06);a.net[-1].bias.normal_(0,.05)
    loss=kernel.nll(a,d).mean();loss.backward()
    grads_ok=all(torch.isfinite(p.grad).all() for p in a.parameters() if p.grad is not None)
    assert grads_ok
    draws,point=kernel.sample(a,h,o,c,n,S=16,seed=27)
    assert torch.equal(draws.long().sum(-1),n[None].expand(16,-1))
    # n=8 full-state marginal is normalized to 1 after a genuinely microscopic correction.
    coef=a(h[2:3],o[2:3],n[2:3]);tab=rg.micro.get(8,'cpu')
    corrected=rg.base_energy(o[2:3],c[2:3],tab['states'],tab['base_pairs'],tab['pair']).double()+coef.double()@kernel.features(8,'cpu').double().T
    normerr=abs(float(torch.softmax(corrected,1).sum())-1.)
    err_identity=meso_lift_identity(rg,torch.randn(2,31),torch.randn(2,40),torch.randn(2,45))
    assert normerr<1e-11 and err_identity<1e-10
    return {'zero_inheritance_max_error':err,'normalized_micro_n8_error':normerr,
            'meso_lift_exact_identity_error':err_identity,'within_same_meso_fine_feature_variation':within,
            'all_parameter_gradients_finite':grads_ok,'exact_count_draws_pass':True,
            'trainable_parameters':sum(t.numel() for t in a.parameters()),
            'test_type':'Finite lattice analytical tests with synthetic tensors; not measured remote sensing accuracy'}
