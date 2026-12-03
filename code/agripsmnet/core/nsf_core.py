"""Exact two-scale Gibbs models on a count-constrained 4x4 lattice.

JointNSF: exact p_RG(m|n,I) corrected by meso head times exact
          p_micro(z|m,n,I) corrected by micro head.
FineDual:  identical head features, parameters, microscopic support and
          frozen base; a single globally-normalized fine Gibbs correction.
DirectMesoFine: meso combinatorial-count reference, corrected by an equal
          capacity meso head, times the same microscopic conditional head.

All models are finite probability kernels. No quantum criticality is inferred.
"""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F

MODES=('JointNSF','FineDual','DirectMesoFine')

def _group_logsumexp(energy, group, groups):
    """Stable group logsumexp in float64 (finite 4x4 support)."""
    lz=torch.logsumexp(energy.double(),dim=1)
    mass=energy.new_zeros((len(energy),groups),dtype=torch.double)
    mass=mass.scatter_add(1,group[None,:].expand(len(energy),-1),
                          torch.exp(energy.double()-lz[:,None]))
    if torch.any(mass<=0) or not torch.isfinite(mass).all():
        raise FloatingPointError('Exact RG group mass underflow/invalid')
    return torch.log(mass)+lz[:,None],lz

class ExactScaleKernel:
    def __init__(self,rg,monomials,chunk=16):
        self.rg=rg;self.monomials=monomials;self.chunk=int(chunk);self._phi={}

    def phi_features(self,n,device):
        key=(int(n),str(device))
        if key not in self._phi:
            z=self.rg.micro.get(int(n),device)['states']
            with torch.no_grad():self._phi[key]=self.monomials(z).clone()
        return self._phi[key]

    def _features(self,k,device):
        mt=self.rg.meso.get(int(k),device);mic=self.rg.micro.get(int(k),device)
        return mt,mic,self.phi_features(k,device)

    def _truth_state_idx(self,z,tab):
        code=(z.long()*(2**torch.arange(16,device=z.device))[None,:]).sum(1)
        ids=tab['micro_state_ids'];pos=torch.searchsorted(ids,code)
        if not torch.equal(ids[pos],code):raise ValueError('Fine label not in fixed-count support')
        return pos

    def _scores(self,mode,base_micro,meso,extra_micro,mcount,meso_tab,group,prior_logp=None):
        """Return exact normalized log micro weights for any candidate.

        base_micro: B x valid fixed-count micro states, unnormalized logits.
        meso/extra_micro: Bx(# meso states)/(# micro states) corrections.
        """
        G=int(mcount)
        if mode=='FrozenExtraPair':
            return F.log_softmax(base_micro.double(),dim=1)
        if mode in ('RGResidual','PretrainedComposite','JointNSF','DirectMesoFine'):
            em=base_micro.double()+extra_micro.double()
            logZ_m,_=_group_logsumexp(em,group,G)
            logcond=em-logZ_m.gather(1,group[None,:].expand(len(em),-1))
            if mode=='DirectMesoFine':
                logits=meso_tab['comb_logp'].double()[None,:]+meso.double()
            else:
                if prior_logp is None:raise ValueError('Missing exact RG marginal for model')
                logits=prior_logp.double()+meso.double()
            logm=F.log_softmax(logits,dim=1)
            return logcond+logm.gather(1,group[None,:].expand(len(em),-1))
        if mode in ('FineEnergy31','FineDual'):
            em=base_micro.double()+extra_micro.double()+meso.double().gather(1,group[None,:].expand(len(base_micro),-1))
            return F.log_softmax(em,dim=1)
        raise ValueError(mode)

    def logprobs(self,mode,h,o,c,n,m_head=None,f_head=None,
                 rg_head=None,f_pretrained=None):
        """Yield (original batch indices, fine states, meso states, log micro pmf).
        No fine truth appears in this interface. Supports mixed n=1,...,15.
        """
        if mode not in ('FrozenExtraPair','RGResidual','FineEnergy31','PretrainedComposite',*MODES):raise ValueError(mode)
        for k in range(1,16):
            idxs=torch.nonzero(n==k,as_tuple=False).flatten()
            if not len(idxs):continue
            mt,mi,ph=self._features(k,h.device)
            for idx in idxs.split(self.chunk):
                a=o[idx];b=c[idx];H=h[idx];N=n[idx]
                energy=self.rg.base_energy(a,b,mi['states'],mi['base_pairs'],mi['pair']).double()
                base_logm=None
                if mode not in ('FrozenExtraPair','FineEnergy31','FineDual'):
                    base_logm,_=self.rg.coarse(energy,mt['group'],len(mt['m']))
                z_m=None;z_f=None
                if mode in ('RGResidual','PretrainedComposite'):
                    z_m=rg_head(H,a,N).double()@mt['basis'].double().T
                elif mode in ('JointNSF','FineDual','DirectMesoFine'):
                    z_m=m_head(H,a,N).double()@mt['basis'].double().T
                else:z_m=energy.new_zeros((len(idx),len(mt['m'])))
                if mode in ('FineEnergy31','PretrainedComposite'):
                    z_f=f_pretrained(H,a,N).double()@ph.double().T
                elif mode in MODES:z_f=f_head(H,a,N).double()@ph.double().T
                else:z_f=torch.zeros_like(energy)
                lp=self._scores(mode,energy,z_m,z_f,len(mt['m']),mt,mt['group'],base_logm)
                yield idx,mi['states'],mt,lp

    def nll(self,mode,data,m_head=None,f_head=None,rg_head=None,f_pretrained=None,return_components=False):
        h,o,c,n,z=data['h'],data['o'],data['c'],data['n'],data['z']
        parts=[]
        ans=torch.empty(len(n),device=n.device,dtype=torch.double)
        meso=torch.empty_like(ans)
        for idx,states,tab,lp in self.logprobs(mode,h,o,c,n,m_head,f_head,rg_head,f_pretrained):
            j=self._truth_state_idx(z[idx],tab)
            micro_nll=-lp.gather(1,j[:,None]).squeeze(1)
            if not torch.isfinite(micro_nll).all() or bool((micro_nll< -1e-9).any()):
                raise FloatingPointError('Invalid microscopic likelihood')
            # Marginalize the exact fine categorical distribution over the 4 sub-counts.
            mass=lp.new_zeros((len(lp),len(tab['m'])),dtype=torch.double)
            mass=mass.scatter_add(1,tab['group'][None,:].expand(len(lp),-1),torch.exp(lp))
            m_idx=data['target'][idx]
            if not bool((m_idx>=0).all()) or int(m_idx.max())>=len(tab['m']):raise ValueError('Invalid meso target')
            meso_loss=-torch.log(mass.gather(1,m_idx[:,None]).squeeze(1))
            ans=ans.index_copy(0,idx,micro_nll)
            meso=meso.index_copy(0,idx,meso_loss)
        return (ans,meso) if return_components else ans

    @torch.no_grad()
    def distribution_for_crop(self,mode,h,o,c,n,m_head=None,f_head=None,rg_head=None,f_pretrained=None,
                              samples=16,seed=7):
        """Per-crop exact pixel marginals, optional 16 samples + exact MAP.
        Inputs must be coarse-derived; no ground-truth z accepted.
        """
        S=int(samples);Q=len(n);B=torch.zeros((S,Q,16),device=h.device,dtype=torch.uint8)
        P=torch.empty((Q,16),device=h.device,dtype=torch.double)
        MAP=torch.zeros((Q,16),device=h.device,dtype=torch.uint8)
        gen=torch.Generator(device=h.device).manual_seed(int(seed))
        for idx,states,tab,lp in self.logprobs(mode,h,o,c,n,m_head,f_head,rg_head,f_pretrained):
            prob=torch.exp(lp)
            q=torch.multinomial(prob,S,replacement=True,generator=gen).T
            B[:,idx,:]=states[q].to(torch.uint8)
            P[idx]=prob@states.double()
            MAP[idx]=states[lp.argmax(1)].to(torch.uint8)
        if Q and (not torch.equal(B.sum(-1).long(),n[None].expand(S,-1)) or
                  not torch.equal(MAP.sum(-1).long(),n)):
            raise AssertionError('Sample/MAP violates fixed counts')
        if Q and float((P.sum(-1)-n.double()).abs().max())>2e-8:
            raise AssertionError('Exact marginal probability violates expected count')
        return B,MAP,P


def mathematical_tests(rg,head_class,monomials):
    from math import comb
    torch.manual_seed(20261022)
    kernel=ExactScaleKernel(rg,monomials,chunk=4)
    # All 65,536 microstates, 85 meso allocations at n=8.
    assert sum(len(rg.micro.cpu[n]['states']) for n in range(17))==65536
    assert len(rg.meso.cpu[8]['m'])==85 and len(rg.micro.cpu[8]['states'])==comb(16,8)
    ns=torch.tensor([1,4,8,15]);h=torch.randn(4,32);o=torch.randn(4,40);c=torch.randn(4,45)
    zz=torch.stack([rg.micro.get(int(k),'cpu')['states'][0] for k in ns]);target=[]
    for i,k in enumerate(ns.tolist()):
        mt=rg.meso.get(k,'cpu');bits=rg.meso.cpu[k]['micro_state_ids']
        code=rg.meso.cpu[k]['codes'][rg.meso.cpu[k]['group'][0]]
        j=torch.searchsorted(mt['codes'],code)
        target.append(j)
    data={'h':h,'o':o,'c':c,'n':ns,'z':zz,'target':torch.stack(target)}
    first=head_class();second=head_class();second.load_state_dict(first.state_dict())
    # Zero-initialized joint & matched fine Gibbs correction inherit same p0(z).
    loss0=kernel.nll('FrozenExtraPair',data)
    err0=float((loss0-kernel.nll('JointNSF',data,first,second)).abs().max().detach())
    err1=float((loss0-kernel.nll('FineDual',data,first,second)).abs().max().detach())
    if max(err0,err1)>1e-10:raise AssertionError('Zero-initialization inheritance failed')
    # If no micro correction, RG meso lift and direct micro energy are EXACTLY equal.
    with torch.no_grad():first.net[-1].weight.normal_(std=.03)
    err2=float((kernel.nll('JointNSF',data,first,second)-kernel.nll('FineDual',data,first,second)).abs().max().detach())
    assert err2<1e-10
    # Nonzero micro head, both kernels are normalized and differentiable.
    with torch.no_grad():second.net[-1].weight.normal_(std=.03)
    zero_grad=True;different=0.
    for mode in ('JointNSF','FineDual','DirectMesoFine'):
        first.zero_grad(set_to_none=True);second.zero_grad(set_to_none=True)
        L=kernel.nll(mode,data,first,second).mean();L.backward()
        for p in list(first.parameters())+list(second.parameters()):
            if p.grad is not None:zero_grad=zero_grad and bool(torch.isfinite(p.grad).all())
        different=max(different,abs(float(L.detach())-float(kernel.nll('FrozenExtraPair',data).mean().detach())))
    assert zero_grad and different>0
    sample,mp,prob=kernel.distribution_for_crop('JointNSF',h,o,c,ns,first,second,samples=8)
    assert int((sample.sum(-1)-ns[None]).abs().max())==0
    assert float((prob.sum(-1)-ns).abs().max())<2e-8
    # Full 12,870-state normalization of real nonzero heads.
    check=[]
    for idx,states,tab,lp in kernel.logprobs('JointNSF',h[2:3],o[2:3],c[2:3],ns[2:3],first,second):
        check.append(abs(float(torch.exp(lp).sum())-1.))
    assert max(check)<2e-12
    return {'zero_initialized_joint_inherits_base_error':err0,
        'zero_initialized_finedual_inherits_base_error':err1,
        'meso_lift_identity_error':err2,
        'fully_normalized_n8_error':max(check),
        'gradient_all_finite':zero_grad,
        'microstates_total':65536,'midstates_n8':85,
        'samples_preserve_count':True,'marginals_preserve_expected_count':True,
        'note':'Synthetic tensor mathematical test only; no real-domain performance is implied.'}
