"""Contextual fixed-count mixture of MF-U-Net and learned Gibbs experts."""
import itertools,math
import torch
from torch import nn
from torch.nn import functional as F
from .cross_cell import target_blocks,unfold

VARIANTS=('full','uniform_gate','global_gate','without_pair','without_meso','without_rgb','without_gibbs')


class ResidualBlock(nn.Module):
    def __init__(self,width,dilation):
        super().__init__()
        self.body=nn.Sequential(nn.Conv2d(width,width,3,padding=dilation,dilation=dilation),nn.GroupNorm(8,width),nn.SiLU(),nn.Conv2d(width,width,3,padding=1),nn.GroupNorm(8,width))
    def forward(self,x):return F.silu(x+self.body(x))


class ContextMoE(nn.Module):
    def __init__(self,variant='full',width=64):
        super().__init__();assert variant in VARIANTS;self.variant=variant
        self.stem=nn.Sequential(nn.Conv2d(36,width,3,padding=1),nn.GroupNorm(8,width),nn.SiLU())
        self.body=nn.Sequential(*[ResidualBlock(width,d) for d in [1,2,4]])
        self.head=nn.Conv2d(width,50,1)
        nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            self.head.bias[16:40]=-4.
            self.head.bias[46:49]=torch.tensor([.05,.45,.50]).log()
            self.head.bias[49]=math.log((1.-.1)/(3.-1.))
        if variant=='global_gate':self.global_gate=nn.Parameter(torch.tensor([.05,.45,.5]).log())

    def forward(self,rgb,counts,native,symmetric):
        def tiles(x):return target_blocks(x).reshape(-1,32,32,16).permute(0,3,1,2)
        a,b=tiles(native),tiles(symmetric)
        a=a-a.mean(1,keepdim=True);b=b-b.mean(1,keepdim=True)
        image=rgb if self.variant!='without_rgb' else torch.zeros_like(rgb)
        x=torch.cat([image,counts.float()/16,a/8,b/8],1)
        h=self.head(self.body(self.stem(x))).permute(0,2,3,1).reshape(-1,50)
        delta=4*torch.tanh(h[:,:16]/4);delta=delta-delta.mean(1,keepdim=True)
        pair=F.softplus(h[:,16:40]).clamp_max(4)
        if self.variant=='without_pair':pair=pair*0
        meso=2*torch.tanh(h[:,40:46]/2)
        if self.variant=='without_meso':meso=meso*0
        gate=h[:,46:49]
        if self.variant=='global_gate':gate=self.global_gate[None].expand(len(h),-1)
        if self.variant=='uniform_gate':gate=gate*0
        if self.variant=='without_gibbs':gate=gate.masked_fill(torch.arange(3,device=h.device)[None]==2,-torch.inf)
        beta=.1+2.9*h[:,49].sigmoid()
        return dict(delta=delta.double(),pair=pair.double(),meso=meso.double(),logw=gate.double().log_softmax(1),beta=beta.double())


class FixedCount:
    def __init__(self,device):
        edges=[(i*4+j,i*4+j+1) for i in range(4) for j in range(3)]+[(i*4+j,(i+1)*4+j) for i in range(3) for j in range(4)]
        self.a=torch.tensor([a for a,b in edges],device=device);self.b=torch.tensor([b for a,b in edges],device=device)
        self.tables={};self.power=2**torch.arange(16,device=device,dtype=torch.long)
        for n in range(1,16):
            z=torch.zeros(math.comb(16,n),16,device=device,dtype=torch.float64)
            indices=torch.tensor(list(itertools.combinations(range(16),n)),device=device)
            z.scatter_(1,indices,1.)
            codes=(z.long()*self.power).sum(1);order=codes.argsort();z=z[order];codes=codes[order]
            q=z.reshape(-1,2,2,2,2).sum((2,4)).reshape(-1,4)/4
            coarse=torch.stack([(q[:,i]-q[:,j]).square() for i,j in itertools.combinations(range(4),2)],1)
            self.tables[n]=(z,torch.cat([(z[:,self.a]-z[:,self.b]).abs(),coarse],1),codes)

    def groups(self,n,chunk=128):
        for count,(z,edge,codes) in self.tables.items():
            for ids in (n==count).nonzero().flatten().split(chunk):
                if len(ids):yield ids,z,edge,codes

    def logprob(self,params,native,symmetric,ids,z,edge,expert=None):
        native=native[ids].double();symmetric=symmetric[ids].double()
        a=(native@z.T).log_softmax(1);b=(symmetric@z.T).log_softmax(1)
        if expert=='C0':return a
        if expert=='T1':return b
        c=((params['beta'][ids,None]*symmetric+params['delta'][ids])@z.T-params['pair'][ids]@edge[:,:24].T-params['meso'][ids]@edge[:,24:].T).log_softmax(1)
        return torch.logsumexp(torch.stack([a,b,c],1)+params['logw'][ids,:,None],1)

    def loss(self,params,native,symmetric,n,target):
        loss=params['delta'].sum()*0;cells=0
        for ids,z,edge,codes in self.groups(n):
            lp=self.logprob(params,native,symmetric,ids,z,edge);p=lp.exp();mu=p@z;y=target[ids].double()
            code=(y.long()*self.power).sum(1);ix=torch.searchsorted(codes,code);assert torch.equal(codes[ix],code)
            nll=-lp.gather(1,ix[:,None])[:,0]
            brier=(mu-y).square().sum(1)
            pairs=y[:,:,None]*(1-y[:,None,:]);rank=(F.relu(.1-mu[:,:,None]+mu[:,None,:])*pairs).sum((1,2))/pairs.sum((1,2))
            trueedge=(y[:,self.a]-y[:,self.b]).abs();edgeloss=(p@edge[:,:24]-trueedge).square().mean(1)
            loss=loss+(nll+brier+16*rank+4*edgeloss).sum();cells+=len(ids)
        return loss/max(1,cells)+.001*params['delta'].square().mean(),cells

    @torch.no_grad()
    def predict(self,params,native,symmetric,n,target=None,expert=None):
        mu=(n==16).double()[:,None].expand(-1,16).clone();nll=torch.zeros_like(n,dtype=torch.float64)
        for ids,z,edge,codes in self.groups(n):
            lp=self.logprob(params,native,symmetric,ids,z,edge,expert)
            assert lp.logsumexp(1).abs().max()<1e-9
            mu[ids]=lp.exp()@z
            if target is not None:
                code=(target[ids].long()*self.power).sum(1);ix=torch.searchsorted(codes,code);assert torch.equal(codes[ix],code)
                nll[ids]=-lp.gather(1,ix[:,None])[:,0]
        assert (mu.sum(1)-n).abs().max()<1e-8
        order=mu.argsort(dim=1,descending=True,stable=True);pred=torch.zeros_like(mu,dtype=torch.bool)
        pred.scatter_(1,order,torch.arange(16,device=n.device)[None]<n[:,None])
        assert torch.equal(pred.sum(1),n)
        return dict(mu=mu,pred=pred,nll=nll)
