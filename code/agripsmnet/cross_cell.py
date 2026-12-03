"""Count-conserved cross-cell Gibbs inference with checkerboard block updates."""
import math
import torch
from torch import nn
from .model import mode


def graph(rows, cols, block_side=4, device='cpu'):
    a, b = [], []
    s = block_side
    for y in range(rows):
        for x in range(cols):
            node = y * cols + x
            if x + 1 < cols:
                for k in range(s):
                    a.append(node*s*s+k*s+s-1); b.append((node+1)*s*s+k*s)
            if y + 1 < rows:
                for k in range(s):
                    a.append(node*s*s+(s-1)*s+k); b.append((node+cols)*s*s+k)
    return torch.tensor(a, device=device, dtype=torch.long), torch.tensor(b, device=device, dtype=torch.long)


def unfold(x, rows=32, cols=32, side=4):
    return x.reshape(-1, rows, cols, side, side).permute(0,1,3,2,4).reshape(-1, rows*side, cols*side)


def target_blocks(y, rows=32, cols=32, side=4):
    return y.reshape(-1,rows,side,cols,side).permute(0,1,3,2,4).reshape(-1,side*side)


def state_index(states, target):
    power = 2 ** torch.arange(states.shape[1], device=states.device, dtype=torch.long)
    code = (states.long() * power).sum(1)
    target_code = (target.long() * power).sum(1)
    order = code.argsort()
    pos = torch.searchsorted(code[order], target_code)
    if bool((pos >= len(code)).any()) or not torch.equal(code[order][pos], target_code):
        raise ValueError('Configuration lies outside the supplied count support')
    return order[pos]


@torch.no_grad()
def build_local(model, rgb, counts):
    """Create frozen local distributions. Fine labels are not an input."""
    if rgb.shape[1:] != (3,32,32) or counts.shape != (len(rgb),1,32,32):
        raise ValueError('Expected coarse RGB and integer per-cell counts')
    if not torch.equal(counts, counts.round()) or (counts < 0).any() or (counts > 16).any():
        raise ValueError('Invalid counts')
    device = rgb.device; batch = len(rgb)
    n = counts.reshape(-1).long()
    mixed = (n > 0) & (n < 16)
    h = model.base.backbone(torch.cat([rgb,counts.to(rgb.dtype)/16],1)).reshape(-1,32)
    nodes = mixed.nonzero().flatten()
    hh = h[nodes]; o = model.base.head(hh); c = model.extra(hh,o,n[nodes])
    pieces = {}
    if len(nodes):
        for idx, states, tab, lp in model.kernel.logprobs(mode(model.variant),hh,o,c,n[nodes],*model.heads):
            count = int(n[nodes[idx[0]]])
            pieces.setdefault(count, []).append((nodes[idx], states, lp))
    groups = []
    for count, parts in sorted(pieces.items()):
        groups.append(dict(count=count,nodes=torch.cat([p[0] for p in parts]),
                           states=parts[0][1].double(), lp0=torch.cat([p[2] for p in parts])))
    base_mu = (n == 16).double()[:,None].expand(-1,16).clone()
    for g in groups: base_mu[g['nodes']] = g['lp0'].exp() @ g['states']
    a,b = graph(32,32,device=device)
    offset = torch.arange(batch,device=device)[:,None]*1024*16
    a=(a[None]+offset).flatten(); b=(b[None]+offset).flatten()
    active = mixed[a//16] | mixed[b//16]
    a,b = a[active],b[active]
    u,v = a//16,b//16
    color=((torch.arange(len(n),device=device)//32)+(torch.arange(len(n),device=device)%32))%2
    x=rgb.permute(0,2,3,1).reshape(-1,3); f=n.float()[:,None]/16
    # Symmetric endpoint features; the same network is shared by both directions.
    mean_diff=lambda z: torch.cat([(z[u]+z[v])/2,(z[u]-z[v]).abs()],1)
    # Boundary phase must refer to the coordinate along the physical edge.
    horizontal=(v-u)==1
    phase=torch.where(horizontal,(a%16)//4,(a%16)%4).float()[:,None]/3
    ma=base_mu.reshape(-1)[a].float()[:,None]; mb=base_mu.reshape(-1)[b].float()[:,None]
    features=torch.cat([mean_diff(h),mean_diff(x),mean_diff(f),(ma+mb)/2,(ma-mb).abs(),phase],1)
    assert features.shape[1]==75
    return dict(n=n,groups=groups,a=a,b=b,color=color,features=features,base_mu=base_mu,
                shape=(batch,32,32),side=4)


def move_field(field,device):
    out={k:(v.to(device) if isinstance(v,torch.Tensor) else v) for k,v in field.items() if k!='groups'}
    out['groups']=[{k:(v.to(device) if isinstance(v,torch.Tensor) else v) for k,v in g.items()} for g in field['groups']]
    return out


def external_field(mu,a,b,weight):
    flat=mu.reshape(-1)
    h=torch.zeros_like(flat)
    h.index_add_(0,a,weight*(1-2*flat[b]))
    h.index_add_(0,b,weight*(1-2*flat[a]))
    return h.reshape_as(mu)


def free_energy(field,lps,mu,weight):
    local=sum((lp.exp()*(lp-g['lp0'])).sum() for g,lp in zip(field['groups'],lps))
    a,b=field['a'],field['b'];m=mu.reshape(-1)
    return local+(weight*(m[a]+m[b]-2*m[a]*m[b])).sum()


@torch.no_grad()
def infer(field,weight,sweeps=5,diagnostics=False):
    """Predict using local probabilities and observed coarse inputs only."""
    if sweeps<0:raise ValueError('Negative sweep count')
    weight=torch.as_tensor(weight,device=field['n'].device,dtype=torch.float64)
    if weight.ndim==0:weight=weight.expand(len(field['a']))
    if weight.shape!=(len(field['a']),) or not torch.isfinite(weight).all() or (weight<0).any():
        raise ValueError('Finite nonnegative weight required for every active edge')
    mu=field['base_mu'].clone();lps=[g['lp0'].clone() for g in field['groups']]
    trace=[float(free_energy(field,lps,mu,weight))] if diagnostics else []
    max_count_error=float((mu.sum(1)-field['n']).abs().max())
    if bool((weight!=0).any()):
        for _ in range(sweeps):
            for color in [0,1]:
                h=external_field(mu,field['a'],field['b'],weight)
                for j,g in enumerate(field['groups']):
                    select=(field['color'][g['nodes']]==color).nonzero().flatten()
                    for ids in select.split(128):
                        if not len(ids):continue
                        lp=torch.log_softmax(g['lp0'][ids]-h[g['nodes'][ids]]@g['states'].T,1)
                        lps[j][ids]=lp;mu[g['nodes'][ids]]=lp.exp()@g['states']
                max_count_error=max(max_count_error,float((mu.sum(1)-field['n']).abs().max()))
                if diagnostics:trace.append(float(free_energy(field,lps,mu,weight)))
    maps=(field['n']==mu.shape[1]).double()[:,None].expand_as(mu).clone()
    for g,lp in zip(field['groups'],lps):maps[g['nodes']]=g['states'][lp.argmax(1)]
    if not torch.equal(maps.sum(1).long(),field['n']):raise AssertionError('MAP count conservation')
    if max_count_error>1e-8:raise AssertionError(f'Marginal count conservation: {max_count_error}')
    return dict(map_blocks=maps.bool(),mu=mu,lps=lps,free_energy=trace,max_count_error=max_count_error)


def predictive_nll(field,result,target):
    """Score predictive block factors, separately from the joint field normalizer."""
    losses=[];nodes=[]
    for g,lp in zip(field['groups'],result['lps']):
        ix=state_index(g['states'],target[g['nodes']])
        losses.append(-lp.gather(1,ix[:,None])[:,0]);nodes.append(g['nodes'])
    if not losses:return target.new_zeros(0,dtype=torch.float64),field['n'].new_zeros(0)
    return torch.cat(losses),torch.cat(nodes)


class EdgeWeightNet(nn.Module):
    def __init__(self,mean,std,initial=.25,hidden=32,max_weight=4.):
        super().__init__()
        self.register_buffer('mean',mean.float());self.register_buffer('std',std.float().clamp_min(1e-4))
        self.max_weight=max_weight
        self.net=nn.Sequential(nn.Linear(len(mean),hidden),nn.SiLU(),nn.Linear(hidden,1))
        nn.init.zeros_(self.net[-1].weight)
        ratio=min(.999,max(.001,float(initial)/max_weight))
        nn.init.constant_(self.net[-1].bias,math.log(ratio/(1-ratio)))
    def forward(self,features):
        return self.max_weight*torch.sigmoid(self.net((features-self.mean)/self.std)[:,0])


def conditional_pseudolikelihood(field,weight,target,chunk=128):
    """Training objective conditioned on training-set neighboring fine labels."""
    h=external_field(target.double(),field['a'],field['b'],weight.double())
    loss=weight.sum()*0;total=0
    for g in field['groups']:
        for start in range(0,len(g['nodes']),chunk):
            nodes=g['nodes'][start:start+chunk]
            logits=g['lp0'][start:start+chunk]-h[nodes]@g['states'].T
            ix=state_index(g['states'],target[nodes])
            loss=loss+(torch.logsumexp(logits,1)-logits.gather(1,ix[:,None])[:,0]).sum()
            total+=len(nodes)
    return loss,total
