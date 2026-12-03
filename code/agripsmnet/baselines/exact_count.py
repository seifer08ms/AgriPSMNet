"""Exact cardinality-conditioned Gibbs distribution on 4x4 binary cells.

For scores s_i and known count n, p(y|n,s) = exp(y.s) / e_n(exp(s)),
where y_i in {0,1}, sum_i y_i=n. No 2**16 enumeration in training.
"""
from __future__ import annotations
import torch
import torch.nn.functional as F

CELL = 4


def blocks(t: torch.Tensor) -> torch.Tensor:
    """[B,H,W] or [B,1,H,W] -> [B,H//4*W//4,16] (row-major)."""
    if t.ndim == 3: t = t.unsqueeze(1)
    if t.ndim != 4 or t.shape[1] != 1:
        raise ValueError(f"expect Bx1xHxW, got {tuple(t.shape)}")
    if t.shape[-2] % CELL or t.shape[-1] % CELL:
        raise ValueError("H/W must be multiples of 4")
    return F.unfold(t, kernel_size=CELL, stride=CELL).transpose(1,2).contiguous()


def log_partition(scores: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """Exact log e_n(exp(scores)), output same leading shape as counts.

    scores [...,16], counts [...] in 0..16. All intermediate log coefficients
    are finite; avoids logaddexp(-inf,-inf) and its NaN gradient.
    """
    if scores.shape[-1] != 16: raise ValueError("expected 16 scores per block")
    counts=counts.long()
    if bool(((counts<0)|(counts>16)).any()): raise ValueError('invalid exact count')
    flat=scores.reshape(-1,16).float()
    dp=flat.new_zeros((flat.shape[0],1))
    for i in range(16):
        v=flat[:,i:i+1]
        first=dp[:,:1]
        middle=torch.logaddexp(dp[:,1:],dp[:,:-1]+v) if i else dp[:,:0]
        last=dp[:,-1:]+v
        dp=torch.cat((first,middle,last),dim=1)
    return dp.gather(1,counts.reshape(-1,1)).reshape(counts.shape)


def loss_and_parts(logits: torch.Tensor, target: torch.Tensor):
    """Sum of exact conditional NLL over mixed blocks; count and stats.

    Sum (not mean) returned so training can normalize by the mixed-block count
    across accumulated microbatches if needed.
    """
    s=blocks(logits.float())
    y=blocks(target.float())
    n=y.sum(-1).long()
    if not bool(((y==0)|(y==1)).all()): raise ValueError('target must be binary')
    mixed=(n>0)&(n<16)
    z=log_partition(s,n)
    nll=(z-(s*y).sum(-1))
    # Use only mixed: pure counts are fully determined.
    total=nll[mixed].sum() if bool(mixed.any()) else logits.sum()*0.0
    num=int(mixed.sum().item())
    return total, num, nll, mixed


def map_binary(logits: torch.Tensor, target: torch.Tensor):
    """Constrained MAP with known counts from target; tie breaks by torch.topk."""
    s=blocks(logits)
    y=blocks(target)
    n=y.sum(-1).long()
    indices=s.argsort(dim=-1,descending=True,stable=True)
    ranks=torch.empty_like(indices)
    order=torch.arange(16,device=s.device).view(1,1,16).expand_as(indices)
    ranks.scatter_(-1,indices,order)
    selected=(ranks<n.unsqueeze(-1)).float()
    B,_,H,W=logits.shape
    result=F.fold(selected.transpose(1,2),(H,W),kernel_size=CELL,stride=CELL)
    return result


def marginals(logits: torch.Tensor, target: torch.Tensor):
    """Exact per-pixel probability with autograd differentiation of log Z.

    Does not retain the model graph and requires memory per evaluation microbatch.
    """
    s=blocks(logits.detach().float()).requires_grad_(True)
    y=blocks(target.float())
    n=y.sum(-1).long()
    with torch.enable_grad():
        z=log_partition(s,n)
        p,=torch.autograd.grad(z.sum(),s)
    B,_,H,W=logits.shape
    return F.fold(p.detach().transpose(1,2),(H,W),kernel_size=CELL,stride=CELL)


def uniform_mixed_baseline(target: torch.Tensor):
    n=blocks(target.float()).sum(-1).long()
    from math import comb,log
    tab=torch.tensor([log(comb(16,i)) for i in range(17)],device=n.device)
    mixed=(n>0)&(n<16)
    return (tab[n][mixed].sum().item(),int(mixed.sum().item()))
