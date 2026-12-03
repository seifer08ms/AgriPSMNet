"""Exact count mixtures for conditionally independent subpixel scores."""
import torch
from torch.nn import functional as F


def all_log_partitions(scores):
    if scores.shape[-1]!=16:raise ValueError('Expected 16 subpixel scores')
    shape=scores.shape[:-1];flat=scores.reshape(-1,16).double();dp=flat.new_zeros((len(flat),1))
    for i in range(16):
        value=flat[:,i:i+1]
        middle=torch.logaddexp(dp[:,1:],dp[:,:-1]+value) if i else dp[:,:0]
        dp=torch.cat([dp[:,:1],middle,dp[:,-1:]+value],1)
    return dp.reshape(*shape,17)


def mixture_from_scores(scores,q):
    """Input [B,1024,16] logits and [B,1024,17] count distribution; no labels."""
    if q.shape!=(*scores.shape[:-1],17):raise ValueError('Count distribution shape mismatch')
    if not torch.isfinite(scores).all() or not torch.isfinite(q).all() or (q<0).any() or (q.sum(-1)<=0).any():raise ValueError('Invalid scores or count probabilities')
    q=q.detach().double();q=q/q.sum(-1,keepdim=True)
    with torch.enable_grad():
        s=scores.detach().double().requires_grad_(True)
        partitions=all_log_partitions(s)
        probabilities,=torch.autograd.grad((q*partitions).sum(),s)
    partitions=partitions.detach();probabilities=probabilities.detach();mode=q.argmax(-1)
    order=scores.argsort(dim=-1,descending=True,stable=True);rank=torch.empty_like(order)
    rank.scatter_(-1,order,torch.arange(16,device=scores.device).expand_as(order))
    maps=rank<mode[...,None]
    mean=(q*torch.arange(17,device=q.device)).sum(-1)
    if (probabilities.sum(-1)-mean).abs().max()>1e-8:raise AssertionError('Independent count mixture failed conservation')
    if probabilities.min()<-1e-9 or probabilities.max()>1+1e-9:raise AssertionError('Invalid occupancy probability')
    return dict(probability=probabilities.clamp(0,1),map=maps,log_partition=partitions,q=q,expected_count=mean)


def fold_blocks(blocks):
    b,n,k=blocks.shape
    if n!=1024 or k!=16:raise ValueError('Expected 32x32 cells')
    return blocks.reshape(b,32,32,4,4).permute(0,1,3,2,4).reshape(b,128,128)
