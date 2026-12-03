"""Exact-count block factors with confidence-adaptive fine-grid Potts costs."""
import torch
from torch import nn
from .cross_cell import external_field
from .iou_refinement import refine_field


def internal_edges(side=4, device='cpu'):
    a, b = [], []
    for y in range(side):
        for x in range(side):
            i = y * side + x
            if x + 1 < side:
                a.append(i); b.append(i + 1)
            if y + 1 < side:
                a.append(i); b.append(i + side)
    return torch.tensor(a, device=device), torch.tensor(b, device=device)


@torch.no_grad()
def prepare_geometry(field, logits):
    """Geometry depends only on encoder logits and supplied coarse counts."""
    logits = logits.double()
    # Cell-wise constants cancel under the exact-count support.
    logits = logits - logits.mean(1, keepdim=True)
    neutral = dict(field, groups=[dict(g, lp0=torch.zeros_like(g['lp0'])) for g in field['groups']])
    independent = refine_field(neutral, logits)
    marginal = independent['base_mu']
    ia, ib = internal_edges(field['side'], logits.device)
    groups = []
    for g in field['groups']:
        p = marginal[g['nodes']]
        groups.append(dict(
            unary=logits[g['nodes']] @ g['states'].T,
            squared_difference=(p[:, ia] - p[:, ib]).square(),
            state_disagreement=(g['states'][:, ia] - g['states'][:, ib]).abs()))
    flat = marginal.reshape(-1)
    return dict(groups=groups, marginal=marginal, ia=ia, ib=ib,
                cross_squared_difference=(flat[field['a']] - flat[field['b']]).square())


def geometry_field(field, geometry, weights, remove_internal=False, remove_cross=False):
    groups = []
    size = field['side'] ** 2
    mu = (field['n'] == size).double()[:, None].expand(-1, size).clone()
    for g, geo in zip(field['groups'], geometry['groups'], strict=True):
        score = weights['alpha'] * g['lp0'] + weights['beta'] * geo['unary']
        if not remove_internal:
            gate = torch.exp(-weights['gamma'] * geo['squared_difference'])
            score = score - weights['coupling'] * (gate @ geo['state_disagreement'].T)
        lp = torch.log_softmax(score, 1)
        groups.append(dict(g, lp0=lp))
        mu = mu.index_copy(0, g['nodes'], lp.exp() @ g['states'])
    edge = weights['coupling'] * torch.exp(-weights['gamma'] * geometry['cross_squared_difference'])
    if remove_cross:
        edge = edge * 0.
    return dict(field, groups=groups, base_mu=mu), edge


def differentiable_geometry_solver(field, edge, sweeps=5):
    mu = field['base_mu']
    lps = [g['lp0'] for g in field['groups']]
    for _ in range(sweeps):
        for color in [0, 1]:
            h = external_field(mu, field['a'], field['b'], edge)
            for j, g in enumerate(field['groups']):
                ids = (field['color'][g['nodes']] == color).nonzero().flatten()
                if len(ids):
                    lp = torch.log_softmax(g['lp0'][ids] - h[g['nodes'][ids]] @ g['states'].T, 1)
                    lps[j] = lps[j].index_copy(0, ids, lp)
                    mu = mu.index_copy(0, g['nodes'][ids], lp.exp() @ g['states'])
    return dict(mu=mu, lps=lps)


def boundary_event_brier(field, geometry, result, target):
    """Train-only squared error of fine-edge class-disagreement probabilities."""
    total = result['mu'].sum() * 0.
    count = 0
    ia, ib = geometry['ia'], geometry['ib']
    for g, geo, lp in zip(field['groups'], geometry['groups'], result['lps'], strict=True):
        expected = lp.exp() @ geo['state_disagreement']
        truth = (target[g['nodes']][:, ia] - target[g['nodes']][:, ib]).abs().double()
        total = total + (expected - truth).square().sum()
        count += expected.numel()
    p = result['mu'].reshape(-1)
    t = target.reshape(-1).double()
    a, b = field['a'], field['b']
    if len(a):
        expected = p[a] + p[b] - 2 * p[a] * p[b]
        truth = (t[a] - t[b]).abs()
        total = total + (expected - truth).square().sum()
        count += len(a)
    return total / max(1, count)


class GeometryCoefficients(nn.Module):
    def __init__(self, alpha=.1, beta=.7, coupling=.1, gamma=4.):
        super().__init__()
        self.register_buffer('lower', torch.tensor([0., .05, 0., 0.]))
        self.register_buffer('span', torch.tensor([1., 3.95, 2., 16.]))
        values = torch.tensor([alpha, beta, coupling, gamma])
        self.raw = nn.Parameter(torch.logit((values - self.lower) / self.span))

    def forward(self):
        values = self.lower + self.span * self.raw.sigmoid()
        return dict(zip(['alpha', 'beta', 'coupling', 'gamma'], values, strict=True))
