"""Count-constrained decisions and learned unary refinement of frozen Gibbs fields."""
import torch
from torch import nn
from torch.nn import functional as F
from .cross_cell import unfold, target_blocks, external_field


def marginal_decode(mu, counts):
    """Minimum expected Hamming decision among masks with exactly `counts` ones."""
    if mu.shape != (len(counts), 16):
        raise ValueError('Expected sixteen site marginals per coarse cell')
    if not torch.equal(counts, counts.round()) or (counts < 0).any() or (counts > 16).any():
        raise ValueError('Invalid integer count')
    order = torch.argsort(mu, dim=1, descending=True, stable=True)
    ranks = torch.empty_like(order)
    ranks.scatter_(1, order, torch.arange(16, device=mu.device)[None].expand_as(order))
    return ranks < counts[:, None]


class ConvBlock(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(4, cout), nn.SiLU(),
                                 nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(4, cout), nn.SiLU())
    def forward(self, x):
        return self.net(x)


class UnaryRefiner(nn.Module):
    """Coarse context and fine marginal geometry produce bounded unary potentials."""
    def __init__(self):
        super().__init__()
        self.enc1 = ConvBlock(4, 24)
        self.enc2 = ConvBlock(24, 48)
        self.enc3 = ConvBlock(48, 72)
        self.enc4 = ConvBlock(72, 96)
        self.dec3 = ConvBlock(96 + 72, 72)
        self.dec2 = ConvBlock(72 + 48, 48)
        self.dec1 = ConvBlock(48 + 24, 24)
        self.fine2 = ConvBlock(24 + 1, 16)
        self.fine4 = ConvBlock(16 + 1, 16)
        self.output = nn.Conv2d(16, 1, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    @staticmethod
    def up(x, size):
        return F.interpolate(x, size=size, mode='bilinear', align_corners=False)

    def forward(self, rgb, fraction, fine_marginal):
        x = torch.cat([rgb, fraction], 1)
        e1 = self.enc1(x)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        e3 = self.enc3(F.avg_pool2d(e2, 2))
        e4 = self.enc4(F.avg_pool2d(e3, 2))
        d3 = self.dec3(torch.cat([self.up(e4, e3.shape[-2:]), e3], 1))
        d2 = self.dec2(torch.cat([self.up(d3, e2.shape[-2:]), e2], 1))
        d1 = self.dec1(torch.cat([self.up(d2, e1.shape[-2:]), e1], 1))
        f2 = self.fine2(torch.cat([self.up(d1, (64, 64)), F.avg_pool2d(fine_marginal, 2)], 1))
        f4 = self.fine4(torch.cat([self.up(f2, (128, 128)), fine_marginal], 1))
        return 8.0 * torch.tanh(self.output(f4))


def dihedral(x, rotation, flip):
    x = torch.rot90(x, rotation, (-2, -1))
    return x.flip(-1) if flip else x


def undo_dihedral(x, rotation, flip):
    if flip:
        x = x.flip(-1)
    return torch.rot90(x, -rotation, (-2, -1))


def unary_for_record(net, record, augment=None):
    field = record['field']
    batch = field['shape'][0]
    rgb = record['rgb']
    fraction = field['n'].reshape(batch, 1, 32, 32).to(rgb.dtype) / 16
    marginal = unfold(field['base_mu']).float()[:, None]
    if augment is not None:
        rgb, fraction, marginal = [dihedral(t, *augment) for t in (rgb, fraction, marginal)]
    unary = net(rgb, fraction, marginal)[:, 0]
    if augment is not None:
        unary = undo_dihedral(unary, *augment)
    sites = target_blocks(unary)
    # A cell-wise constant contributes n times that constant and cancels exactly.
    return sites - sites.mean(1, keepdim=True)


def refine_field(field, unary):
    groups = []
    mu = (field['n'] == 16).double()[:, None].expand(-1, 16).clone()
    for g in field['groups']:
        logits = g['lp0'] + unary[g['nodes']].double() @ g['states'].T
        lp = torch.log_softmax(logits, 1)
        groups.append(dict(g, lp0=lp))
        mu = mu.index_copy(0, g['nodes'], lp.exp() @ g['states'])
    return dict(field, groups=groups, base_mu=mu)


def differentiable_infer(field, weight=.25, sweeps=1):
    """Differentiable checkerboard updates, with no fine labels in the interface."""
    mu = field['base_mu']
    lps = [g['lp0'] for g in field['groups']]
    weights = torch.full((len(field['a']),), weight, device=mu.device, dtype=mu.dtype)
    for _ in range(sweeps):
        for color in [0, 1]:
            h = external_field(mu, field['a'], field['b'], weights)
            for j, g in enumerate(field['groups']):
                ids = (field['color'][g['nodes']] == color).nonzero().flatten()
                if len(ids):
                    lp = torch.log_softmax(g['lp0'][ids] - h[g['nodes'][ids]] @ g['states'].T, 1)
                    lps[j] = lps[j].index_copy(0, ids, lp)
                    mu = mu.index_copy(0, g['nodes'][ids], lp.exp() @ g['states'])
    maps = (field['n'] == 16)[:, None].expand(-1, 16).clone()
    for g, lp in zip(field['groups'], lps):
        maps[g['nodes']] = g['states'][lp.argmax(1)].bool()
    return dict(mu=mu, lps=lps, map_blocks=maps)
