"""AgriPSMNet model with exact fixed-count likelihoods and MAP reconstruction."""
from pathlib import Path
import copy
import torch
from torch import nn
from .core import models4x, rg_core, fine_core, nsf_core
from .core.higher_order_core import EnergyCorrection, FixedSupportTables
from .utils import seed_all
from .spatial import make_spatial_model,FEATURE_PROTOCOLS
from .paths import assert_output
import json

VARIANTS = ('FineDual', 'FrozenPrior', 'MesoOnly', 'FineOnly', 'JointNSF', 'DirectMesoFine', 'MesoWide', 'FineWide')


class ZeroHead(nn.Module):
    def forward(self, h, o, n):
        return h.new_zeros((len(h), 31))


def make_kernel(chunk=8):
    return nsf_core.ExactScaleKernel(
        rg_core.ExactRG(FixedSupportTables(), chunk=chunk), fine_core.monomials, chunk=chunk)


def mode(variant):
    return variant if variant in ('JointNSF', 'DirectMesoFine') else 'FrozenExtraPair' if variant == 'FrozenPrior' else 'FineDual'


def initialize_heads(seed, data, variant='FineDual', device='cpu'):
    seed_all(seed + 2098)
    first = rg_core.MesoEnergyHead(104 if variant == 'MesoWide' else 64).to(device)
    second = rg_core.MesoEnergyHead(104).to(device) if variant == 'FineWide' else copy.deepcopy(first)
    values = torch.cat([data['h'].float(), data['o'].float(), data['n'].float()[:, None] / 16], 1)
    for head in (first, second):
        head.mean.copy_(values.mean(0).to(device))
        head.std.copy_(values.std(0, unbiased=False).clamp_min(1e-4).to(device))
    if variant in ('FineOnly', 'FineWide', 'FrozenPrior'):
        first = ZeroHead().to(device)
    if variant in ('MesoOnly', 'MesoWide', 'FrozenPrior'):
        second = ZeroHead().to(device)
    return nn.ModuleList([first, second])


def meso_targets(kernel, n, z):
    target = torch.empty(len(n), device=n.device, dtype=torch.long)
    codes = rg_core.meso_code(rg_core.micro_to_meso(z))
    for count in range(1, 16):
        idx = torch.nonzero(n == count).flatten()
        if len(idx):
            table = kernel.rg.meso.get(count, n.device)
            pos = torch.searchsorted(table['codes'], codes[idx])
            if not torch.equal(table['codes'][pos], codes[idx]):
                raise ValueError('Target does not belong to its fixed-count support')
            target[idx] = pos
    return target


class AgriPSMNet(nn.Module):
    def __init__(self, variant='FineDual', chunk=8, feature_protocol='image_only_v1'):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant = variant
        self.feature_protocol=feature_protocol
        self.base = make_spatial_model(feature_protocol,chunk=16)
        self.extra = EnergyCorrection(64, 2.)
        dummy = dict(h=torch.zeros(2, 32), o=torch.zeros(2, 40), n=torch.ones(2, dtype=torch.long))
        self.heads = initialize_heads(17, dummy, variant)
        self.kernel = make_kernel(chunk)

    @classmethod
    def from_directory(cls, folder, device='cpu', variant='FineDual', chunk=8):
        folder = Path(folder)
        assert_output(folder)
        protocol=json.loads((folder/'model_protocol.json').read_text())
        if protocol.get('task')!='agriculture' or protocol.get('feature_protocol') not in FEATURE_PROTOCOLS:raise ValueError('Agricultural model feature protocol required')
        model = cls(variant, chunk,feature_protocol=protocol['feature_protocol'])
        for name, module in [('FrozenIsing', model.base), ('ExtraPair45', model.extra)]:
            weights = torch.load(folder / f'{name}.pt', map_location='cpu', weights_only=True)
            module.load_state_dict(weights['model'], strict=True)
        if variant != 'FrozenPrior':
            path = folder / ('heads.pt' if variant == 'FineDual' else f'{variant}.pt')
            weights = torch.load(path, map_location='cpu', weights_only=True)
            for head, state in zip(model.heads, weights['heads'], strict=True):
                head.load_state_dict(state, strict=True)
        return model.to(device).eval().requires_grad_(False)

    @torch.no_grad()
    def predict(self, rgb, counts, target=None, fraction_context=None):
        """Inputs: float RGB [B,3,32,32] and integer counts [B,1,32,32]."""
        if rgb.ndim != 4 or rgb.shape[1:] != (3, 32, 32):
            raise ValueError('Expected RGB [B,3,32,32]')
        if counts.shape != (len(rgb), 1, 32, 32):
            raise ValueError('Expected counts [B,1,32,32]')
        if not torch.isfinite(rgb).all() or bool((rgb < 0).any()) or bool((rgb > 1).any()):
            raise ValueError('RGB values must be finite and in [0,1]')
        if not torch.isfinite(counts).all() or not torch.equal(counts, counts.round()) or bool((counts < 0).any()) or bool((counts > 16).any()):
            raise ValueError('Each count must be an integer from 0 to 16')
        if fraction_context is None:fraction_context=counts.float()/16
        if fraction_context.shape!=counts.shape or not torch.isfinite(fraction_context).all() or (fraction_context<0).any() or (fraction_context>1).any():raise ValueError("Fraction context must be finite [B,1,32,32] in [0,1]")
        n = counts[:, 0].long()
        mixed = (n > 0) & (n < 16)
        maps = (n == 16).float()[..., None].expand(-1, -1, -1, 16).clone()
        probabilities = maps.clone()
        nll = torch.zeros_like(n, dtype=torch.float64)
        meso_nll = torch.zeros_like(nll)
        truth = None
        if target is not None:
            if target.shape != (len(rgb), 128, 128) or not bool(((target == 0) | (target == 1)).all()):
                raise ValueError('Expected binary target [B,128,128]')
            truth = models4x.tblocks(target)
            if not torch.equal(truth.sum(-1).long(), n):
                raise ValueError('Target counts differ from input counts')
        if mixed.any():
            h = self.base.backbone(torch.cat([rgb, fraction_context.to(rgb.dtype)], 1))[mixed]
            o, nc = self.base.head(h), n[mixed]
            c = self.extra(h, o, nc)
            map_mixed = maps[mixed].clone()
            prob_mixed = probabilities[mixed].clone()
            losses = torch.empty(len(nc), device=rgb.device, dtype=torch.float64)
            coarse_losses = torch.empty_like(losses)
            z = truth[mixed] if truth is not None else None
            targets = meso_targets(self.kernel, nc, z) if z is not None else None
            for idx, states, tab, lp in self.kernel.logprobs(mode(self.variant), h, o, c, nc, *self.heads):
                p = lp.exp()
                map_mixed[idx] = states[lp.argmax(1)]
                prob_mixed[idx] = (p @ states.double()).float()
                if z is not None:
                    state_idx = self.kernel._truth_state_idx(z[idx], tab)
                    losses[idx] = -lp.gather(1, state_idx[:, None])[:, 0]
                    mass = lp.new_zeros((len(lp), len(tab['m'])))
                    mass.scatter_add_(1, tab['group'][None].expand(len(lp), -1), p)
                    coarse_losses[idx] = -mass.gather(1, targets[idx, None])[:, 0].log()
            maps[mixed], probabilities[mixed] = map_mixed, prob_mixed
            if truth is not None:
                nll[mixed], meso_nll[mixed] = losses, coarse_losses
        if not torch.equal(maps.sum(-1).long(), n):
            raise AssertionError('MAP reconstruction violated the supplied counts')
        unfold = lambda x: x.reshape(-1, 32, 32, 4, 4).permute(0, 1, 3, 2, 4).reshape(-1, 128, 128)
        result = dict(map=unfold(maps).bool(), probability=unfold(probabilities), mixed=mixed)
        if target is not None:
            result.update(nll=nll, meso_nll=meso_nll)
        return result

    @torch.no_grad()
    def predict_distribution(self,rgb,q):
        """Marginalize all 17 counts without receiving reference masks or counts.

        Returns the marginal occupancy probabilities, the conditional MAP at
        the modal count, and the global MAP under the count/configuration joint.
        """
        if rgb.ndim!=4 or rgb.shape[1:]!=(3,32,32):raise ValueError('Expected RGB [B,3,32,32]')
        if q.shape!=(len(rgb),17,32,32):raise ValueError('Expected q [B,17,32,32]')
        if not torch.isfinite(rgb).all() or (rgb<0).any() or (rgb>1).any():raise ValueError('Invalid RGB')
        if not torch.isfinite(q).all() or (q<0).any() or (q.sum(1)<=0).any():raise ValueError('Invalid count probabilities')
        q=q.double()/q.double().sum(1,keepdim=True)
        shape=(len(rgb),32,32);weights=q.permute(0,2,3,1).reshape(-1,17)
        fraction_context=(q*torch.arange(17,device=rgb.device,dtype=torch.float64)[None,:,None,None]).sum(1,keepdim=True).div(16).to(rgb.dtype)
        h=self.base.backbone(torch.cat((rgb,fraction_context),1)).reshape(-1,32)
        o=self.base.head(h);size=len(h)
        probability=weights[:,16,None].expand(-1,16).clone()
        modal=weights.argmax(1);maps=(modal==16).double()[:,None].expand(-1,16).clone()
        best_score,best_counts=weights[:,[0,16]].clamp_min(1e-300).log().max(1);best_counts=best_counts*16
        joint=(best_counts==16).double()[:,None].expand(-1,16).clone()
        for count in range(1,16):
            active=torch.nonzero(weights[:,count]>0).flatten()
            if not len(active):continue
            hh,oo=h[active],o[active]
            nc=torch.full((len(active),),count,device=rgb.device,dtype=torch.long);c=self.extra(hh,oo,nc)
            for local_idx,states,tab,lp in self.kernel.logprobs(mode(self.variant),hh,oo,c,nc,*self.heads):
                idx=active[local_idx]
                p=lp.exp();probability[idx]+=weights[idx,count,None]*(p@states.double())
                maximum,index=lp.max(1);best=states[index].double();selected=modal[idx]==count
                maps[idx[selected]]=best[selected]
                score=weights[idx,count].clamp_min(1e-300).log()+maximum;improved=score>best_score[idx]
                joint[idx[improved]]=best[improved];best_counts[idx[improved]]=count;best_score[idx[improved]]=score[improved]
        expectation=(weights*torch.arange(17,device=rgb.device,dtype=torch.float64)).sum(1)
        if (probability.sum(1)-expectation).abs().max()>1e-6:raise AssertionError('Marginal expected-count conservation failed')
        if not torch.equal(maps.sum(1).long(),modal):raise AssertionError('Conditional MAP count mismatch')
        unfold=lambda z:z.reshape(-1,32,32,4,4).permute(0,1,3,2,4).reshape(-1,128,128)
        return dict(probability=unfold(probability).float(),map=unfold(maps).bool(),joint_map=unfold(joint).bool(),
                    modal_count=modal.reshape(shape),joint_map_count=best_counts.reshape(shape),expected_count=expectation.reshape(shape),q=q.float(),fraction_context=fraction_context)
