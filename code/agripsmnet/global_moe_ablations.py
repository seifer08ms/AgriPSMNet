"""Single-component ablations of the globally gated contextual Gibbs mixture."""
import torch
from .flair_moe import ContextMoE

ABLATIONS = ('without_pair', 'without_meso', 'without_rgb', 'without_gibbs')


class GlobalContextMoE(ContextMoE):
    def __init__(self, ablation='full'):
        assert ablation in ('full', *ABLATIONS)
        super().__init__('global_gate')
        self.ablation = ablation

    def forward(self, rgb, counts, native, symmetric):
        if self.ablation == 'without_rgb':
            rgb = torch.zeros_like(rgb)
        params = super().forward(rgb, counts, native, symmetric)
        if self.ablation == 'without_pair':
            params['pair'] = params['pair'] * 0
        if self.ablation == 'without_meso':
            params['meso'] = params['meso'] * 0
        if self.ablation == 'without_gibbs':
            params['logw'] = params['logw'].masked_fill(
                torch.arange(3, device=rgb.device)[None] == 2, -torch.inf).log_softmax(1)
        return params
