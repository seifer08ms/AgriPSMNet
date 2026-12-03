"""Two-factor controls for the selected zero-quadrant configuration model."""
import torch
from .flair_moe import ContextMoE


class FactorialContext(ContextMoE):
    def __init__(self, variant):
        assert variant in ('A', 'AB', 'AC', 'ABC')
        super().__init__('without_meso')
        self.factorial_variant = variant

    def forward(self, rgb, counts, native, symmetric):
        p = super().forward(rgb, counts, native, symmetric)
        if 'B' not in self.factorial_variant:
            p['delta'] = p['delta'] * 0
            p['beta'] = p['beta'] * 0 + 1
            gate = torch.full_like(p['logw'], -torch.inf)
            gate[:, 2] = 0
            p['logw'] = gate
        if 'C' not in self.factorial_variant:
            p['pair'] = p['pair'] * 0
        return p
