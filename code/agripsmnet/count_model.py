"""Image-only categorical prediction of agricultural counts in 4x4 cells."""
from pathlib import Path
import json
import torch
from torch import nn
from .core.models4x import Backbone
from .paths import assert_output


class CountNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = Backbone(base=16, feat=32)
        self.classifier = nn.Linear(32, 17)

    def forward(self, rgb):
        if rgb.ndim != 4 or rgb.shape[1] != 3:
            raise ValueError('CountNet accepts image channels only')
        features = self.backbone(torch.cat([rgb, torch.zeros_like(rgb[:, :1])], 1))
        return self.classifier(features).permute(0, 3, 1, 2)

    @classmethod
    def from_directory(cls, folder, device='cpu', calibrated=True):
        folder = assert_output(folder)
        protocol = json.loads((folder / 'model_protocol.json').read_text())
        if protocol != {'task': 'agriculture', 'input': 'rgb_only', 'distribution': 'categorical_0_to_16', 'scale': 4}:
            raise ValueError('Unexpected count model protocol')
        model = cls().to(device)
        model.load_state_dict(torch.load(folder / 'count.pt', map_location=device, weights_only=True)['model'])
        temperature = json.loads((folder / 'temperature.json').read_text())['temperature'] if calibrated else 1.
        return model.eval().requires_grad_(False), float(temperature)


@torch.no_grad()
def predict_count(model, rgb, temperature=1.):
    if not 0 < temperature < float('inf'):
        raise ValueError('Temperature must be finite and positive')
    return (model(rgb).double() / temperature).softmax(1)
