"""Fixed 32x32 RGB inputs and 128x128 binary target arrays."""
from pathlib import Path
import csv
import json
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset


def canonical_rgb(x):
    if x.ndim == 4 and x.shape[1:] == (3, 32, 32):
        x = x.transpose(0, 2, 3, 1)
    if x.ndim != 4 or x.shape[1:] != (32, 32, 3):
        raise ValueError(f'Expected RGB [N,32,32,3] or [N,3,32,32], received {x.shape}')
    return x


def load_split(root, split='test', limit=None):
    root = Path(root)
    if split == 'validation':
        split = 'val'
    x = canonical_rgb(np.load(root / f'{split}_x.npy', mmap_mode='r', allow_pickle=False))
    y = np.load(root / f'{split}_y.npy', mmap_mode='r', allow_pickle=False)
    if y.ndim == 4 and y.shape[1] == 1:
        y = y[:, 0]
    with (root / f'{split}_ids.csv').open(newline='') as handle:
        ids = list(csv.DictReader(handle))
    if y.shape != (len(x), 128, 128) or len(ids) != len(x):
        raise ValueError('Image, target and manifest dimensions do not agree')
    if len({row['crop_id'] for row in ids}) != len(ids):
        raise ValueError('Duplicate crop identifiers')
    for start in range(0, len(x), 1024):
        a, b = x[start:start+1024], y[start:start+1024]
        if a.dtype != np.float32 or not np.isfinite(a).all() or a.min() < 0 or a.max() > 1:
            raise ValueError('RGB must be finite float32 in [0,1]')
        if not np.isin(b, [0, 1]).all():
            raise ValueError('Masks must contain only 0 and 1')
    if limit is not None:
        x, y, ids = x[:limit], y[:limit], ids[:limit]
    return x, y, ids


def input_batch(x, y, device):
    rgb = torch.from_numpy(np.array(x, copy=True, order='C')).permute(0, 3, 1, 2).float().to(device)
    target = torch.from_numpy(np.array(y, copy=True, order='C')).float().to(device)
    counts = F.avg_pool2d(target[:, None], 4, 4).mul(16).round().long()
    return rgb, counts, target


class CropDataset(Dataset):
    def __init__(self, x, y, task, seed=0, epoch=0):
        self.x, self.y, self.task, self.seed, self.epoch = x, y, task, seed, epoch

    def __len__(self):
        return len(self.x)

    def __getitem__(self, index):
        x = np.array(self.x[index], copy=True).transpose(2, 0, 1)
        y = np.array(self.y[index], copy=True)
        # Preserve the independently defined building and road augmentation streams.
        if self.epoch:
            entropy = [self.seed, self.epoch, index]
            if self.task in ('building','agriculture'):
                entropy.append(731)
            rng = np.random.default_rng(np.random.SeedSequence(entropy))
            turns = int(rng.integers(4))
            x, y = np.rot90(x, turns, (1, 2)), np.rot90(y, turns)
            if rng.random() < .5:
                x, y = np.flip(x, 2), np.flip(y, 1)
        x = torch.from_numpy(np.ascontiguousarray(x)).float()
        y = torch.from_numpy(np.ascontiguousarray(y)).float()
        fraction = F.avg_pool2d(y[None, None], 4, 4)[0]
        return torch.cat([x, fraction]), y
