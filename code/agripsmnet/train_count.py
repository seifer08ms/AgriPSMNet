"""Fit a categorical count model and validation-only temperature scaling."""
import argparse
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from scipy.optimize import minimize_scalar
from .count_model import CountNet
from .data import load_split
from .paths import assert_agriculture_data, assert_training_data, assert_output
from .utils import configure, seed_all, sha256, write_json, save_checkpoint


class ImageCountDataset(Dataset):
    def __init__(self, x, y, seed, epoch=0):
        self.x, self.y, self.seed, self.epoch = x, y, seed, epoch

    def __len__(self):
        return len(self.x)

    def __getitem__(self, index):
        rgb = np.array(self.x[index], copy=True).transpose(2, 0, 1)
        mask = np.array(self.y[index], copy=True)
        if self.epoch:
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, index, 731]))
            turns = int(rng.integers(4))
            rgb, mask = np.rot90(rgb, turns, (1, 2)), np.rot90(mask, turns)
            if rng.random() < .5:
                rgb, mask = np.flip(rgb, 2), np.flip(mask, 1)
        counts = mask.reshape(32, 4, 32, 4).sum((1, 3)).astype('int64')
        return torch.from_numpy(np.ascontiguousarray(rgb)).float(), torch.from_numpy(counts)


def train(data, output, seed=17, device='cuda:0', epochs=50, min_epochs=12,
          patience=10, batch_size=32, lr=.001, weight_decay=.0001):
    meta = assert_training_data(data)
    data, output = Path(data), assert_output(output)
    output.mkdir(parents=True, exist_ok=True)
    device = configure(device)
    seed_all(seed + 81013)
    settings = dict(seed=seed, epochs=epochs, min_epochs=min_epochs, patience=patience,
                    batch_size=batch_size, lr=lr, weight_decay=weight_decay)
    identity = dict(settings=settings, data={f'{s}_{k}': sha256(data/f'{s}_{k}')
                    for s in ['train', 'val'] for k in ['x.npy', 'y.npy', 'ids.csv']},
                    sources={p.name: sha256(p) for p in [Path(__file__), Path(__file__).with_name('count_model.py'),
                    Path(__file__).parent/'core/models4x.py']}, purpose=meta.get('purpose'))
    identity_file = output / 'identity.json'
    if identity_file.exists() and json.loads(identity_file.read_text()) != identity:
        raise ValueError('Count training identity changed; choose a new output')
    write_json(identity_file, identity)
    write_json(output/'model_protocol.json', dict(task='agriculture', input='rgb_only',
               distribution='categorical_0_to_16', scale=4))
    if (output/'done.json').exists():
        done = json.loads((output/'done.json').read_text())
        if sha256(output/'count.pt') != done['checkpoint_sha256'] or sha256(output/'temperature.json') != done['temperature_sha256']:
            raise ValueError('Completed count-model files changed')
        print('REUSE_COUNT', output, flush=True)
        return
    splits = {s: load_split(data, s)[:2] for s in ['train', 'val']}

    def loader(split, epoch=0):
        return DataLoader(ImageCountDataset(*splits[split], seed, epoch), batch_size=batch_size,
                          shuffle=bool(epoch), num_workers=0,
                          generator=torch.Generator().manual_seed(seed+epoch*1901+37))

    model = CountNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    @torch.no_grad()
    def score(collect=False):
        model.eval()
        total = cells = 0
        outputs, targets = [], []
        for rgb, n in loader('val'):
            logits = model(rgb.to(device))
            loss = F.cross_entropy(logits, n.to(device), reduction='sum')
            total += float(loss.double()); cells += n.numel()
            if collect:
                outputs.append(logits.permute(0, 2, 3, 1).reshape(-1, 17).cpu())
                targets.append(n.reshape(-1))
        if collect:
            return total/cells, torch.cat(outputs).double(), torch.cat(targets)
        return total/cells

    best = output/'count.pt'
    last = output/'last.pt'
    history, start, stale, best_epoch = [], 1, 0, 0
    if last.exists():
        ck = torch.load(last, map_location='cpu', weights_only=True)
        model.load_state_dict(ck['model']); opt.load_state_dict(ck['optimizer'])
        history, start, stale = ck['history'], ck['epoch']+1, ck['stale']
        best_value, best_epoch = ck['best'], ck['best_epoch']
    else:
        best_value = score()
        save_checkpoint(best, dict(model=model.state_dict(), epoch=0))
    for epoch in range(start, epochs+1):
        if epoch > min_epochs and stale >= patience:
            break
        seed_all(seed+epoch*1901+81013)
        model.train(); total = cells = 0; started = time.monotonic()
        for rgb, n in loader('train', epoch):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(rgb.to(device)), n.to(device))
            if not torch.isfinite(loss):
                raise FloatingPointError('Count loss is nonfinite')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            opt.step(); total += float(loss.detach())*n.numel(); cells += n.numel()
        value = score()
        if value < best_value-.0001:
            best_value, best_epoch, stale = value, epoch, 0
            save_checkpoint(best, dict(model=model.state_dict(), epoch=epoch))
        else:
            stale += 1
        history.append(dict(epoch=epoch, train_NLL=total/cells, validation_NLL=value,
                            best_epoch=best_epoch, seconds=time.monotonic()-started))
        write_json(output/'history.json', history)
        print('COUNT', json.dumps(history[-1]), flush=True)
        save_checkpoint(last, dict(model=model.state_dict(), optimizer=opt.state_dict(), epoch=epoch,
                                   history=history, stale=stale, best=best_value, best_epoch=best_epoch))
    model.load_state_dict(torch.load(best, map_location=device, weights_only=True)['model'])
    replay, logits, targets = score(collect=True)
    if abs(replay-best_value) > 1e-6:
        raise RuntimeError('Count checkpoint validation replay failed')

    def objective(log_temperature):
        return float(F.cross_entropy(logits/math.exp(float(log_temperature)), targets))

    fit = minimize_scalar(objective, bounds=(math.log(.05), math.log(20.)), method='bounded',
                          options={'xatol': 1e-7})
    if not fit.success:
        raise RuntimeError('Temperature optimization failed')
    candidates = [(objective(0), 1.), (float(fit.fun), math.exp(float(fit.x)))]
    calibrated_value, temperature = min(candidates)
    write_json(output/'temperature.json', dict(temperature=temperature, uncalibrated_NLL=objective(0),
               calibrated_NLL=calibrated_value, split='val', regions=meta.get('geography', {}).get('val'),
               selection='scalar NLL minimization on model-selection geography', cells=len(targets)))
    write_json(output/'done.json', dict(complete=True, epochs_run=len(history), best_epoch=best_epoch,
               best_validation_NLL=best_value, checkpoint_sha256=sha256(best),
               temperature_sha256=sha256(output/'temperature.json')))
    print('COUNT_COMPLETE', output, 'temperature', temperature, flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seed', type=int, default=17); p.add_argument('--device', default='cuda:0')
    p.add_argument('--epochs', type=int, default=50); p.add_argument('--min-epochs', type=int, default=12)
    p.add_argument('--patience', type=int, default=10); p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--lr', type=float, default=.001); p.add_argument('--weight-decay', type=float, default=.0001)
    train(**vars(p.parse_args()))


if __name__ == '__main__':
    main()
