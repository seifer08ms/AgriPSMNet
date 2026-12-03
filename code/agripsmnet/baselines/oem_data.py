"""Frozen crop loading. Supports train_x.npy/train_y.npy plus crop identity CSVs.

X: [N,32,32,3] or [N,128,128,3], uint8 or float in [0,1];
   channels-first layouts also accepted.
Y: [N,128,128] binary mask {0,1} (optionally {0,255}, use --positive-value 255).
Crop IDs CSV: crop_id,scene_id,region. The original full crop data is user-supplied.
"""
from __future__ import annotations
import csv, hashlib, json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

SPLIT_SIZES={'train':2367,'val':349,'test':352}

def load_ids(root:Path,split:str,n:int,require:bool):
    p=root/f'{split}_ids.csv'
    if not p.exists():
        if require: raise FileNotFoundError(f'{p}: crop_id,scene_id,region required')
        return [{'crop_id':f'{split}_{i:05d}','scene_id':f'{split}_{i:05d}','region':f'{split}_unknown'} for i in range(n)]
    with p.open(encoding='utf-8-sig',newline='') as f:
        rd=csv.DictReader(f)
        if not {'crop_id','scene_id','region'}.issubset(rd.fieldnames or []):
            raise ValueError(f'{p} missing crop_id/scene_id/region columns')
        ids=list(rd)
    if len(ids)!=n: raise ValueError(f'{p}: {len(ids)} rows, expected {n}')
    if len({r['crop_id'] for r in ids})!=n: raise ValueError(f'{p}: duplicate crop_id')
    if any(not all(r[k].strip() for k in ['crop_id','scene_id','region']) for r in ids):
        raise ValueError(f'{p}: empty identity fields')
    return ids

class OEMCrops(Dataset):
    def __init__(self,root,split,positive_value=1,require_ids=True,indices=None,augment=False):
        self.root=Path(root).expanduser().resolve()
        self.split=split
        x=self.root/f'{split}_x.npy'; y=self.root/f'{split}_y.npy'
        if not x.exists() or not y.exists():
            raise FileNotFoundError(f'Expected {x} and {y}; see README')
        self.x=np.load(x,mmap_mode='r',allow_pickle=False)
        self.y=np.load(y,mmap_mode='r',allow_pickle=False)
        if self.x.ndim!=4 or self.y.ndim not in (3,4): raise ValueError('Invalid array rank')
        if len(self.x)!=len(self.y): raise ValueError('X Y lengths differ')
        if self.y.ndim==4 and self.y.shape[1]!=1 and self.y.shape[-1]!=1:
            raise ValueError('Masks must have a singleton channel or no channel')
        self.ids=load_ids(self.root,split,len(self.x),require_ids)
        self.positive_value=positive_value
        self.augment=augment
        self.augment_seed=0
        self.epoch=0
        self.indices=np.arange(len(self.x)) if indices is None else np.asarray(indices,dtype='int64')
        if self.indices.ndim!=1 or len(self.indices)==0: raise ValueError('empty indices')
        if self.indices.min()<0 or self.indices.max()>=len(self.x): raise ValueError('bad index')
        # Do not guess label coding; inspect entire label values for a finite sample only.
        for i in self.indices[:min(len(self.indices),40)]:
            vals=np.unique(self.y[int(i)])
            if not np.isin(vals,[0,positive_value]).all():
                raise ValueError(f'{split} label values {vals[:20]} differ from 0/{positive_value}')

    def __len__(self): return len(self.indices)
    def __getitem__(self,k):
        i=int(self.indices[k]); xr=np.asarray(self.x[i]); yr=np.asarray(self.y[i])
        if yr.ndim==3: yr=yr.squeeze()
        if yr.shape != (128,128): raise ValueError(f'{self.split} target must be 128x128, got {yr.shape}')
        y=torch.as_tensor((yr==self.positive_value).copy(),dtype=torch.float32)[None]
        x=torch.from_numpy(np.ascontiguousarray(xr.copy()))
        if x.ndim!=3: raise ValueError('X image must be HWC/CHW')
        if x.shape[-1]==3: x=x.permute(2,0,1)
        elif x.shape[0]!=3: raise ValueError(f'expected RGB, got {x.shape}')
        x=x.float()
        if xr.dtype==np.uint8: x=x/255.
        elif x.min()<0 or x.max()>1.0001: raise ValueError('Float RGB expected in [0,1]')
        if x.shape[-2:] == (128,128):
            x=F.interpolate(x[None],size=(32,32),mode='area').squeeze(0)
        if x.shape[-2:] != (32,32): raise ValueError('X must be 32x32 or 128x128')
        if self.augment:
            # Independent of dataloader worker order and checkpoint resume.
            key=f'{self.augment_seed}:{self.epoch}:{i}'.encode('utf8')
            h=int.from_bytes(hashlib.sha256(key).digest()[:8],'big')
            if h&1: x=x.flip(-1);y=y.flip(-1)
            if h&2: x=x.flip(-2);y=y.flip(-2)
            t=(h>>2)&3
            if t:x=x.rot90(t,(-2,-1));y=y.rot90(t,(-2,-1))
        # Counts must be generated from labels AFTER geometry transformation.
        counts=F.avg_pool2d(y[None],kernel_size=4,stride=4).squeeze(0)
        # Data has only RGB and binary mask; no test evaluation before early stopping.
        return x,y,counts,i


def check_splits(root,positive_value=1,require_ids=True,expected=True):
    root=Path(root); reports={}; ids={}
    meta=json.loads((root/'dataset_meta.json').read_text())
    if meta.get('target')!='agriculture' or meta.get('scale')!=4:
        raise ValueError('An audited agricultural dataset is required')
    sizes={s:int(meta['splits'][s]['crops']) for s in ['train','val','test']}
    if 'cal' in meta['splits']:sizes['cal']=int(meta['splits']['cal']['crops'])
    for split in sizes:
        ds=OEMCrops(root,split,positive_value,require_ids)
        if expected and len(ds)!=sizes[split]:
            raise ValueError(f'{split}: {len(ds)} crops; audited protocol expects {sizes[split]}')
        ids[split]=ds.ids
        reports[split]={'crops':len(ds),'regions':len(set(z['region'] for z in ds.ids)),
                        'scenes':len(set(z['scene_id'] for z in ds.ids))}
    import itertools
    for a,b in itertools.combinations(sizes,2):
        for field in ('crop_id','scene_id','region'):
            s=set(x[field] for x in ids[a])&set(x[field] for x in ids[b])
            if s: raise ValueError(f'LEAKAGE: {a}/{b} overlap {field} {list(s)[:4]}')
    return reports


def fingerprint_data(root,split):
    from pathlib import Path
    root=Path(root)
    return {name:hashlib.sha256((root/f'{split}_{name}.npy').read_bytes()).hexdigest() for name in ('x','y')}
