"""Reconstruct maps from coarse RGB and integer target-class counts."""
import argparse
from pathlib import Path
import numpy as np
import torch
from .data import canonical_rgb
from .model import AgriPSMNet
from .utils import configure


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True,help='NPZ containing rgb and counts; ground-truth masks are not required')
    parser.add_argument('--checkpoints',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--batch-size',type=int,default=8)
    args=parser.parse_args()
    if args.batch_size<1:parser.error('--batch-size must be positive')
    device=configure(args.device)
    with np.load(args.input,allow_pickle=False) as content:
        rgb=canonical_rgb(content['rgb']);counts=content['counts']
    if counts.shape==(len(rgb),32,32):counts=counts[:,None]
    if counts.shape!=(len(rgb),1,32,32):raise ValueError('Expected counts [N,32,32] or [N,1,32,32]')
    model=AgriPSMNet.from_directory(args.checkpoints,device)
    maps,probabilities=[],[]
    for start in range(0,len(rgb),args.batch_size):
        x=torch.from_numpy(np.array(rgb[start:start+args.batch_size],copy=True)).permute(0,3,1,2).float().to(device)
        n=torch.from_numpy(np.array(counts[start:start+args.batch_size],copy=True)).to(device)
        result=model.predict(x,n)
        maps.append(result['map'].cpu().numpy().astype('uint8'));probabilities.append(result['probability'].cpu().numpy())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('wb') as handle:
        np.savez_compressed(handle,map=np.concatenate(maps),probability=np.concatenate(probabilities),counts=counts)
    print(args.output)

if __name__=='__main__':main()
