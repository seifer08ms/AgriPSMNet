"""Frozen AgriPSMNet inference from coarse RGB and agricultural fractions."""
from pathlib import Path
import argparse
import sys
import json
import hashlib
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
from agripsmnet.professional_spm import make_model
from agripsmnet.flair_moe import ContextMoE,FixedCount
from agripsmnet.cross_cell import target_blocks,unfold
from agripsmnet.iou_refinement import dihedral,undo_dihedral

class AgriPSMNet:
    def __init__(self,domain='ai4',seed=42,device='cuda:0'):
        if domain not in ['dynamic','ai4'] or seed not in [17,42,73]:
            raise ValueError('Expected domain dynamic/ai4 and seed 17/42/73')
        self.device=torch.device(device)
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
        date='20261106' if domain=='ai4' else '20261105'
        paths=[ROOT/f'runs/{domain}_training_{date}/professional/jia_mfunet/seed_{seed}/best.pt',ROOT/f'runs/{domain}_context_moe_{date}/seed_{seed}/without_meso/best.pt']
        protocol=json.loads((ROOT/'audit/reviewer_experiments_20261128/protocol.json').read_text())
        self.spatial=make_model('jia_mfunet').to(self.device).eval().requires_grad_(False)
        self.context=ContextMoE('without_meso').to(self.device).eval().requires_grad_(False)
        for model,path in zip([self.spatial,self.context],paths):
            assert hashlib.sha256(path.read_bytes()).hexdigest()==protocol['checkpoints'][str(path.relative_to(ROOT))]
            model.load_state_dict(torch.load(path,map_location=self.device,weights_only=True)['model'])
        self.exact=FixedCount(self.device)

    @torch.no_grad()
    def predict(self,rgb,fraction,outer_views=8):
        rgb=torch.as_tensor(rgb,device=self.device,dtype=torch.float32)
        f=torch.as_tensor(fraction,device=self.device,dtype=torch.float32)
        if rgb.ndim!=4 or rgb.shape[1:]!=(3,32,32) or f.shape!=(len(rgb),1,32,32):
            raise ValueError('Expected RGB [N,3,32,32] and fraction [N,1,32,32]')
        if not torch.isfinite(rgb).all() or not torch.isfinite(f).all() or (rgb<0).any() or (rgb>1).any() or (f<0).any() or (f>1).any():
            raise ValueError('Inputs must be finite and normalized to [0,1]')
        if outer_views not in [1,8]:raise ValueError('outer_views must be 1 or 8')
        n=(16*f+.5).floor().long()
        orientations=[(t,h) for h in [False,True] for t in range(4)]
        native=self.spatial(f)[:,0]
        symmetric=torch.zeros_like(native,dtype=torch.float64)
        for t,h in orientations:
            symmetric+=undo_dihedral(self.spatial(dihedral(f,t,h))[:,0],t,h).double()/8
        symmetric=symmetric.float()
        mu=torch.zeros_like(native,dtype=torch.float64)
        for t,h in orientations[:outer_views]:
            rr,nn,ff,aa,bb=[dihedral(v,t,h) for v in [rgb,n,f,native,symmetric]]
            p=self.context(rr,ff*16,aa,bb)
            pred=self.exact.predict(p,target_blocks(aa),target_blocks(bb),nn.flatten(),None)
            mu+=undo_dihedral(unfold(pred['mu']),t,h)/outer_views
        scores=target_blocks(mu)
        order=scores.argsort(dim=1,descending=True,stable=True)
        binary=torch.zeros_like(scores,dtype=torch.bool).scatter(1,order,torch.arange(16,device=self.device)[None]<n.flatten()[:,None])
        assert torch.equal(binary.sum(1),n.flatten())
        return dict(binary=unfold(binary).cpu().numpy(),marginals=mu.cpu().numpy(),counts=n[:,0].cpu().numpy())

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,required=True,help='NPZ containing rgb and fraction arrays')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--domain',choices=['dynamic','ai4'],default='ai4')
    p.add_argument('--seed',type=int,choices=[17,42,73],default=42)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--outer-views',type=int,choices=[1,8],default=8)
    a=p.parse_args();data=np.load(a.input)
    result=AgriPSMNet(a.domain,a.seed,a.device).predict(data['rgb'],data['fraction'],a.outer_views)
    a.output.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(a.output,**result)
