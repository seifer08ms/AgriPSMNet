"""Train the Ising prior, pair correction and dual-scale residual heads."""
import argparse
import copy
import json
import shutil
import time
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader
from .core import models4x
from .spatial import make_spatial_model,FEATURE_PROTOCOLS
from .paths import assert_training_data, assert_output, assert_agriculture_data
from .core.higher_order_core import EnergyCorrection, CountEnergyKernel
from .data import load_split, CropDataset
from .model import make_kernel, initialize_heads, meso_targets, mode, VARIANTS
from .utils import configure, seed_all, sha256, fingerprint, write_json, save_checkpoint

PACKAGE=Path(__file__).resolve().parent.parent
KEYS=('h','o','c','n','z','target')


class Trainer:
    def __init__(self,data,output,task,seed,device,config,limit=None,feature_protocol="image_only_v1"):
        self.data,self.out=Path(data),Path(output)
        assert_output(self.out);assert_training_data(self.data)
        if self.out.resolve().is_relative_to((PACKAGE/'checkpoints').resolve()):
            raise ValueError('Choose an output directory outside the released checkpoints')
        self.out.mkdir(parents=True,exist_ok=True)
        self.feature_protocol=feature_protocol
        protocol=dict(task='agriculture',feature_protocol=feature_protocol,scale=4)
        protocol_path=self.out/'model_protocol.json'
        if protocol_path.exists() and json.loads(protocol_path.read_text())!=protocol:raise ValueError('Model protocol differs')
        write_json(protocol_path,protocol)
        self.task,self.seed,self.device,self.config=task,seed,configure(device),config
        self.train_x,self.train_y,_=load_split(data,'train',limit)
        self.val_x,self.val_y,_=load_split(data,'val',limit)
        self.data_identity={name:sha256(self.data/name) for name in [f'{s}_{k}' for s in ['train','val'] for k in ['x.npy','y.npy','ids.csv']]}
        self.source_identity={str(f.relative_to(PACKAGE)):sha256(f) for f in sorted((PACKAGE/'agripsmnet').rglob('*.py'))}
        self.limit=limit
        self.kernel=make_kernel(config['heads']['enumerate_chunk'])

    def begin(self,stage,dependencies=None):
        folder=self.out/'training'/stage;folder.mkdir(parents=True,exist_ok=True)
        ident=dict(task=self.task,seed=self.seed,stage=stage,config=self.config,data=self.data_identity,
                   sources=self.source_identity,limit_crops=self.limit,dependencies=dependencies or {})
        path=folder/'identity.json'
        if path.exists() and json.loads(path.read_text())!=ident:
            raise ValueError(f'{folder} belongs to another configuration; choose a new --output')
        write_json(path,ident)
        best=self.out/('heads.pt' if stage=='FineDual' else f'{stage}.pt')
        done=folder/'done.json'
        if done.exists():
            record=json.loads(done.read_text())
            if not best.exists() or sha256(best)!=record['best_sha256']:
                raise ValueError(f'Checkpoint hash mismatch: {best}')
            print('REUSE',stage,best,flush=True)
            return folder,best,True
        return folder,best,False

    def finish(self,folder,best,best_val,best_epoch,history):
        write_json(folder/'history.json',history)
        write_json(folder/'done.json',dict(complete=True,best_sha256=sha256(best),best_validation_NLL=best_val,
                                          best_epoch=best_epoch,epochs_run=len(history)))

    def data_loader(self,split,epoch=0):
        x,y=(self.train_x,self.train_y) if split=='train' else (self.val_x,self.val_y)
        return DataLoader(CropDataset(x,y,self.task,self.seed,epoch),batch_size=self.config['ising']['batch_size'],
                          shuffle=bool(epoch),generator=torch.Generator().manual_seed(self.seed+epoch*1901+37),num_workers=0)

    @torch.no_grad()
    def score_ising(self,model):
        model.eval();total=count=0
        for x,y in self.data_loader('val'):
            loss,n=model.loss(x.to(self.device),y.to(self.device))
            if n:total+=float(loss);count+=n
        if not count:raise ValueError('Validation data contain no mixed blocks')
        return total/count

    def train_ising(self):
        cfg=self.config['ising'];folder,best,done=self.begin('FrozenIsing')
        if done:return
        seed_all(self.seed)
        model=make_spatial_model(self.feature_protocol,chunk=16).to(self.device)
        opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
        last=folder/'last.pt';start=1;stale=0;best_epoch=0;history=[]
        if last.exists():
            ck=torch.load(last,map_location='cpu',weights_only=True);model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer'])
            start=ck['epoch']+1;stale=ck['stale'];best_epoch=ck['best_epoch'];best_val=ck['best'];history=ck['history']
        else:
            best_val=self.score_ising(model);save_checkpoint(best,dict(model=model.state_dict(),epoch=0))
        for epoch in range(start,cfg['epochs']+1):
            if epoch>cfg['min_epochs'] and stale>=cfg['patience']:break
            seed_all(self.seed+epoch*1901);model.train();total=count=0;started=time.monotonic()
            for x,y in self.data_loader('train',epoch):
                opt.zero_grad(set_to_none=True);loss,n=model.loss(x.to(self.device),y.to(self.device))
                if not n:continue
                if not torch.isfinite(loss):raise FloatingPointError('Ising loss is nonfinite')
                (loss/n).backward();nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);opt.step()
                total+=float(loss.detach());count+=n
            if not count:raise ValueError('Training data contain no mixed blocks')
            value=self.score_ising(model)
            if value<best_val-cfg['min_delta']:
                best_val,best_epoch,stale=value,epoch,0;save_checkpoint(best,dict(model=model.state_dict(),epoch=epoch))
            else:stale+=1
            row=dict(epoch=epoch,train_NLL=total/count,validation_NLL=value,best_epoch=best_epoch,seconds=time.monotonic()-started)
            history.append(row);write_json(folder/'history.json',history);print('ISING',json.dumps(row),flush=True)
            save_checkpoint(last,dict(model=model.state_dict(),optimizer=opt.state_dict(),epoch=epoch,stale=stale,best=best_val,best_epoch=best_epoch,history=history))
        model.load_state_dict(torch.load(best,map_location='cpu',weights_only=True)['model'])
        if abs(self.score_ising(model)-best_val)>1e-6:raise RuntimeError('Best Ising checkpoint failed validation replay')
        self.finish(folder,best,best_val,best_epoch,history)

    @torch.no_grad()
    def features(self,split,full):
        path=self.out/'cache'/f'{split}_{"full" if full else "base"}.pt'
        identity=dict(data=self.data_identity,limit=self.limit,base=sha256(self.out/'FrozenIsing.pt'))
        if full:identity['extra']=sha256(self.out/'ExtraPair45.pt')
        if path.exists():
            cached=torch.load(path,map_location='cpu',weights_only=True)
            if cached['identity']==identity:return cached['data']
        base=make_spatial_model(self.feature_protocol,chunk=16).to(self.device)
        base.load_state_dict(torch.load(self.out/'FrozenIsing.pt',map_location='cpu',weights_only=True)['model']);base.eval().requires_grad_(False)
        extra=None
        if full:
            extra=EnergyCorrection(64,2.).to(self.device)
            extra.load_state_dict(torch.load(self.out/'ExtraPair45.pt',map_location='cpu',weights_only=True)['model']);extra.eval().requires_grad_(False)
        collected={k:[] for k in KEYS}
        for x,y in self.data_loader(split):
            x,y=x.to(self.device),y.to(self.device);n,z,mixed=models4x.unpack(x,y)
            if not mixed.any():continue
            h=base.backbone(x)[mixed];o=base.head(h);n,z=n[mixed],z[mixed]
            c=extra(h,o,n) if full else h.new_zeros((len(h),45))
            data=dict(h=h,o=o,c=c,n=n,z=z,target=meso_targets(self.kernel,n,z))
            for k in KEYS:collected[k].append(data[k].cpu())
        if not collected['n']:raise ValueError(f'{split} contains no mixed blocks')
        result={k:torch.cat(v) for k,v in collected.items()}
        save_checkpoint(path,dict(identity=identity,data=result))
        print('FEATURES',split,'full' if full else 'base',len(result['n']),flush=True)
        return result

    def batch(self,data,indices):
        return {k:data[k][indices].to(self.device) for k in KEYS}

    def train_pair(self):
        cfg=self.config['pair'];folder,best,done=self.begin('ExtraPair45',{'base':sha256(self.out/'FrozenIsing.pt')})
        if done:return
        tr,va=self.features('train',False),self.features('val',False)
        seed_all(self.seed+31337);net=EnergyCorrection(64,2.).to(self.device)
        values=torch.cat([tr['h'],tr['o'],tr['n'].float()[:,None]/16],1)
        net.mean.copy_(values.mean(0).to(self.device));net.std.copy_(values.std(0,unbiased=False).clamp_min(1e-4).to(self.device))
        kernel=CountEnergyKernel(16);opt=torch.optim.AdamW(net.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
        def score():
            net.eval();total=0.
            with torch.no_grad():
                for start in range(0,len(va['n']),cfg['batch_blocks']):
                    d=self.batch(va,slice(start,start+cfg['batch_blocks']))
                    total+=float(kernel.nll(d['h'],d['o'],d['n'],d['z'],net,'pair').double().sum())
            return total/len(va['n'])
        last=folder/'last.pt';start=1;best_epoch=0;history=[]
        if last.exists():
            ck=torch.load(last,map_location='cpu',weights_only=True);net.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer'])
            start=ck['epoch']+1;best_val=ck['best'];best_epoch=ck['best_epoch'];history=ck['history']
        else:best_val=score();save_checkpoint(best,dict(model=net.state_dict(),epoch=0))
        for epoch in range(start,cfg['epochs']+1):
            seed_all(self.seed+epoch*1979);net.train();total=0.;started=time.monotonic()
            perm=torch.randperm(len(tr['n']),generator=torch.Generator().manual_seed(self.seed+epoch*1979+71))
            for indices in perm.split(cfg['batch_blocks']):
                d=self.batch(tr,indices);opt.zero_grad(set_to_none=True)
                values=kernel.nll(d['h'],d['o'],d['n'],d['z'],net,'pair')
                coefficients=net(d['h'],d['o'],d['n']);loss=values.mean()+cfg['coefficient_penalty']*coefficients.square().mean()
                if not torch.isfinite(loss):raise FloatingPointError('Pair loss is nonfinite')
                loss.backward();nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True);opt.step()
                total+=float(values.detach().double().sum())
            value=score()
            if value<best_val-1e-6:
                best_val,best_epoch=value,epoch;save_checkpoint(best,dict(model=net.state_dict(),epoch=epoch))
            row=dict(epoch=epoch,train_NLL=total/len(tr['n']),validation_NLL=value,best_epoch=best_epoch,seconds=time.monotonic()-started)
            history.append(row);write_json(folder/'history.json',history);print('PAIR',json.dumps(row),flush=True)
            save_checkpoint(last,dict(model=net.state_dict(),optimizer=opt.state_dict(),epoch=epoch,best=best_val,best_epoch=best_epoch,history=history))
        net.load_state_dict(torch.load(best,map_location='cpu',weights_only=True)['model'])
        if abs(score()-best_val)>1e-6:raise RuntimeError('Best pair checkpoint failed validation replay')
        self.finish(folder,best,best_val,best_epoch,history)

    def train_heads(self,variant):
        if variant=='FrozenPrior':return
        cfg=self.config['heads'];folder,best,done=self.begin(variant,{k:sha256(self.out/f'{k}.pt') for k in ['FrozenIsing','ExtraPair45']})
        if done:return
        tr,va=self.features('train',True),self.features('val',True)
        heads=initialize_heads(self.seed,tr,variant,self.device);params=list(heads.parameters())
        opt=torch.optim.AdamW(params,lr=cfg['lr'],weight_decay=cfg['weight_decay'])
        def score():
            heads.eval();total=0.
            with torch.no_grad():
                for start in range(0,len(va['n']),128):
                    d=self.batch(va,slice(start,start+128))
                    total+=float(self.kernel.nll(mode(variant),d,*heads).sum())
            return total/len(va['n'])
        last=folder/'last.pt';start=1;stale=0;best_epoch=0;history=[]
        if last.exists():
            ck=torch.load(last,map_location='cpu',weights_only=True)
            for h,w in zip(heads,ck['heads'],strict=True):h.load_state_dict(w)
            opt.load_state_dict(ck['optimizer']);start=ck['epoch']+1;best_val=ck['best'];best_epoch=ck['best_epoch'];stale=ck['stale'];history=ck['history']
        else:
            best_val=score();save_checkpoint(best,dict(heads=[h.state_dict() for h in heads],epoch=0,seed=self.seed))
        for epoch in range(start,cfg['epochs']+1):
            if epoch>cfg['min_epochs'] and stale>=cfg['patience']:break
            heads.train();total=0.;started=time.monotonic()
            perm=torch.randperm(len(tr['n']),generator=torch.Generator().manual_seed(self.seed+epoch*1777+33))
            for group in perm.split(cfg['effective_batch']):
                opt.zero_grad(set_to_none=True)
                for indices in group.split(cfg['microbatch']):
                    value=self.kernel.nll(mode(variant),self.batch(tr,indices),*heads).sum()
                    if not torch.isfinite(value):raise FloatingPointError('Residual head loss is nonfinite')
                    (value/len(group)).backward();total+=float(value.detach())
                nn.utils.clip_grad_norm_(params,cfg['grad_clip'],error_if_nonfinite=True);opt.step()
            value=score()
            if value<best_val-cfg['min_delta']:
                best_val,best_epoch,stale=value,epoch,0;save_checkpoint(best,dict(heads=[h.state_dict() for h in heads],epoch=epoch,seed=self.seed))
            else:stale+=1
            row=dict(epoch=epoch,train_NLL=total/len(tr['n']),validation_NLL=value,best_epoch=best_epoch,seconds=time.monotonic()-started)
            history.append(row);write_json(folder/'history.json',history);print('HEADS',variant,json.dumps(row),flush=True)
            save_checkpoint(last,dict(heads=[h.state_dict() for h in heads],optimizer=opt.state_dict(),epoch=epoch,best=best_val,best_epoch=best_epoch,stale=stale,history=history))
        ck=torch.load(best,map_location='cpu',weights_only=True)
        for h,w in zip(heads,ck['heads'],strict=True):h.load_state_dict(w)
        if abs(score()-best_val)>1e-7:raise RuntimeError('Best head checkpoint failed validation replay')
        self.finish(folder,best,best_val,best_epoch,history)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True,help='One output directory for a single task and seed')
    parser.add_argument('--task',choices=['agriculture'],required=True)
    parser.add_argument('--seed',type=int,default=17)
    parser.add_argument('--stage',choices=['all','priors','ising','pair','heads'],default='all')
    parser.add_argument('--variant',choices=VARIANTS,default='FineDual')
    parser.add_argument('--feature-protocol',choices=FEATURE_PROTOCOLS,default='image_only_v1')
    parser.add_argument('--init-priors',type=Path,help='Copy FrozenIsing.pt and ExtraPair45.pt before head-only training')
    parser.add_argument('--config',type=Path)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--max-epochs',type=int,help='Override the stage epoch caps for short engineering runs')
    parser.add_argument('--limit-crops',type=int,help='Limit training/validation examples for an engineering run')
    args=parser.parse_args()
    config=json.loads((args.config or PACKAGE/'configs'/f'{args.task}.json').read_text())
    if args.max_epochs is not None:
        if args.max_epochs<1:parser.error('--max-epochs must be positive')
        for stage in config.values():
            stage['epochs']=args.max_epochs;stage['min_epochs']=min(stage.get('min_epochs',args.max_epochs),args.max_epochs)
    if args.limit_crops is not None and args.limit_crops<1:parser.error('--limit-crops must be positive')
    if args.init_priors and args.stage!='heads':parser.error('--init-priors is used with --stage heads')
    trainer=Trainer(args.data,args.output,args.task,args.seed,args.device,config,args.limit_crops,args.feature_protocol)
    if args.init_priors:
        prior_protocol=json.loads((args.init_priors/'model_protocol.json').read_text())
        if prior_protocol.get('feature_protocol')!=args.feature_protocol:raise ValueError('Prior feature protocol differs from ablation')
        for name in ['FrozenIsing.pt','ExtraPair45.pt']:
            src,dst=args.init_priors/name,args.output/name
            if dst.exists() and sha256(src)!=sha256(dst):raise ValueError(f'Existing prior differs: {dst}')
            if not dst.exists():shutil.copy2(src,dst)
    if args.stage in ['all','priors','ising']:trainer.train_ising()
    if args.stage in ['all','priors','pair']:trainer.train_pair()
    if args.stage in ['all','heads']:trainer.train_heads(args.variant)

if __name__=='__main__':main()
