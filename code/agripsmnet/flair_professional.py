"""Train independently implemented fraction-only professional spatial baselines."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from .data import CropDataset,load_split
from .paths import assert_output,assert_training_data
from .professional_spm import make_model,GANSRMDiscriminator,initialize_gan
from .utils import configure,seed_all,sha256,write_json,save_checkpoint


def train(data,output,method,seed=17,device='cuda:0',epochs=None,steps=None,batch_size=None,noise_mean=0.,noise_std=0.,initial_checkpoint=None):
    data=Path(data);assert_training_data(data);output=assert_output(output);output.mkdir(parents=True,exist_ok=True)
    device=configure(device);seed_all(seed+31037)
    if noise_std<0 or (method!='jia_mfunet' and (noise_mean or noise_std)):raise ValueError('Gaussian fraction simulation is defined only for the Jia spatial model')
    adversarial=method=='gan_srm';epochs=epochs or (100 if not adversarial else 1000);steps=steps or (2000 if adversarial else 10**9)
    batch_size=batch_size or (32 if adversarial else 16);lr=.0001
    settings=dict(method=method,seed=seed,epochs=epochs,maximum_updates=steps,batch_size=batch_size,lr=lr,
                  weight_decay=0. if adversarial else .01,noise_mean=noise_mean,noise_std=noise_std,noise_rule='additive Gaussian on training fractions; fresh deterministic epoch stream; clean validation fractions',minimum_epochs=12,patience=10,input='fraction_only',initial_checkpoint_sha256=sha256(initial_checkpoint) if initial_checkpoint else None)
    identity=dict(settings=settings,sources={p.name:sha256(p) for p in [Path(__file__),Path(__file__).with_name('professional_spm.py')]},
                  data={f'{s}_{k}':sha256(data/f'{s}_{k}') for s in ['train','val'] for k in ['x.npy','y.npy','ids.csv']})
    path=output/'identity.json'
    if path.exists() and json.loads(path.read_text())!=identity:raise ValueError('Professional training identity changed')
    write_json(path,identity)
    if (output/'done.json').exists():
        done=json.loads((output/'done.json').read_text())
        if sha256(output/'best.pt')!=done['checkpoint_sha256']:raise ValueError('Best checkpoint changed')
        print('REUSE_PROFESSIONAL',output,flush=True);return
    datasets={s:load_split(data,s)[:2] for s in ['train','val']}
    def loader(split,epoch=0):
        return DataLoader(CropDataset(*datasets[split],'agriculture',seed,epoch),batch_size=batch_size,shuffle=bool(epoch),
                          num_workers=0,generator=torch.Generator().manual_seed(seed+1901*epoch+411))
    model=make_model(method).to(device)
    if initial_checkpoint:
        initial=torch.load(initial_checkpoint,map_location='cpu',weights_only=True)
        assert initial['method']==method
        model.load_state_dict(initial['model'])
    discriminator=GANSRMDiscriminator().to(device) if adversarial else None
    if adversarial:
        discriminator.apply(initialize_gan)
        if not initial_checkpoint:model.apply(initialize_gan)
        opt=torch.optim.Adam(model.parameters(),lr=lr);dopt=torch.optim.Adam(discriminator.parameters(),lr=lr)
        scheduler=None
    else:
        opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.01)
        scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',factor=.5,patience=5)
        dopt=None
    @torch.no_grad()
    def validate():
        model.eval();total=0.;pixels=0;tp=fp=fn=0
        for x,y in loader('val'):
            logits=model(x[:,3:4].to(device));target=y[:,None].to(device);p=logits.sigmoid()
            loss=F.mse_loss(p,target,reduction='sum') if adversarial else F.binary_cross_entropy_with_logits(logits,target,reduction='sum')
            total+=float(loss.double());pixels+=target.numel();binary=p>=.5;truth=target.bool()
            tp+=int((binary&truth).sum());fp+=int((binary&~truth).sum());fn+=int((~binary&truth).sum())
        return total/pixels,2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 1.
    last=output/'last.pt';best_path=output/'best.pt';history=[];start=1;updates=0;stale=0;best_epoch=0
    if last.exists():
        state=torch.load(last,map_location='cpu',weights_only=True)
        model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);history=state['history'];start=state['epoch']+1
        best_value=state['best_value'];best_epoch=state['best_epoch'];stale=state['stale'];updates=state['updates']
        if adversarial:discriminator.load_state_dict(state['discriminator']);dopt.load_state_dict(state['doptimizer'])
        else:scheduler.load_state_dict(state['scheduler'])
    else:
        best_value,score=validate();save_checkpoint(best_path,dict(model=model.state_dict(),method=method,epoch=0))
    for epoch in range(start,epochs+1):
        if updates>=steps or (not adversarial and epoch>12 and stale>=10):break
        seed_all(seed+epoch*1901+31037);model.train();total=totald=content_total=adversarial_total=items=0.;started=time.monotonic()
        for x,y in loader('train',epoch):
            if updates>=steps:break
            fraction=x[:,3:4].to(device);target=y[:,None].to(device)
            if noise_mean or noise_std:fraction=fraction+noise_mean+noise_std*torch.randn_like(fraction)
            if adversarial:
                discriminator.train()
                for p in discriminator.parameters():p.requires_grad_(True)
                dopt.zero_grad(set_to_none=True)
                with torch.no_grad():fake=model(fraction).sigmoid()
                real=discriminator(target);generated=discriminator(fake)
                dloss=.5*(F.binary_cross_entropy_with_logits(real,torch.ones_like(real))+F.binary_cross_entropy_with_logits(generated,torch.zeros_like(generated)))
                if not torch.isfinite(dloss):raise FloatingPointError('Nonfinite discriminator loss')
                dloss.backward();torch.nn.utils.clip_grad_norm_(discriminator.parameters(),5.,error_if_nonfinite=True);dopt.step()
                discriminator.train()
                for p in discriminator.parameters():p.requires_grad_(False)
                opt.zero_grad(set_to_none=True);probability=model(fraction).sigmoid();adversarial_logit=discriminator(probability)
                content=F.mse_loss(probability,target);adversarial_loss=F.binary_cross_entropy_with_logits(adversarial_logit,torch.ones_like(adversarial_logit))
                loss=content+adversarial_loss
                content_total+=float(content.detach())*len(x);adversarial_total+=float(adversarial_loss.detach())*len(x)
                totald+=float(dloss.detach())*len(x)
            else:
                opt.zero_grad(set_to_none=True);loss=F.binary_cross_entropy_with_logits(model(fraction),target)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite professional model loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);opt.step()
            total+=float(loss.detach())*len(x);items+=len(x);updates+=1
        value,dice=validate()
        if value<best_value-1e-6:
            best_value,best_epoch,stale=value,epoch,0;save_checkpoint(best_path,dict(model=model.state_dict(),method=method,epoch=epoch))
        else:stale+=1
        if scheduler:scheduler.step(dice)
        row=dict(epoch=epoch,updates=updates,training_loss=total/items,discriminator_loss=totald/items if adversarial else None,
                 training_content_loss=content_total/items if adversarial else None,training_adversarial_loss=adversarial_total/items if adversarial else None,
                 validation_loss=value,validation_Dice=dice,best_epoch=best_epoch,lr=opt.param_groups[0]['lr'],seconds=time.monotonic()-started)
        history.append(row);write_json(output/'history.json',history);print('PROFESSIONAL',method,json.dumps(row),flush=True)
        state=dict(model=model.state_dict(),optimizer=opt.state_dict(),epoch=epoch,updates=updates,history=history,best_value=best_value,best_epoch=best_epoch,stale=stale)
        if adversarial:state.update(discriminator=discriminator.state_dict(),doptimizer=dopt.state_dict())
        else:state['scheduler']=scheduler.state_dict()
        save_checkpoint(last,state)
    model.load_state_dict(torch.load(best_path,map_location='cpu',weights_only=True)['model']);replay,_=validate()
    if abs(replay-best_value)>1e-6:raise AssertionError('Validation replay differs from selected checkpoint')
    write_json(output/'done.json',dict(complete=True,checkpoint_sha256=sha256(best_path),best_epoch=best_epoch,best_validation_loss=best_value,updates=updates,trainable_parameters=sum(p.numel() for p in model.parameters())))
    print('PROFESSIONAL_TRAIN_COMPLETE',method,seed,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['data','output']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--method',choices=['jia_mfunet','gan_srm'],required=True);p.add_argument('--seed',type=int,default=17);p.add_argument('--device',default='cuda:0')
    for k in ['epochs','steps','batch-size']:p.add_argument('--'+k,type=int)
    p.add_argument('--noise-mean',type=float,default=0.);p.add_argument('--noise-std',type=float,default=0.)
    p.add_argument('--initial-checkpoint',type=Path,required=True)
    train(**vars(p.parse_args()))
if __name__=='__main__':main()
