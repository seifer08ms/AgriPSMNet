"""Author-repository backbone adapters, plus shared exact-count-aware detail head.

Official code is cloned separately, never bundled. Do not claim that these
adaptations reproduce published supervised segmentation numbers.
"""
from __future__ import annotations
import inspect, importlib, importlib.util, json, sys, hashlib
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parent
import os
REPOS=Path(os.environ.get('PHYDSMNET_THIRD_PARTY',str(ROOT.parents[1]/'third_party')))


def add_repo(name,relative=''):
    path=REPOS/name/relative
    if not path.exists(): raise FileNotFoundError(f'Missing {path}. Run python scripts/fetch_baselines.py first.')
    if str(path.resolve()) not in sys.path: sys.path.insert(0,str(path.resolve()))


def construct(cls,**kw):
    sig=inspect.signature(cls)
    known={k:v for k,v in kw.items() if k in sig.parameters}
    return cls(**known)


def logits_from(x):
    if hasattr(x,'logits'): x=x.logits
    elif isinstance(x,dict):
        for key in ('logits','out','pred'):
            if key in x: x=x[key]; break
        else: raise ValueError(f'unknown model dict output {list(x)}')
    elif isinstance(x,(tuple,list)):
        x=next((v for v in x if isinstance(v,torch.Tensor) and v.ndim==4),None)
    if not isinstance(x,torch.Tensor) or x.ndim!=4:
        raise TypeError(f'expected model NCHW tensor, got {type(x)}')
    return x


class SmallUNet(nn.Module):
    """Only for smoke testing pipeline, never labeled as an external baseline."""
    def __init__(self):
        super().__init__()
        self.c1=nn.Sequential(nn.Conv2d(3,24,3,padding=1),nn.GELU(),nn.Conv2d(24,24,3,padding=1),nn.GELU())
        self.c2=nn.Sequential(nn.AvgPool2d(2),nn.Conv2d(24,48,3,padding=1),nn.GELU())
        self.out=nn.Conv2d(72,2,1)
    def forward(self,x):
        a=self.c1(x); b=self.c2(a)
        return self.out(torch.cat((a,F.interpolate(b,size=a.shape[-2:],mode='bilinear',align_corners=False)),1))

class LWGANetOfficial(nn.Module):
    def __init__(self):
        super().__init__()
        add_repo('LWGANet','segmentation')
        from geoseg.models.lwganet import LWGANet
        from geoseg.models.UNetFormer_lwganet import Decoder
        self.backbone=LWGANet(in_chans=3,stem_dim=32,depths=(1,2,4,2),norm_layer=dict(type='BN',requires_grad=True),fork_feat=True,pretrained=None)
        self.decoder=Decoder(encoder_channels=(32,64,128,256),decode_channels=64,window_size=4,num_classes=2)
    def forward(self,x):
        h,w=x.shape[-2:]
        feats=self.backbone(x)
        return self.decoder(*feats,h,w)


def author_network(name):
    if name=='toy': return SmallUNet()
    if name=='lwganet': return LWGANetOfficial()
    if name=='d2ls':
        add_repo('D2LS')
        from network.models.d2ls import DynamicDictionaryLearning
        # Model type, l=3 and token_length=2 follow the author's LoveDA example.
        # The author class may request a pretrained backbone depending on version.
        return construct(DynamicDictionaryLearning,model='convnext_base',token_length=2,num_classes=2,l=3,pretrained=False)
    if name=='unetformer':
        add_repo('GeoSeg')
        from geoseg.models.UNetFormer import UNetFormer
        return construct(UNetFormer,backbone_name='resnet18',pretrained=False,window_size=4,num_classes=2)
    if name=='buildformer':
        add_repo('BuildFormer')
        from geoseg.models.BuildFormer import BuildFormerSegDP, LWMSA
        if not getattr(LWMSA, '_oem_stable_l2norm', False):
            def stable_l2_norm(self, x):
                return F.normalize(
                    x.float(), p=2, dim=-2, eps=1e-6
                ).to(x.dtype)
            LWMSA.l2_norm = stable_l2_norm
            LWMSA._oem_stable_l2norm = True
        return construct(BuildFormerSegDP,num_classes=2,pretrained=False)
    if name=='efficient_pyramidmamba':
        add_repo('GeoSeg')
        from geoseg.models.PyramidMamba import EfficientPyramidMamba
        return construct(EfficientPyramidMamba,backbone_name='resnet18',pretrained=False,
                         num_classes=2,decoder_channels=128,last_feat_size=4)
    if name=='pyramidmamba':
        add_repo('GeoSeg')
        from geoseg.models.PyramidMamba import PyramidMamba
        return construct(PyramidMamba,backbone_name='swin_tiny_patch4_window7_224',
                         pretrained=False,num_classes=2,decoder_channels=128,last_feat_size=4,img_size=128)
    if name=='segformer':
        # Architecture-faithful HuggingFace Transformers implementation (not the NVlabs mmseg repo).
        from transformers import SegformerConfig, SegformerForSemanticSegmentation
        config=SegformerConfig(num_labels=2,num_channels=3,
                               depths=[2,2,2,2],hidden_sizes=[32,64,160,256],
                               num_attention_heads=[1,2,5,8],sr_ratios=[8,4,2,1],
                               decoder_hidden_size=256)
        return SegformerForSemanticSegmentation(config)
    raise ValueError(f'unknown model {name}')

class PhaseDecoder(nn.Module):
    """Shared adapter with per-4x4 subpixel DOF; same for all author models.

    Native 128x128 logits + learned pixelshuffle residual from 32x32 RGB,
    count fraction, and pooled author logits. All models get identical oracle
    count information; crucial to avoid per-cell constant-logit collapse.
    """
    def __init__(self):
        super().__init__()
        self.input=nn.LazyConv2d(64,kernel_size=3,padding=1)
        self.convs=nn.Sequential(nn.GELU(),nn.Conv2d(64,64,3,padding=1),nn.GELU(),
                                  nn.Conv2d(64,16,1))
        nn.init.zeros_(self.convs[-1].weight)
        nn.init.normal_(self.convs[-1].bias,0,0.01)
    def forward(self,native,coarse_rgb,coarse_fraction):
        native=logits_from(native)
        if native.shape[-2:]!=(128,128):
            native=F.interpolate(native,size=(128,128),mode='bilinear',align_corners=False)
        if native.shape[1]==1: native1=native
        elif native.shape[1]==2: native1=native[:,1:2]-native[:,0:1]
        else:
            # Standardised learned projection for 3+ class author networks.
            # The raw logits, rather than arbitrary channel selection, feed phase head.
            native1=native.mean(1,keepdim=True)
        x=torch.cat((coarse_rgb,coarse_fraction,
                     F.avg_pool2d(native,4,4)),dim=1)
        patch_logits=F.pixel_shuffle(self.convs(self.input(x)),upscale_factor=4)
        return native1 + patch_logits

def load_own_factory(entry):
    if not entry or ':' not in entry:
        raise ValueError('FineDual requires --own-entry path/to/real_model.py:build_model')
    location, func = entry.rsplit(':', 1)
    if location.endswith('.py'):
        fp=Path(location).expanduser().resolve()
        if not fp.is_file(): raise FileNotFoundError(f'Own model code missing: {fp}')
        if fp.name=='own_model_template.py':
            raise ValueError('Template is only a contract demo, not the real FineDual.')
        digest=hashlib.sha256(fp.read_bytes()).hexdigest()
        spec=importlib.util.spec_from_file_location('user_own_'+digest[:12],fp)
        module=importlib.util.module_from_spec(spec)
        sys.path.insert(0,str(fp.parent))
        spec.loader.exec_module(module)
    else:
        module=importlib.import_module(location)
    factory=getattr(module,func)
    if not callable(factory): raise TypeError(f'Not a callable model factory: {entry}')
    return factory


class ModelForOEM(nn.Module):
    def __init__(self,name,own_entry='',own_kwargs=None):
        super().__init__()
        self.name=name
        if name=='fine_dual':
            factory=load_own_factory(own_entry)
            kw=own_kwargs or {}
            # Do not silently ignore hyperparameters: this invalidates HPO claims.
            sig=inspect.signature(factory)
            if not any(x.kind==inspect.Parameter.VAR_KEYWORD for x in sig.parameters.values()):
                extras=set(kw)-set(sig.parameters)
                if extras:raise ValueError(f'Your FineDual factory does not accept {sorted(extras)}')
            self.net=factory(**kw)
            if not isinstance(self.net,nn.Module):raise TypeError('FineDual factory must return torch.nn.Module')
            self.adapter=None
        else:
            self.net=author_network(name)
            self.adapter=PhaseDecoder()
    def forward(self,coarse_rgb,oracle_fraction):
        if self.name=='fine_dual':
            logits=logits_from(self.net(coarse_rgb,oracle_fraction))
            if logits.shape != (coarse_rgb.shape[0],1,128,128):
                raise ValueError(f'FineDual must return B,1,128,128 raw logits; got {logits.shape}')
            return logits
        rgb128=F.interpolate(coarse_rgb,size=(128,128),mode='bilinear',align_corners=False)
        native=self.net(rgb128)
        return self.adapter(native,coarse_rgb,oracle_fraction)

