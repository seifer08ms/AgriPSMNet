"""Paper-based agricultural adaptations of Jia MF-U-Net and GAN-SRM.

Exact architecture decisions and unavailable details are recorded in
 audit/professional_baseline_implementation.md; these are independent implementations.
"""
import torch
from torch import nn
from torch.nn import functional as F


class ResidualConv(nn.Module):
    def __init__(self,cin,width=64):
        super().__init__()
        self.skip=nn.Identity() if cin==width else nn.Conv2d(cin,width,1)
        self.net=nn.Sequential(nn.Conv2d(cin,width,3,padding=1),nn.ReLU(),nn.Conv2d(width,width,3,padding=1))
    def forward(self,x):return F.relu(self.skip(x)+self.net(x))


class ChannelSpatialAttention(nn.Module):
    def __init__(self,width=64,reduction=16):
        super().__init__()
        self.channel=nn.Sequential(nn.Conv2d(width,width//reduction,1),nn.ReLU(),nn.Conv2d(width//reduction,width,1))
        self.spatial=nn.Conv2d(2,1,7,padding=3)
    def forward(self,x):
        weights=torch.sigmoid(self.channel(F.adaptive_avg_pool2d(x,1))+self.channel(F.adaptive_max_pool2d(x,1)))
        x=x*weights
        return x*torch.sigmoid(self.spatial(torch.cat([x.mean(1,keepdim=True),x.amax(1,keepdim=True)],1)))


class JiaMFUNet(nn.Module):
    """Six denoising layers, four residual encoder blocks, six fused decoder blocks."""
    def __init__(self,width=64):
        super().__init__()
        layers=[]
        for i in range(6):layers.extend([nn.Conv2d(1 if i==0 else width,width,3,padding=1),nn.ReLU()])
        self.denoise=nn.Sequential(*layers);self.stem=nn.Conv2d(width,width,1)
        self.encoder=nn.ModuleList([ResidualConv(width,width) for _ in range(4)])
        self.attention=ChannelSpatialAttention(width)
        self.decoder=nn.ModuleList([ResidualConv(width if i in (0,5) else 2*width,width) for i in range(6)])
        self.up=nn.ModuleList([nn.ConvTranspose2d(width,width,2,stride=2) for _ in range(2)])
        self.projection=nn.ModuleList([nn.Conv2d(width,2,1) for _ in range(6)])
    def forward(self,fraction):
        size=(fraction.shape[-2]*4,fraction.shape[-1]*4)
        x=F.interpolate(fraction,size=size,mode='bilinear',align_corners=False)
        features=[self.stem(self.denoise(x))]
        for block in self.encoder:features.append(block(F.max_pool2d(features[-1],2)))
        h=self.decoder[0](self.attention(features[-1]));decoded=[h]
        for i,skip in enumerate(reversed(features[:-1])):
            h=F.interpolate(h,size=skip.shape[-2:],mode='bilinear',align_corners=False) if i<2 else self.up[i-2](h)
            if h.shape[-2:]!=skip.shape[-2:]:raise ValueError('Jia spatial alignment failed')
            h=self.decoder[i+1](torch.cat([skip,h],1));decoded.append(h)
        decoded.append(self.decoder[5](h))
        logits=sum(F.interpolate(proj(feat),size=size,mode='bilinear',align_corners=False)
                   for proj,feat in zip(self.projection,decoded,strict=True))
        return logits[:,1:2]-logits[:,0:1]


class GANResidual(nn.Module):
    def __init__(self,width=64):
        super().__init__();self.net=nn.Sequential(nn.Conv2d(width,width,3,padding=1),nn.BatchNorm2d(width),nn.PReLU(width),nn.Conv2d(width,width,3,padding=1),nn.BatchNorm2d(width))
    def forward(self,x):return x+self.net(x)


class GANSRMGenerator(nn.Module):
    """SRGAN residual/pixel-shuffle backbone and binary deconvolutional mapping head."""
    def __init__(self,width=64,residual_blocks=16):
        super().__init__()
        self.stem=nn.Sequential(nn.Conv2d(2,width,9,padding=4),nn.PReLU(width))
        self.residual=nn.Sequential(*[GANResidual(width) for _ in range(residual_blocks)])
        self.trunk=nn.Sequential(nn.Conv2d(width,width,3,padding=1),nn.BatchNorm2d(width))
        self.up=nn.Sequential(nn.Conv2d(width,4*width,3,padding=1),nn.PixelShuffle(2),nn.PReLU(width),
                              nn.Conv2d(width,4*width,3,padding=1),nn.PixelShuffle(2),nn.PReLU(width))
        self.mapping=nn.ConvTranspose2d(width,1,9,padding=4)
    def forward(self,fraction):
        x=self.stem(torch.cat([1-fraction,fraction],1))
        return self.mapping(self.up(x+self.trunk(self.residual(x))))


class GANSRMDiscriminator(nn.Module):
    def __init__(self):
        super().__init__();layers=[];channels=[1,64,64,128,128,256,256,512,512]
        for i,(a,b) in enumerate(zip(channels[:-1],channels[1:])):
            layers.append(nn.Conv2d(a,b,3,stride=1 if i%2==0 else 2,padding=1))
            if i:layers.append(nn.BatchNorm2d(b))
            layers.append(nn.LeakyReLU(.2))
        self.convolutions=nn.Sequential(*layers)
        self.dense=nn.Sequential(nn.Flatten(),nn.Linear(512*8*8,1024),nn.LeakyReLU(.2),nn.Linear(1024,1))
    def forward(self,x):
        if x.shape[-2:]!=(128,128):raise ValueError('This discriminator is defined for the common 128x128 target protocol')
        return self.dense(self.convolutions(x))


def make_model(method):
    if method=='jia_mfunet':return JiaMFUNet()
    if method=='gan_srm':return GANSRMGenerator()
    raise ValueError(method)


def initialize_gan(module):
    if isinstance(module,(nn.Conv2d,nn.ConvTranspose2d,nn.Linear)):
        nn.init.normal_(module.weight,0.,.02)
        if module.bias is not None:nn.init.zeros_(module.bias)
    elif isinstance(module,nn.BatchNorm2d):
        nn.init.ones_(module.weight);nn.init.zeros_(module.bias)
