"""Image-only and RGB/fraction-context encoders for count-conditioned spatial mapping."""
import torch
from .core.models4x import IsingModel

def image_features_only(module,inputs):
 x=inputs[0]
 return (torch.cat((x[:,:3],torch.zeros_like(x[:,3:4])),dim=1),)

class ImageOnlyIsing(IsingModel):
    """Retain the exact-count kernel while preventing count-channel feature leakage."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.backbone.register_forward_pre_hook(image_features_only)

FEATURE_PROTOCOLS=('image_only_v1','fraction_context_v1')

def make_spatial_model(feature_protocol='image_only_v1',**kwargs):
    if feature_protocol=='image_only_v1':return ImageOnlyIsing(**kwargs)
    if feature_protocol=='fraction_context_v1':return IsingModel(**kwargs)
    raise ValueError('Unknown spatial feature protocol')
