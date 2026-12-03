"""FP64 statistics for the post-Mamba BatchNorm, with FP32 model parameters.

The architecture, affine parameters, epsilon, momentum, and objective are
unchanged. Float64 running buffers preserve variances exceeding FP32 range.
"""
import torch
from torch import nn
from torch.nn import functional as F

TARGET='net.decoder.b3.conv_ffn.conv.1'

class FP64StatisticsBatchNorm2d(nn.BatchNorm2d):
    def forward(self, input):
        self._check_input_dim(input)
        factor=0.0 if self.momentum is None else self.momentum
        if self.training and self.track_running_stats:
            if self.num_batches_tracked is not None:
                self.num_batches_tracked.add_(1)
                factor=1.0/float(self.num_batches_tracked) if self.momentum is None else self.momentum
        training=self.training or (self.running_mean is None and self.running_var is None)
        mean=self.running_mean if (not self.training or self.track_running_stats) else None
        var=self.running_var if (not self.training or self.track_running_stats) else None
        return F.batch_norm(input.double(),mean,var,
                            self.weight.double() if self.weight is not None else None,
                            self.bias.double() if self.bias is not None else None,
                            training,factor,self.eps).to(input.dtype)

def install(model):
    target=model.get_submodule(TARGET)
    if isinstance(target,FP64StatisticsBatchNorm2d):return model
    if type(target) is not nn.BatchNorm2d:raise TypeError(type(target))
    target.__class__=FP64StatisticsBatchNorm2d
    if target.running_mean is not None:target.running_mean=target.running_mean.double()
    if target.running_var is not None:target.running_var=target.running_var.double()
    return model

def install_factory():
    import models
    original=models.ModelForOEM
    def factory(name,*args,**kwargs):
        model=original(name,*args,**kwargs)
        return install(model) if name=='pyramidmamba' else model
    models.ModelForOEM=factory

def finite_state(model):
    return [name for name,value in model.state_dict().items()
            if torch.is_tensor(value) and not bool(torch.isfinite(value).all())]
