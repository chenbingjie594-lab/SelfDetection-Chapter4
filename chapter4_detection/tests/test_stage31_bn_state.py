import torch
import torch.nn as nn
from chapter4_detection.models.stage31_bn_control import snapshot_bn,restore_bn
class M(nn.Module):
 def __init__(self):super().__init__();self.model=nn.ModuleList([nn.Identity(),nn.Sequential(nn.BatchNorm2d(3))])
def test_snapshot_restore_is_exact():
 m=M().train();s=snapshot_bn(m);m.model[-1](torch.randn(2,3,4,4));assert m.model[-1][0].num_batches_tracked==1;restore_bn(m,s);assert m.model[-1][0].num_batches_tracked==0;assert torch.equal(m.model[-1][0].running_mean,s['model.1.0']['running_mean'])
