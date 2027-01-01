"""Torch-only trainable architecture for the original compact BottleNet v2."""
import torch
from torch import nn
from torch.nn import functional as F
from .overflow_network import SpatialMix


class BottleNetV2(nn.Module):
    stride = 8
    architecture = 'bottlenet-v2-fpn-gn'

    def __init__(self, overflow=True, seed=20270101):
        super().__init__()
        self.overflow, self.seed = bool(overflow), int(seed)
        specifications = [(3,16,2),(16,24,2),(24,40,2),(40,64,2),
                          (64,80,2),(80,80,1),(64,64,1),(64,64,1)]
        blocks = []
        for i, (cin,cout,stride) in enumerate(specifications):
            block = SpatialMix(cin,cout,stride,1,seed+i,overflow)
            block.norm = nn.GroupNorm(8,cout)
            blocks.append(block)
        self.blocks = nn.ModuleList(blocks)
        self.lateral8 = nn.Conv2d(40,64,1)
        self.lateral16 = nn.Conv2d(64,64,1)
        self.lateral32 = nn.Conv2d(80,64,1)
        self.head = nn.Sequential(nn.Conv2d(64,48,1),nn.SiLU(),nn.Conv2d(48,5,1))
        nn.init.constant_(self.head[-1].bias,0.)
        with torch.no_grad():
            self.head[-1].bias[0] = -2.19

    def forward(self,x):
        x=self.blocks[0](x)
        x=self.blocks[1](x)
        x8=self.blocks[2](x)
        x16=self.blocks[3](x8)
        x32=self.blocks[5](self.blocks[4](x16))
        p16=self.lateral16(x16)+F.interpolate(self.lateral32(x32),size=x16.shape[-2:],mode='nearest')
        p16=self.blocks[6](p16)
        p8=self.lateral8(x8)+F.interpolate(p16,size=x8.shape[-2:],mode='nearest')
        return self.head(self.blocks[7](p8))

    def regenerate(self):
        for block in self.blocks:
            block.regenerate()

