"""Small trainable detector with deterministic signed-64-bit power filter banks.

Original implementation. The power-code idea is inspired by tiny-vision, but no
tiny-vision code, learned weights or training images are redistributed.
Each spatial stage uses one identity and three generated depthwise filters per
input channel. Learned pointwise projections mix those features. Spatial weights
are regenerated once at load, not on every frame. This does not reduce MAC count.
"""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def power_values(code: int):
    if not 32 <= int(code) <= 126:
        raise ValueError("Power seeds must be printable ASCII 32..126")
    mask=(1<<64)-1
    values=[]
    for exponent in range(11,21):
        low=pow(int(code),exponent,1<<64)&mask
        signed=low-(1<<64) if low>=(1<<63) else low
        values.append(signed/(1<<63))
    return np.asarray(values,dtype=np.float32)


def make_filters(seeds):
    kernels=[]
    for row in np.asarray(seeds,dtype=np.uint8):
        identity=np.zeros((3,3),np.float32);identity[1,1]=1
        kernels.append(identity)
        for code in row:
            k=power_values(int(code))[:9].reshape(3,3).copy()
            k-=k.mean();k/=max(float(np.sqrt((k*k).sum())),1e-6)
            kernels.append(k)
    return np.asarray(kernels,dtype=np.float32)[:,None]


class SpatialMix(nn.Module):
    def __init__(self,cin,cout,stride=1,dilation=1,seed=0,overflow=True):
        super().__init__();self.stride=stride;self.dilation=dilation;self.cin=cin;self.overflow=overflow
        if overflow:
            rng=np.random.default_rng(seed)
            # Reject nearly degenerate seeds while retaining the exact power rule.
            choices=np.array([s for s in range(33,127) if power_values(s)[:9].std()>.08])
            seeds=rng.choice(choices,size=(cin,3),replace=True).astype(np.uint8)
            self.register_buffer('seeds',torch.from_numpy(seeds))
            self.register_buffer('spatial',torch.from_numpy(make_filters(seeds)),persistent=False)
            self.project=nn.Conv2d(cin*4,cout,1,bias=False)
        else:
            self.conv=nn.Conv2d(cin,cout,3,stride,padding=dilation,dilation=dilation,bias=False)
        self.norm=nn.BatchNorm2d(cout)

    def regenerate(self):
        if self.overflow:self.spatial.copy_(torch.from_numpy(make_filters(self.seeds.cpu().numpy())).to(self.spatial.device))

    def forward(self,x):
        if self.overflow:
            x=F.conv2d(x,self.spatial,stride=self.stride,padding=self.dilation,dilation=self.dilation,groups=self.cin)
            x=self.project(x)
        else:x=self.conv(x)
        return F.silu(self.norm(x))


class BottleNet(nn.Module):
    stride=8
    def __init__(self,overflow=True,seed=20270101):
        super().__init__();self.overflow=overflow;self.seed=seed
        self.blocks=nn.ModuleList([
            SpatialMix(3,24,2,1,seed,overflow),
            SpatialMix(24,32,2,1,seed+1,overflow),
            SpatialMix(32,48,2,1,seed+2,overflow),
            SpatialMix(48,64,1,1,seed+3,overflow),
            SpatialMix(64,64,1,2,seed+4,overflow),
            SpatialMix(64,64,1,2,seed+5,overflow),
        ])
        self.head=nn.Sequential(nn.Conv2d(64,48,1),nn.SiLU(),nn.Conv2d(48,5,1))
        nn.init.constant_(self.head[-1].bias,0.)
        with torch.no_grad():self.head[-1].bias[0]=-2.19

    def forward(self,x):
        for block in self.blocks:x=block(x)
        return self.head(x)

    def regenerate(self):
        for b in self.blocks:b.regenerate()


def load_model(path):
    payload=torch.load(path,map_location='cpu',weights_only=True)
    model=BottleNet(overflow=payload['overflow'],seed=payload['seed'])
    model.load_state_dict(payload['state_dict']);model.regenerate();model.eval()
    return model,payload
