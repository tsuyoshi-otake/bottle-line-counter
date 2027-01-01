"""Full-rank deterministic power64 spatial basis for BottleNet v2.

This is an explicitly documented follow-on after the former-test development
errors of the original four runs. It introduces no new data. Raw power kernels
are centered, then orthogonalized against identity and previously accepted
kernels. The final nine kernels form an orthonormal basis for all 3x3 filters.
Only eight printable ASCII seed bytes per input channel are stored compactly.
The learned 1x1 mixing consequently has ordinary 3x3-convolution capacity; the
fixed depthwise stage adds work, so seed generation is not a speedup claim.
"""
from __future__ import annotations
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def raw_power_kernel(code):
    code=int(code)
    if not 32<=code<=126:raise ValueError('Seed must be printable ASCII 32..126')
    values=[]
    for exponent in range(11,20):
        low=pow(code,exponent,1<<64)
        signed=low-(1<<64) if low>=(1<<63) else low
        values.append(signed/(1<<63))
    values=np.asarray(values,dtype=np.float64)
    return values-values.mean()


def _orthogonal_candidate(code,basis):
    vector=raw_power_kernel(code)
    original=float(np.linalg.norm(vector))
    if original<1e-10:return None
    vector=vector/original
    # Reorthogonalization makes the rank/conditioning check stable in float64.
    for _ in range(2):
        for previous in basis:vector-=np.dot(vector,previous)*previous
    remaining=float(np.linalg.norm(vector))
    if remaining<.02:return None
    return vector/remaining


def choose_fullrank_seeds(channels,seed):
    rng=np.random.default_rng(int(seed));all_seeds=[]
    identity=np.zeros(9,dtype=np.float64);identity[4]=1.
    for channel in range(int(channels)):
        basis=[identity.copy()];chosen=[]
        for code in rng.permutation(np.arange(32,127,dtype=np.uint8)):
            vector=_orthogonal_candidate(int(code),basis)
            if vector is None:continue
            chosen.append(int(code));basis.append(vector)
            if len(chosen)==8:break
        if len(chosen)!=8:raise RuntimeError(f'Could not construct full rank basis for channel {channel}')
        all_seeds.append(chosen)
    return np.asarray(all_seeds,dtype=np.uint8).reshape(channels,8)


def make_fullrank_filters(seeds):
    seeds=np.asarray(seeds,dtype=np.uint8)
    if seeds.ndim!=2 or seeds.shape[1]!=8:raise ValueError('Expected eight seeds per input channel')
    identity=np.zeros(9,dtype=np.float64);identity[4]=1.
    kernels=[]
    for row in seeds:
        if len(set(map(int,row)))!=8:raise ValueError('Full-rank seed row must use distinct codes')
        basis=[identity.copy()]
        for code in row:
            vector=_orthogonal_candidate(int(code),basis)
            if vector is None:raise ValueError('Stored seed row does not reconstruct a stable full-rank basis')
            basis.append(vector)
        matrix=np.stack(basis)
        if not np.allclose(matrix@matrix.T,np.eye(9),atol=1e-10,rtol=0):raise ValueError('Basis is not orthonormal')
        kernels.extend(matrix.reshape(9,1,3,3))
    return np.asarray(kernels,dtype=np.float32)


class FullRankSpatialMix(nn.Module):
    def __init__(self,cin,cout,stride,seed):
        super().__init__();self.cin=cin;self.stride=stride;self.overflow=True
        seeds=choose_fullrank_seeds(cin,seed)
        self.register_buffer('seeds',torch.from_numpy(seeds))
        self.register_buffer('spatial',torch.from_numpy(make_fullrank_filters(seeds)),persistent=False)
        self.project=nn.Conv2d(cin*9,cout,1,bias=False)
        self.norm=nn.GroupNorm(8,cout)

    def regenerate(self):
        self.spatial.copy_(torch.from_numpy(make_fullrank_filters(self.seeds.cpu().numpy())).to(self.spatial.device))

    def forward(self,x):
        x=F.conv2d(x,self.spatial,stride=self.stride,padding=1,groups=self.cin)
        return F.silu(self.norm(self.project(x)))


class FullRankBottleNetV2(nn.Module):
    stride=8
    architecture='bottlenet-v2-power64-fullrank-fpn-gn'

    def __init__(self,seed=20270101):
        super().__init__();self.overflow=True;self.seed=int(seed)
        specifications=[(3,16,2),(16,24,2),(24,40,2),(40,64,2),(64,80,2),(80,80,1),(64,64,1),(64,64,1)]
        self.blocks=nn.ModuleList([FullRankSpatialMix(ci,co,st,self.seed+i) for i,(ci,co,st) in enumerate(specifications)])
        self.lateral8=nn.Conv2d(40,64,1);self.lateral16=nn.Conv2d(64,64,1);self.lateral32=nn.Conv2d(80,64,1)
        self.head=nn.Sequential(nn.Conv2d(64,48,1),nn.SiLU(),nn.Conv2d(48,5,1))
        nn.init.constant_(self.head[-1].bias,0.)
        with torch.no_grad():self.head[-1].bias[0]=-2.19

    def forward(self,x):
        x=self.blocks[0](x);x=self.blocks[1](x);x8=self.blocks[2](x);x16=self.blocks[3](x8)
        x32=self.blocks[5](self.blocks[4](x16))
        p16=self.lateral16(x16)+F.interpolate(self.lateral32(x32),size=x16.shape[-2:],mode='nearest')
        p16=self.blocks[6](p16)
        p8=self.lateral8(x8)+F.interpolate(p16,size=x8.shape[-2:],mode='nearest')
        return self.head(self.blocks[7](p8))

    def regenerate(self):
        for block in self.blocks:block.regenerate()


def load_fullrank_v2(path):
    payload=torch.load(path,map_location='cpu',weights_only=True)
    if payload.get('architecture')!=FullRankBottleNetV2.architecture:raise ValueError('Not a full-rank v2 checkpoint')
    model=FullRankBottleNetV2(payload['seed']);model.load_state_dict(payload['state_dict']);model.regenerate();model.eval()
    return model,payload


def audit_fullrank_basis(model):
    layers=[];rng=np.random.default_rng(20270101)
    for index,block in enumerate(model.blocks):
        stored=block.seeds.detach().cpu().numpy();filters=make_fullrank_filters(stored)
        matrices=filters.reshape(block.cin,9,9).astype(np.float64)
        gram=matrices@np.swapaxes(matrices,-1,-2)
        singular=np.linalg.svd(matrices,compute_uv=False)
        target=rng.normal(size=(block.cin,3,9))
        coefficients=target@np.swapaxes(matrices,-1,-2);reconstructed=coefficients@matrices
        ranks=np.linalg.matrix_rank(matrices,tol=1e-6)
        layers.append({'layer':index,'channels':block.cin,'all_rank_9':bool(np.all(ranks==9)),
                       'rank_min':int(ranks.min()),'singular_value_min':float(singular.min()),'singular_value_max':float(singular.max()),
                       'condition_max':float(np.max(singular[:,0]/singular[:,-1])),
                       'gram_max_abs_error':float(np.max(np.abs(gram-np.eye(9)))),
                       'arbitrary_kernel_reconstruction_max_error':float(np.max(np.abs(target-reconstructed))),
                       'seed_regeneration_bit_exact':bool(np.array_equal(filters,block.spatial.detach().cpu().numpy())),
                       'seed_bytes':int(stored.nbytes),'fixed_coefficients':int(filters.size)})
    return {'layers':layers,'all_rank_9':all(x['all_rank_9'] for x in layers),'channels':sum(x['channels'] for x in layers),
            'seed_bytes':sum(x['seed_bytes'] for x in layers),'fixed_coefficients':sum(x['fixed_coefficients'] for x in layers),
            'trainable_parameters':sum(p.numel() for p in model.parameters()),
            'mathematical_basis':'For each input channel an orthonormal 9x9 row matrix B spans R^9. Every 3x3 filter w equals (w B^T) B. Depthwise bank responses followed by learned 1x1 coefficients can therefore express an arbitrary ordinary 3x3 convolution.',
            'precision_scope':'Integer modulo-2^64 powers are exact; centering and two-pass Gram-Schmidt use float64, then fixed filters are stored as float32.',
            'performance_scope':'Expanded basis restores full spatial expressivity and increases learned parameters/MACs toward standard convolutions; fixed depthwise filtering adds work. Seed regeneration is a storage representation, not an inherent inference speedup.'}
