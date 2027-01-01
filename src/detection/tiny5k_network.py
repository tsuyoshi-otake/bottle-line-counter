"""Training-only original tiny detectors; deployment does not import Torch."""
from __future__ import annotations
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .tiny5k_codec import block_specs, default_metadata, power_filters, power_values


def fake_quant(value, bits):
    limit = (1 << (bits - 1)) - 1
    dims = tuple(range(1, value.ndim))
    scale = (value.detach().abs().amax(dims, keepdim=True) / limit).clamp(min=1e-8)
    q = (value / scale).round().clamp(-limit, limit) * scale
    return value + (q - value).detach()


def half_round(value):
    return value + (value.half().float() - value).detach()


class TinyBlock(nn.Module):
    def __init__(self, cin, cout, stride, dilation, index, meta, seed):
        super().__init__()
        self.variant, self.stride, self.dilation = meta['variant'], stride, dilation
        self.cin, self.bits, self.quantized = cin, meta['bits'], False
        self.epsilon, self.groups = meta['norm_epsilon'], meta['groups']
        if self.variant == 'power8':
            choices = [v for v in range(33, 127) if power_values(v).std() > .08]
            rng = np.random.default_rng(seed + index)
            seeds = rng.choice(choices, size=(cin, meta['power_generated_filters']), replace=True).astype(np.uint8)
            self.register_buffer('seeds', torch.from_numpy(seeds))
            self.register_buffer('spatial', torch.from_numpy(power_filters(seeds)), persistent=False)
            self.project = nn.Conv2d(cin * (meta['power_generated_filters'] + 1), cout, 1, bias=False)
        elif self.variant == 'dw8' and index:
            self.depthwise = nn.Conv2d(cin, cin, 3, stride, padding=dilation, dilation=dilation, groups=cin, bias=False)
            self.project = nn.Conv2d(cin, cout, 1, bias=False)
        else:
            self.conv = nn.Conv2d(cin, cout, 3, stride, padding=dilation, dilation=dilation, bias=False)
        self.norm = nn.GroupNorm(self.groups, cout, eps=self.epsilon)

    def weight(self, value):
        return fake_quant(value, self.bits) if self.quantized else value

    def forward(self, x):
        if self.variant == 'power8':
            x = F.conv2d(x, self.spatial, stride=self.stride, padding=self.dilation, dilation=self.dilation, groups=self.cin)
            x = F.conv2d(x, self.weight(self.project.weight))
        elif hasattr(self, 'depthwise'):
            x = F.conv2d(x, self.weight(self.depthwise.weight), stride=self.stride, padding=self.dilation, dilation=self.dilation, groups=self.cin)
            x = F.conv2d(x, self.weight(self.project.weight))
        else:
            x = F.conv2d(x, self.weight(self.conv.weight), stride=self.stride, padding=self.dilation, dilation=self.dilation)
        weight = half_round(self.norm.weight) if self.quantized else self.norm.weight
        bias = half_round(self.norm.bias) if self.quantized else self.norm.bias
        return F.silu(F.group_norm(x, self.groups, weight, bias, self.epsilon))


class Tiny5kNetwork(nn.Module):
    architecture = 'tiny5k-fpn-v1'

    def __init__(self, variant='dw8', seed=20270101, metadata=None):
        super().__init__()
        self.metadata = dict(metadata or default_metadata(variant, seed))
        self.variant, self.seed = self.metadata['variant'], self.metadata['training_seed']
        self.bits, self.quantized = self.metadata['bits'], False
        self.blocks = nn.ModuleList([TinyBlock(*spec, i, self.metadata, self.seed) for i, spec in enumerate(block_specs(self.metadata))])
        _, _, c, d, _, f, p, h = self.metadata['channels']
        self.lateral8 = nn.Conv2d(c, p, 1)
        self.lateral16 = nn.Conv2d(d, p, 1)
        self.lateral32 = nn.Conv2d(f, p, 1)
        self.head1 = nn.Conv2d(p, h, 1)
        self.head2 = nn.Conv2d(h, 5, 1)
        nn.init.constant_(self.head2.bias, 0)
        with torch.no_grad():
            self.head2.bias[0] = -2.19

    def set_quantized(self, enabled=True):
        self.quantized = bool(enabled)
        for block in self.blocks:
            block.quantized = bool(enabled)

    def linear(self, layer, x):
        weight = fake_quant(layer.weight, self.bits) if self.quantized else layer.weight
        bias = half_round(layer.bias) if self.quantized else layer.bias
        return F.conv2d(x, weight, bias)

    def forward(self, x):
        x = self.blocks[1](self.blocks[0](x))
        x8 = self.blocks[2](x)
        x16 = self.blocks[3](x8)
        x32 = self.blocks[5](self.blocks[4](x16))
        p16 = self.linear(self.lateral16, x16) + F.interpolate(self.linear(self.lateral32, x32), size=x16.shape[-2:], mode='nearest')
        p16 = self.blocks[6](p16)
        p8 = self.linear(self.lateral8, x8) + F.interpolate(p16, size=x8.shape[-2:], mode='nearest')
        return self.linear(self.head2, F.silu(self.linear(self.head1, self.blocks[7](p8))))

    def regenerate(self):
        if self.variant == 'power8':
            for block in self.blocks:
                block.spatial.copy_(torch.from_numpy(power_filters(block.seeds.cpu().numpy(), self.metadata['power_first_exponent'], self.metadata['kernel_norm_epsilon'])))


def load_training_model(path):
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if payload.get('architecture') != Tiny5kNetwork.architecture:
        raise ValueError('Unexpected training checkpoint')
    model = Tiny5kNetwork(metadata=payload['metadata'])
    model.load_state_dict(payload['state_dict'])
    model.regenerate()
    model.set_quantized(True)
    model.eval()
    return model, payload
