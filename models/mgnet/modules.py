import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import DropPath


class LayerNorm(nn.Module):
    def __init__(self, num_channels, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps
        self.num_channels = num_channels

    def forward(self, x):
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[:, None, None, None] * x + self.bias[:, None, None, None]
        return x


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features, out_features, dropout=0.):
        super().__init__()

        self.fc1 = nn.Conv3d(in_features, hidden_features, 1)
        self.act = nn.GELU()
        self.fc2 = nn.Conv3d(hidden_features, out_features, 1)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Scale(nn.Module):
    def __init__(self, channels, init_value=1.0, trainable=True):
        super().__init__()
        self.scale = nn.Parameter(init_value * torch.ones(channels), requires_grad=trainable)

    def forward(self, x):
        return x * self.scale.view(1, -1, 1, 1, 1)


class MetaFormer(nn.Module):
    def __init__(self, channels, token_mixer=None, mlp_ratio=4., dropout=0., drop_path=0., layer_scale=None,
                 res_scale=None):
        super().__init__()

        self.channels = channels
        self.norm1 = LayerNorm(channels)
        self.token_mixer = token_mixer
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = LayerNorm(channels)
        mlp_hidden_dim = int(channels * mlp_ratio)
        self.mlp = Mlp(in_features=channels, hidden_features=mlp_hidden_dim, out_features=channels, dropout=dropout)

        self.layer_scale1 = Scale(channels, layer_scale) \
            if layer_scale else nn.Identity()
        self.res_scale1 = Scale(channels, res_scale) \
            if res_scale else nn.Identity()
        self.layer_scale2 = Scale(channels, init_value=layer_scale) \
            if layer_scale else nn.Identity()
        self.res_scale2 = Scale(channels, init_value=res_scale) \
            if res_scale else nn.Identity()

    def forward(self, x):
        x = self.res_scale1(x) + self.layer_scale1(self.drop_path(self.token_mixer(self.norm1(x))))
        x = self.res_scale2(x) + self.layer_scale2(self.drop_path(self.mlp(self.norm2(x))))
        return x