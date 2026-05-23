import torch
import torch.nn as nn
import torch.nn.functional as F
from .modules import MetaFormer, LayerNorm


def get_mkformer(channels, kernel_sizes, groups, dropout, drop_path, layer_scale, res_scale, mlp_ratio=4):
    token_mixer = MultiKernelGroupConv3d(channels, channels, kernel_sizes, groups=groups)
    return MetaFormer(channels, token_mixer, mlp_ratio, dropout, drop_path, layer_scale, res_scale)


def get_geformer(channels, num_heads, dropout, drop_path, layer_scale, res_scale):
    token_mixer = GatedEfficientMultiHeadSelfAttention(channels, num_heads)
    return MetaFormer(channels, token_mixer, 4, dropout, drop_path, layer_scale, res_scale)


class CatFusion(nn.Module):
    def __init__(self, channels, kernel_size=(3, 3, 3), stride=1):
        super().__init__()
        self.k_size = to_3d_tuple(kernel_size)
        self.stride = to_3d_tuple(stride)
        padding = get_padding_3d(self.k_size, self.stride, mode='conv')
        self.fusion = nn.Sequential(
            nn.Conv3d(
                in_channels=channels * 2,
                out_channels=channels,
                kernel_size=self.k_size,
                stride=self.stride,
                padding=padding,
                bias=True
            ),
            LayerNorm(channels),
            nn.GELU()
        )

    def forward(self, x, skip):
        x = torch.cat([x, skip], dim=1)
        x = self.fusion(x)
        return x


class Upsample(nn.Module):
    def __init__(self, in_channels, out_channels, stride=2, kernel_size=None):
        super().__init__()
        self.stride = to_3d_tuple(stride)
        if kernel_size is None:
            self.k_size = get_auto_kernel_size(self.stride, mode='up')
        else:
            self.k_size = to_3d_tuple(kernel_size)
        padding, out_padding = get_padding_3d(self.k_size, self.stride, mode='transposed')
        # print(f"HeteroUpsample: Stride={self.stride} -> Auto Kernel={self.k_size}")
        self.up_conv = nn.ConvTranspose3d(
            in_channels,
            in_channels,
            kernel_size=self.k_size,
            stride=self.stride,
            padding=padding,
            output_padding=out_padding,
            groups=in_channels,
            bias=False
        )
        self.norm = nn.InstanceNorm3d(in_channels)
        self.act = nn.GELU()
        self.channel_conv = nn.Conv3d(
            in_channels,
            out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=True
        )

    def forward(self, x):
        x = self.up_conv(x)
        x = self.norm(x)
        x = self.act(x)
        x = self.channel_conv(x)
        return x


class Downsample(nn.Module):
    def __init__(self, in_channels, out_channels, stride=2, kernel_size=None):
        super().__init__()
        self.stride = to_3d_tuple(stride)
        if kernel_size is None:
            self.k_size = get_auto_kernel_size(self.stride, mode='down')
        else:
            self.k_size = to_3d_tuple(kernel_size)
        padding = get_padding_3d(self.k_size, self.stride)
        # print(f"HeteroDownsample: Stride={self.stride} -> Auto Kernel={self.k_size}")
        self.conv = nn.Conv3d(
            in_channels,
            out_channels,
            kernel_size=self.k_size,
            stride=self.stride,
            padding=padding
        )
        self.norm = LayerNorm(in_channels)

    def forward(self, x):
        x = self.norm(x)
        x = self.conv(x)
        return x


class MultiKernelGroupConv3d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_sizes=[1, 3, 5], groups=1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.groups = groups
        self.deploy = False
        self.act = nn.GELU()
        self.norm = nn.InstanceNorm3d(out_channels)

        self.kernel_sizes = []
        for k in kernel_sizes:
            if isinstance(k, int):
                self.kernel_sizes.append((k, k, k))
            else:
                self.kernel_sizes.append(k)

        max_d = max(k[0] for k in self.kernel_sizes)
        max_h = max(k[1] for k in self.kernel_sizes)
        max_w = max(k[2] for k in self.kernel_sizes)
        self.max_k = (max_d, max_h, max_w)

        self.branches = nn.ModuleList()
        for k in self.kernel_sizes:
            pad = (k[0] // 2, k[1] // 2, k[2] // 2)
            self.branches.append(
                nn.Conv3d(
                    in_channels,
                    out_channels,
                    kernel_size=k,
                    stride=1,
                    padding=pad,
                    groups=groups,
                    bias=True
                )
            )
        self.register_buffer(
            'fused_weight',
            torch.zeros(out_channels, in_channels // groups, *self.max_k),
            persistent=False
        )
        self.register_buffer('fused_bias', torch.zeros(out_channels), persistent=False)
        self.is_fused_valid = False
        self.fused_conv = None

    def forward(self, x):
        if self.deploy:
            return self.act(self.norm(self.fused_conv(x)))
        if self.training:
            self.is_fused_valid = False
            out = 0
            for branch in self.branches:
                out += branch(x)
            return self.act(self.norm(out))
        else:
            if not self.is_fused_valid:
                self._update_fused_buffer()
            padding = (self.max_k[0] // 2, self.max_k[1] // 2, self.max_k[2] // 2)
            return self.act(self.norm(F.conv3d(
                x,
                self.fused_weight,
                self.fused_bias,
                stride=1,
                padding=padding,
                groups=self.groups
            )))

    def _update_fused_buffer(self):
        total_kernel = torch.zeros_like(self.fused_weight)
        total_bias = torch.zeros_like(self.fused_bias)
        max_d, max_h, max_w = self.max_k
        for branch in self.branches:
            w = branch.weight
            b = branch.bias
            k_d, k_h, k_w = branch.kernel_size
            pd = (max_d - k_d) // 2
            ph = (max_h - k_h) // 2
            pw = (max_w - k_w) // 2
            pad_config = (pw, pw, ph, ph, pd, pd)
            w_padded = F.pad(w, pad_config)
            total_kernel += w_padded
            total_bias += b
        self.fused_weight.copy_(total_kernel)
        self.fused_bias.copy_(total_bias)
        self.is_fused_valid = True

    def switch_to_deploy(self):
        if self.deploy:
            return
        self._update_fused_buffer()
        kernel = self.fused_weight
        bias = self.fused_bias
        padding = (self.max_k[0] // 2, self.max_k[1] // 2, self.max_k[2] // 2)
        self.fused_conv = nn.Conv3d(
            self.in_channels,
            self.out_channels,
            kernel_size=self.max_k,
            stride=1,
            padding=padding,
            groups=self.groups,
            bias=True
        )
        self.fused_conv.weight.data = kernel
        self.fused_conv.bias.data = bias
        device = self.branches[0].weight.device
        self.fused_conv.to(device)
        del self.branches
        del self.fused_weight
        del self.fused_bias
        self.deploy = True


class GatedEfficientMultiHeadSelfAttention(nn.Module):
    def __init__(self, channels, num_heads=1):
        super().__init__()
        self.in_channels = channels
        self.key_channels = channels
        self.head_count = num_heads
        self.value_channels = channels
        self.keys = nn.Conv3d(self.in_channels, self.key_channels, 1)
        self.queries = nn.Conv3d(self.in_channels, self.key_channels, 1)
        self.values = nn.Conv3d(self.in_channels, self.value_channels, 1)
        self.reprojection = nn.Conv3d(self.value_channels, self.in_channels, 1)
        self.gates = nn.Conv3d(self.in_channels, self.value_channels, 1)


    def forward(self, input_):
        n, _, h, w, d = input_.size()
        keys = self.keys(input_).reshape((n, self.key_channels, h * w * d))
        queries = self.queries(input_).reshape(n, self.key_channels, h * w * d)
        values = self.values(input_).reshape((n, self.value_channels, h * w * d))
        # gate_signals shape: [B, C, H, W, D]
        gate_signals = self.gates(input_)
        head_key_channels = self.key_channels // self.head_count
        head_value_channels = self.value_channels // self.head_count
        attended_values = []
        for i in range(self.head_count):
            key = torch.softmax(keys[:, i * head_key_channels: (i + 1) * head_key_channels, :], dim=2)
            query = torch.softmax(queries[:, i * head_key_channels: (i + 1) * head_key_channels, :], dim=1)
            value = values[:, i * head_value_channels: (i + 1) * head_value_channels, :]
            context = key @ value.transpose(1, 2)  # dk*dv
            attended_value = (context.transpose(1, 2) @ query).reshape(n, head_value_channels, h, w, d)  # n*dv
            gate_head = gate_signals[:, i * head_value_channels: (i + 1) * head_value_channels, :, :, :]
            attended_value = attended_value * torch.sigmoid(gate_head)
            attended_values.append(attended_value)
        aggregated_values = torch.cat(attended_values, dim=1)
        attention = self.reprojection(aggregated_values)
        return attention


def to_3d_tuple(val):
    return (val, val, val) if isinstance(val, int) else val


def get_auto_kernel_size(stride, mode='down'):
    s_tuple = to_3d_tuple(stride)
    k_list = []

    for s in s_tuple:
        if mode == 'down':
            k = 3 if s <= 2 else s
            k_list.append(k)

        elif mode == 'up':
            k = 1 if s == 1 else 2 * s
            k_list.append(k)

    return tuple(k_list)


def get_padding_3d(kernel_size, stride, mode='conv'):
    k = to_3d_tuple(kernel_size)
    s = to_3d_tuple(stride)

    if mode == 'conv':
        return k[0] // 2, k[1] // 2, k[2] // 2

    elif mode == 'transposed':
        pads = []
        output_pads = []
        for k, s in zip(k, s):
            diff = k - s
            p = (diff + 1) // 2 if diff >= 0 else 0
            op = 2 * p - diff
            pads.append(p)
            output_pads.append(op)
        return tuple(pads), tuple(output_pads)