import torch
import math
import torch.nn as nn
import torch.nn.functional as F


class BasicConv(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1, groups=1, relu=True, bn=True, bias=False):
        super(BasicConv, self).__init__()
        self.out_channels = out_planes
        self.conv = nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        self.bn = nn.BatchNorm2d(out_planes, eps=1e-5, momentum=0.01, affine=True) if bn else None
        self.relu = nn.ReLU() if relu else None

    def forward(self, x):
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.relu is not None:
            x = self.relu(x)
        return x


class Flatten(nn.Module):
    def forward(self, x):
        return x.view(x.size(0), -1)


class TriPlaneChannelGate(nn.Module):
    # Mở rộng ChannelGate của CBAM sang 3 mặt phẳng (xy, xz, yz):
    # giữ đúng cấu trúc mlp dùng chung cho avg + max, chỉ ghép 3 plane thành 3*gate_channels
    def __init__(self, gate_channels, reduction_ratio=32, pool_types=['avg', 'max']):
        super(TriPlaneChannelGate, self).__init__()
        self.gate_channels = gate_channels
        mid_channels = max(gate_channels // reduction_ratio, 4)
        self.mlp = nn.Sequential(
            Flatten(),
            nn.Linear(gate_channels * 3, mid_channels),
            nn.ReLU(),
            nn.Linear(mid_channels, gate_channels * 3),
        )
        self.pool_types = pool_types

    def _pool(self, x, pool_type):
        if pool_type == 'avg':
            return F.avg_pool2d(x, (x.size(2), x.size(3)), stride=(x.size(2), x.size(3)))
        elif pool_type == 'max':
            return F.max_pool2d(x, (x.size(2), x.size(3)), stride=(x.size(2), x.size(3)))
        elif pool_type == 'lp':
            return F.lp_pool2d(x, 2, (x.size(2), x.size(3)), stride=(x.size(2), x.size(3)))
        elif pool_type == 'lse':
            return logsumexp_2d(x)
        raise ValueError("Unsupported pool_type '{}'".format(pool_type))

    def forward(self, xy, xz, yz):
        channel_att_sum = None
        for pool_type in self.pool_types:
            p_xy = self._pool(xy, pool_type)
            p_xz = self._pool(xz, pool_type)
            p_yz = self._pool(yz, pool_type)
            pooled = torch.cat((p_xy, p_xz, p_yz), dim=1)
            channel_att_raw = self.mlp(pooled)

            if channel_att_sum is None:
                channel_att_sum = channel_att_raw
            else:
                channel_att_sum = channel_att_sum + channel_att_raw

        scale = torch.sigmoid(channel_att_sum)
        scale_xy, scale_xz, scale_yz = scale.chunk(3, dim=1)
        scale_xy = scale_xy.unsqueeze(2).unsqueeze(3).expand_as(xy)
        scale_xz = scale_xz.unsqueeze(2).unsqueeze(3).expand_as(xz)
        scale_yz = scale_yz.unsqueeze(2).unsqueeze(3).expand_as(yz)
        return xy * scale_xy, xz * scale_xz, yz * scale_yz


def logsumexp_2d(tensor):
    tensor_flatten = tensor.view(tensor.size(0), tensor.size(1), -1)
    s, _ = torch.max(tensor_flatten, dim=2, keepdim=True)
    outputs = s + (tensor_flatten - s).exp().sum(dim=2, keepdim=True).log()
    return outputs


class ChannelPool(nn.Module):
    def forward(self, x):
        return torch.cat((torch.max(x, 1)[0].unsqueeze(1), torch.mean(x, 1).unsqueeze(1)), dim=1)


class TriPlaneSpatialGate(nn.Module):
    # Mở rộng SpatialGate của CBAM sang 3 mặt phẳng:
    # nén kênh [max, avg] của từng plane -> ghép 6 kênh qua Conv 7x7 -> 3 bản đồ không gian
    def __init__(self):
        super(TriPlaneSpatialGate, self).__init__()
        kernel_size = 7
        self.compress = ChannelPool()
        self.spatial = BasicConv(6, 3, kernel_size, stride=1, padding=(kernel_size - 1) // 2, relu=False)

    def forward(self, xy, xz, yz):
        xy_compress = self.compress(xy)
        xz_compress = self.compress(xz)
        yz_compress = self.compress(yz)
        x_compress = torch.cat((xy_compress, xz_compress, yz_compress), dim=1)
        x_out = self.spatial(x_compress)
        scale = torch.sigmoid(x_out)
        scale_xy = scale[:, 0:1, :, :]
        scale_xz = scale[:, 1:2, :, :]
        scale_yz = scale[:, 2:3, :, :]
        return xy * scale_xy, xz * scale_xz, yz * scale_yz


class TriPlaneCBAM(nn.Module):
    def __init__(self, gate_channels, reduction_ratio=32, pool_types=['avg', 'max'], no_spatial=False):
        super(TriPlaneCBAM, self).__init__()
        self.ChannelGate = TriPlaneChannelGate(gate_channels, reduction_ratio, pool_types)
        self.no_spatial = no_spatial
        if not no_spatial:
            self.SpatialGate = TriPlaneSpatialGate()

    def forward(self, xy, xz, yz):
        xy, xz, yz = self.ChannelGate(xy, xz, yz)
        if not self.no_spatial:
            xy, xz, yz = self.SpatialGate(xy, xz, yz)
        return xy, xz, yz
