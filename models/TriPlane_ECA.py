import math
import torch
from torch import nn


class TriPlaneECA(nn.Module):
    # Mở rộng eca_layer gốc sang 3 mặt phẳng trực giao (xy, xz, yz)
    def __init__(self, channel, k_size=None, gamma=2, b=1):
        super(TriPlaneECA, self).__init__()
        if k_size is None:
            t = int(abs((math.log2(channel) + b) / gamma))
            k_size = t if t % 2 else t + 1
            k_size = max(k_size, 3)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(3, 3, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, xy, xz, yz):
        # squeeze từng mặt phẳng giống eca_layer: (B, C, 1, 1) -> (B, 1, C)
        y_xy = self.avg_pool(xy).squeeze(-1).transpose(-1, -2)
        y_xz = self.avg_pool(xz).squeeze(-1).transpose(-1, -2)
        y_yz = self.avg_pool(yz).squeeze(-1).transpose(-1, -2)

        # ghép 3 mặt phẳng thành (B, 3, C) rồi qua Conv1d(3 -> 3, k)
        y = torch.cat((y_xy, y_xz, y_yz), dim=1)
        y = self.conv(y)
        y = self.sigmoid(y)

        # tách lại trọng số kênh (B, C, 1, 1) cho từng mặt phẳng
        w_xy = y[:, 0:1, :].transpose(-1, -2).unsqueeze(-1)
        w_xz = y[:, 1:2, :].transpose(-1, -2).unsqueeze(-1)
        w_yz = y[:, 2:3, :].transpose(-1, -2).unsqueeze(-1)

        return xy * w_xy.expand_as(xy), xz * w_xz.expand_as(xz), yz * w_yz.expand_as(yz)
