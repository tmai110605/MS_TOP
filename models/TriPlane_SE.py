import torch
import torch.nn
import torch.nn.functional as F


class SE(torch.nn.Module):
    def __init__(self, channels, reduction_ratio=16):
        super().__init__()
        mid = max(channels // reduction_ratio, 4)
        self.fc1 = torch.nn.Linear(channels, mid)
        self.fc2 = torch.nn.Linear(mid, channels)

    def forward(self, x):
        b, c, _, _ = x.size()
        s = F.adaptive_avg_pool2d(x, 1).view(b, c)
        s = F.relu(self.fc1(s), inplace=True)
        s = torch.sigmoid(self.fc2(s))
        return x * s.view(b, c, 1, 1)


class TriPlaneSE(torch.nn.Module):
    # SE chéo cho 3 mặt phẳng trực giao
    # squeeze từng mặt phẳng, ghép lại qua MLP chung rồi tạo trọng số riêng trước khi fusion
    def __init__(self, channels, reduction_ratio=32):
        super().__init__()
        mid = max(channels // reduction_ratio, 4)
        self.fc1 = torch.nn.Linear(channels * 3, mid)
        self.fc2 = torch.nn.Linear(mid, channels * 3)

    def forward(self, xy, xz, yz):
        b, c, _, _ = xy.size()
        s_xy = F.adaptive_avg_pool2d(xy, 1).view(b, c)
        s_xz = F.adaptive_avg_pool2d(xz, 1).view(b, c)
        s_yz = F.adaptive_avg_pool2d(yz, 1).view(b, c)
        s = torch.cat([s_xy, s_xz, s_yz], dim=1)
        w = torch.sigmoid(self.fc2(F.relu(self.fc1(s), inplace=True)))
        w_xy, w_xz, w_yz = w.chunk(3, dim=1)
        return (
            xy * w_xy.view(b, c, 1, 1),
            xz * w_xz.view(b, c, 1, 1),
            yz * w_yz.view(b, c, 1, 1),
        )
