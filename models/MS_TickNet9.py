import torch
import torch.nn
import torch.nn.init
import torch.nn.functional as F
from .common import conv1x1_block, conv3x3_block, Classifier, conv1x1_group_block
from .SE_Attention import SE


class ConvPlane(torch.nn.Module):
    def __init__(self, in_channels, stride=1, Temporal=True, horizontal=True, use_ms=True):
        super().__init__()
        self.Temporal = Temporal
        self.horizontal = horizontal
        if self.Temporal is False:
            # xy plane: DW 3x3 (+ DW 5x5), stride s
            self.dw3 = torch.nn.Conv2d(in_channels, in_channels, 3, stride, 1,
                                       groups=in_channels, bias=False)
            if use_ms:
                self.dw5 = torch.nn.Conv2d(in_channels, in_channels, 5, stride, 2,
                                           groups=in_channels, bias=False)
            else:
                self.dw5 = None
        else:
            # xz (horizontal, along w) or yz (along h): depthwise Conv1d k=3 (+ k=5), one kernel per channel
            self.dw3 = torch.nn.Conv1d(in_channels, in_channels, 3, 1, 1,
                                       groups=in_channels, bias=False)
            if use_ms:
                self.dw5 = torch.nn.Conv1d(in_channels, in_channels, 5, 1, 2,
                                           groups=in_channels, bias=False)
            else:
                self.dw5 = None
            if stride > 1:
                self.pool = torch.nn.AvgPool2d(stride, stride, ceil_mode=True)
            else:
                self.pool = torch.nn.Identity()
        self.bn = torch.nn.BatchNorm2d(in_channels)

    def _dw(self, x):
        out = self.dw3(x)
        if self.dw5 is not None:
            out = out + self.dw5(x)
        return out

    def forward(self, x):
        if self.Temporal is False:
            x = self._dw(x)
        else:
            b, c, h, w = x.size()
            if self.horizontal:
                t = x.permute(0, 2, 1, 3).contiguous().view(b * h, c, w)
                x = self._dw(t).view(b, h, c, w).permute(0, 2, 1, 3).contiguous()
            else:
                t = x.permute(0, 3, 1, 2).contiguous().view(b * w, c, h)
                x = self._dw(t).view(b, w, c, h).permute(0, 2, 3, 1).contiguous()
            x = self.pool(x)
        x = self.bn(x)
        return F.relu(x, inplace=True)


class MS3P(torch.nn.Module):
    def __init__(self, in_channels, stride=1, group_threshold=192, operator='top',
                 use_ms_1d=True, use_ms_2d=True, use_add_fusion=True):
        super().__init__()
        self.stride = stride
        self.operator = operator
        self.use_add_fusion = use_add_fusion
        # Pw_in: same grouping rule as NetTOP's pw1 (shared by the three planes)
        groups_pw1 = 2 if (group_threshold > 0 and in_channels >= group_threshold and in_channels % 2 == 0) else 1
        self.pw_in = conv1x1_group_block(in_channels=in_channels, out_channels=in_channels,
                                         groups=groups_pw1, use_bn=False, activation=None)
        if operator in ('top', 'xy'):
            self.spatial = ConvPlane(in_channels, stride=stride, Temporal=False, use_ms=use_ms_2d)
        if operator in ('top', 'xz'):
            self.xz = ConvPlane(in_channels, stride=stride, Temporal=True, horizontal=True,
                                use_ms=use_ms_1d)
        if operator in ('top', 'yz'):
            self.yz = ConvPlane(in_channels, stride=stride, Temporal=True, horizontal=False,
                                use_ms=use_ms_1d)
        if operator == 'top' and use_add_fusion:
            self.alpha = torch.nn.Parameter(torch.full((1, in_channels, 1, 1), 0.5))
            self.beta = torch.nn.Parameter(torch.full((1, in_channels, 1, 1), 0.5))
            self.bn_fusion = torch.nn.BatchNorm2d(in_channels)

    def forward(self, x):
        x = self.pw_in(x)
        if self.operator == 'xy':
            return self.spatial(x)
        if self.operator == 'xz':
            return self.xz(x)
        if self.operator == 'yz':
            return self.yz(x)
        xy = self.spatial(x)
        xz = self.xz(x)
        yz = self.yz(x)
        if self.use_add_fusion:
            arg = self.bn_fusion(self.alpha * xz + self.beta * yz)
        else:
            arg = xz * yz
        return xy * torch.sigmoid(arg)


class MSTOP_Block(torch.nn.Module):
    """
    TOP block using MS3P, aligned with NetTOP.TOP_Block (same SE, residual, and grouping policy;
    no DropPath and no shortcut_SE for a fair algorithmic comparison).
    """
    def __init__(self, in_channels, out_channels, stride, groups=2,
                 group_threshold=192, group_count=2, group_pw2=False, **op):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.MS3P = MS3P(in_channels, stride=stride, group_threshold=group_threshold, **op)
        # PwOut: same grouping rule as NetTOP.TOP_Block
        if group_pw2 and group_threshold > 0 and in_channels >= group_threshold and in_channels % group_count == 0 and out_channels % group_count == 0:
            groups_pw2 = group_count
        else:
            groups_pw2 = groups
        self.pw2 = conv1x1_group_block(in_channels=in_channels, out_channels=out_channels, groups=groups_pw2)
        self.SE = SE(out_channels, 16)
        if stride == 2 or self.in_channels != self.out_channels:
            self.pointRes = conv1x1_group_block(in_channels=in_channels, out_channels=out_channels,
                                                stride=stride, groups=groups)

    def forward(self, x):
        residual = x
        x = self.MS3P(x)
        x = self.pw2(x)
        x = self.SE(x)
        if self.stride == 1 and self.in_channels == self.out_channels:
            x = x + residual
        else:
            residual = self.pointRes(residual)
            x = x + residual
        return x


class MSTickNet(torch.nn.Module):
    def __init__(self,
                 num_classes,
                 init_conv_channels,
                 init_conv_stride,
                 channels,
                 strides,
                 in_channels=3,
                 in_size=(224, 224),
                 use_data_batchnorm=True,
                 groups=2,
                 group_threshold=192,
                 group_count=2,
                 group_pw2=False,
                 **op):
        super().__init__()
        self.use_data_batchnorm = use_data_batchnorm
        self.in_size = in_size

        self.backbone = torch.nn.Sequential()

        # data batchnorm (enabled by default, matching NetTOP)
        if self.use_data_batchnorm:
            self.backbone.add_module("data_bn", torch.nn.BatchNorm2d(num_features=in_channels))

        # init conv
        self.backbone.add_module("init_conv", conv3x3_block(in_channels=in_channels, out_channels=init_conv_channels, stride=init_conv_stride))

        # stages
        in_channels = init_conv_channels
        for stage_id, stage_channels in enumerate(channels):
            stage = torch.nn.Sequential()
            for unit_id, unit_channels in enumerate(stage_channels):
                stride = strides[stage_id] if unit_id == 0 else 1
                stage.add_module(
                    "unit{}".format(unit_id + 1),
                    MSTOP_Block(
                        in_channels=in_channels,
                        out_channels=unit_channels,
                        stride=stride,
                        groups=groups,
                        group_threshold=group_threshold,
                        group_count=group_count,
                        group_pw2=group_pw2,
                        **op,
                    ),
                )
                in_channels = unit_channels
            self.backbone.add_module("stage{}".format(stage_id + 1), stage)
        self.final_conv_channels = 1024
        self.backbone.add_module("final_conv", conv1x1_block(in_channels=in_channels, out_channels=self.final_conv_channels, activation="relu"))
        self.backbone.add_module("global_pool", torch.nn.AdaptiveAvgPool2d(output_size=1))
        in_channels = self.final_conv_channels

        # classifier (no dropout, matching NetTOP)
        self.classifier = Classifier(in_channels=in_channels, num_classes=num_classes)

        self.init_params()

    def init_params(self):
        # backbone
        for name, module in self.backbone.named_modules():
            if isinstance(module, (torch.nn.Conv1d, torch.nn.Conv2d)):
                torch.nn.init.kaiming_uniform_(module.weight)
                if module.bias is not None:
                    torch.nn.init.constant_(module.bias, 0)
            elif isinstance(module, torch.nn.Linear):
                module.weight.data.normal_(0, 0.01)
                module.bias.data.zero_()
            elif isinstance(module, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
                module.weight.data.fill_(1)
                module.bias.data.zero_()
        # classifier
        self.classifier.init_params()

    def forward(self, x):
        x = self.backbone(x)
        x = self.classifier(x)
        return x


def build_MSTickNet(num_classes, cifar=False, groups=2,
                    group_threshold=192, group_count=2, group_pw2=False, **kwargs):
    init_conv_channels = 32
    # Same macro-backbone (channels and strides) as build_NetTOP for fair algorithmic comparison
    channels = [[64], [64, 128, 128], [256, 256, 256], [512, 512, 512], [512]]

    if cifar:
        in_size = (32, 32)
        init_conv_stride = 1
        strides = [1, 1, 2, 2, 2]
    else:
        in_size = (224, 224)
        init_conv_stride = 2
        strides = [1, 2, 2, 2, 2]

    return MSTickNet(num_classes=num_classes,
                     init_conv_channels=init_conv_channels,
                     init_conv_stride=init_conv_stride,
                     channels=channels,
                     strides=strides,
                     in_size=in_size,
                     groups=groups,
                     group_threshold=group_threshold,
                     group_count=group_count,
                     group_pw2=group_pw2,
                     **kwargs)


# Ablation variants for MS3P
VARIANTS = {
    'xy':      dict(operator='xy'),
    'xz':      dict(operator='xz'),
    'yz':      dict(operator='yz'),
    'sk_add':  dict(operator='top', use_ms_1d=False, use_ms_2d=False),
    'ms_mult': dict(operator='top', use_add_fusion=False),
    'full':    dict(operator='top'),
}
