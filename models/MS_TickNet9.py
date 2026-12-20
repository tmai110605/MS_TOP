import torch
import torch.nn
import torch.nn.init
import torch.nn.functional as F
from .common import conv1x1_block, conv3x3_block, conv3x3_dw_block, conv1x1_group_block
from .TriPlane_SE import SE, TriPlaneSE
from .TriPlane_ECA import TriPlaneECA
from .TriPlane_CBAM import TriPlaneCBAM
from .eca_module import eca_layer
from .cbam import CBAM


def _build_single_attn(attn_type, channels, reduction_ratio):
    if attn_type == 'se':
        return SE(channels, reduction_ratio=reduction_ratio)
    if attn_type == 'eca':
        return eca_layer(channels)
    if attn_type == 'cbam':
        return CBAM(channels, reduction_ratio=min(reduction_ratio, max(channels // 4, 1)))
    raise ValueError("Unsupported attn_type '{}'".format(attn_type))


def _build_triplane_attn(attn_type, channels, reduction_ratio):
    if attn_type == 'se':
        return TriPlaneSE(channels, reduction_ratio=reduction_ratio)
    if attn_type == 'eca':
        return TriPlaneECA(channels)
    if attn_type == 'cbam':
        return TriPlaneCBAM(channels, reduction_ratio=reduction_ratio)
    raise ValueError("Unsupported attn_type '{}'".format(attn_type))


class DropPath(torch.nn.Module):
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = keep + torch.rand(shape, dtype=x.dtype, device=x.device)
        return x.div(keep) * mask.floor_()


class Classifier(torch.nn.Module):
    def __init__(self, in_channels, num_classes, dropout=0.0):
        super().__init__()
        if dropout > 0:
            self.dropout = torch.nn.Dropout(p=dropout)
        else:
            self.dropout = None
        self.fc = torch.nn.Linear(in_channels, num_classes)

    def init_params(self):
        self.fc.weight.data.normal_(0, 0.01)
        self.fc.bias.data.zero_()

    def forward(self, x):
        x = torch.flatten(x, 1)
        if self.dropout is not None:
            x = self.dropout(x)
        x = self.fc(x)
        return x


class ConvPlane(torch.nn.Module):
    def __init__(self, in_channels, stride=1, Temporal=True, horizontal=True,
                 use_se=False, se_reduction=32, attn_type='se'):
        super().__init__()
        self.Temporal = Temporal
        self.horizontal = horizontal
        if self.Temporal is False:
            # mp xy: DW 3x3
            self.dw3 = torch.nn.Conv2d(in_channels, in_channels, 3, stride, 1, groups=in_channels, bias=False)
        else:
            # mp xz hoặc yz: DW Conv1d k=3 theo từng kênh
            self.dw3 = torch.nn.Conv1d(in_channels, in_channels, 3, 1, 1, groups=in_channels, bias=False)
            if stride > 1:
                self.pool = torch.nn.AvgPool2d(stride, stride, ceil_mode=True)
            else:
                self.pool = torch.nn.Identity()
        self.bn = torch.nn.BatchNorm2d(in_channels)
        self.se = _build_single_attn(attn_type, in_channels, se_reduction) if use_se else torch.nn.Identity()

    def forward(self, x):
        if self.Temporal is False:
            x = self.dw3(x)
        else:
            b, c, h, w = x.size()
            if self.horizontal:
                t = x.permute(0, 2, 1, 3).contiguous().view(b * h, c, w)
                x = self.dw3(t).view(b, h, c, w).permute(0, 2, 1, 3).contiguous()
            else:
                t = x.permute(0, 3, 1, 2).contiguous().view(b * w, c, h)
                x = self.dw3(t).view(b, w, c, h).permute(0, 2, 3, 1).contiguous()
            x = self.pool(x)
        x = self.bn(x)
        x = F.relu(x, inplace=True)
        return self.se(x)


class NetTOPTemporalPlanes(torch.nn.Module):
    # mặt phẳng xz, yz kiểu NetTOP gốc: DW Conv2d 3x3 cố định size + bottleneck 1/16 khi stride=2
    def __init__(self, in_channels, stride=1, in_size=(224, 224),
                 use_se=False, se_reduction=32, attn_type='se'):
        super().__init__()
        self.in_size = in_size
        self.stride = stride
        if in_size == (32, 32):
            self.ConvPlane_32 = conv3x3_dw_block(channels=32, stride=1)
            self.ConvPlane_16 = conv3x3_dw_block(channels=16, stride=1)
            self.ConvPlane_8 = conv3x3_dw_block(channels=8, stride=1)
        if in_size == (224, 224):
            self.ConvPlane_112 = conv3x3_dw_block(channels=112, stride=1)
            self.ConvPlane_56 = conv3x3_dw_block(channels=56, stride=1)
            self.ConvPlane_28 = conv3x3_dw_block(channels=28, stride=1)
            self.ConvPlane_14 = conv3x3_dw_block(channels=14, stride=1)
        if stride == 2:
            mid = in_channels // 16
            self.pw_temporal = torch.nn.Sequential(
                conv1x1_block(in_channels=in_channels, out_channels=mid),
                conv3x3_dw_block(channels=mid, stride=stride),
                conv1x1_block(in_channels=mid, out_channels=in_channels),
            )
        self.se_xz = _build_single_attn(attn_type, in_channels, se_reduction) if use_se else torch.nn.Identity()
        self.se_yz = _build_single_attn(attn_type, in_channels, se_reduction) if use_se else torch.nn.Identity()

    def forward(self, x):
        _, _, h, w = x.size()
        xz = torch.transpose(x, 1, 2)
        yz = torch.transpose(x, 1, 3)

        if self.in_size == (32, 32):
            if h == 32 and w == 32:
                xz, yz = self.ConvPlane_32(xz), self.ConvPlane_32(yz)
            elif h == 16 and w == 16:
                xz, yz = self.ConvPlane_16(xz), self.ConvPlane_16(yz)
            elif h == 8 and w == 8:
                xz, yz = self.ConvPlane_8(xz), self.ConvPlane_8(yz)
        if self.in_size == (224, 224):
            if h == 112 and w == 112:
                xz, yz = self.ConvPlane_112(xz), self.ConvPlane_112(yz)
            elif h == 56 and w == 56:
                xz, yz = self.ConvPlane_56(xz), self.ConvPlane_56(yz)
            elif h == 28 and w == 28:
                xz, yz = self.ConvPlane_28(xz), self.ConvPlane_28(yz)
            elif h == 14 and w == 14:
                xz, yz = self.ConvPlane_14(xz), self.ConvPlane_14(yz)

        xz = torch.transpose(xz, 1, 2).contiguous()
        yz = torch.transpose(yz, 1, 3).contiguous()
        if self.stride == 2:
            xz = self.pw_temporal(xz)
            yz = self.pw_temporal(yz)
        return self.se_xz(xz), self.se_yz(yz)


class MS3P(torch.nn.Module):
    def __init__(self, in_channels, stride=1, groups=2, operator='top',
                 use_add_fusion=True, se_mode='triplane', se_reduction=32,
                 attn_type='se', in_size=(224, 224), use_conv1d_planes=True):
        super().__init__()
        self.stride = stride
        self.operator = operator
        self.use_add_fusion = use_add_fusion
        self.se_mode = se_mode
        self.attn_type = attn_type

        # pw_in dùng chung cho cả 3 mặt phẳng, chia groups giống pw1 của NetTOP
        self.pw_in = conv1x1_group_block(in_channels=in_channels, out_channels=in_channels,
                                         groups=groups, use_bn=False, activation=None)

        # chọn kiểu đặt attention:
        # per_plane: mỗi mặt phẳng có 1 bộ attention riêng
        # triplane: attention chéo cả 3 mặt phẳng (TriPlaneSE / TriPlaneECA / TriPlaneCBAM)
        # none: kiểu NetTOP gốc (đặt ở output sau pw2)
        use_per_plane_se = (se_mode == 'per_plane') or (se_mode == 'triplane' and operator != 'top')
        single_plane_r = 16 if (se_mode == 'triplane' and operator != 'top') else se_reduction

        if operator in ('top', 'xy'):
            self.spatial = ConvPlane(in_channels, stride=stride, Temporal=False, use_se=use_per_plane_se, se_reduction=single_plane_r, attn_type=attn_type)
        if operator == 'top' and not use_conv1d_planes:
            self.orig_temporal = NetTOPTemporalPlanes(in_channels, stride=stride, in_size=in_size, use_se=use_per_plane_se, se_reduction=single_plane_r, attn_type=attn_type)
        else:
            self.orig_temporal = None
            if operator in ('top', 'xz'):
                self.xz = ConvPlane(in_channels, stride=stride, Temporal=True, horizontal=True, use_se=use_per_plane_se, se_reduction=single_plane_r, attn_type=attn_type)
            if operator in ('top', 'yz'):
                self.yz = ConvPlane(in_channels, stride=stride, Temporal=True, horizontal=False, use_se=use_per_plane_se, se_reduction=single_plane_r, attn_type=attn_type)

        if operator == 'top' and se_mode == 'triplane':
            self.triplane_se = _build_triplane_attn(attn_type, in_channels, se_reduction)
        else:
            self.triplane_se = None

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
        if self.orig_temporal is not None:
            xz, yz = self.orig_temporal(x)
        else:
            xz = self.xz(x)
            yz = self.yz(x)
        if self.triplane_se is not None:
            xy, xz, yz = self.triplane_se(xy, xz, yz)
        if self.use_add_fusion:
            arg = self.bn_fusion(self.alpha * xz + self.beta * yz)
        else:
            arg = xz * yz
        return xy * torch.sigmoid(arg)


class MSTOP_Block(torch.nn.Module):
    
    def __init__(self, in_channels, out_channels, stride, groups=2, drop_path_rate=0.0,
                 se_mode='triplane', se_reduction=None, attn_type='se', in_size=(224, 224), **op):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.se_mode = se_mode

        plane_se_mode = se_mode if se_mode in ('triplane', 'per_plane') else 'none'
        plane_r = se_reduction if se_reduction is not None else 32
        out_r = se_reduction if se_reduction is not None else 16

        self.MS3P = MS3P(
            in_channels,
            stride=stride,
            groups=groups,
            se_mode=plane_se_mode,
            se_reduction=plane_r,
            attn_type=attn_type,
            in_size=in_size,
            **op,
        )
       
        self.pw2 = conv1x1_group_block(in_channels=in_channels, out_channels=out_channels, groups=groups)
        self.SE = _build_single_attn(attn_type, out_channels, out_r) if se_mode == 'out' else torch.nn.Identity()
        self.drop_path = DropPath(drop_path_rate) if drop_path_rate > 0 else torch.nn.Identity()
        if stride == 2 or self.in_channels != self.out_channels:
            self.pointRes = conv1x1_group_block(in_channels=in_channels, out_channels=out_channels, stride=stride, groups=groups)

    def forward(self, x):
        residual = x
        x = self.MS3P(x)
        x = self.pw2(x)
        x = self.SE(x)
        x = self.drop_path(x)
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
                 drop_path_max=0.05,
                 dropout=0.2,
                 se_mode='triplane',
                 se_reduction=None,
                 attn_type='se',
                 **op):
        super().__init__()
        self.use_data_batchnorm = use_data_batchnorm
        self.in_size = in_size

        self.backbone = torch.nn.Sequential()

        
        if self.use_data_batchnorm:
            self.backbone.add_module("data_bn", torch.nn.BatchNorm2d(num_features=in_channels))

       
        self.backbone.add_module("init_conv", conv3x3_block(in_channels=in_channels, out_channels=init_conv_channels, stride=init_conv_stride))

        num_blocks = sum(len(s) for s in channels)
        block_id = 0
        in_channels = init_conv_channels
        for stage_id, stage_channels in enumerate(channels):
            stage = torch.nn.Sequential()
            for unit_id, unit_channels in enumerate(stage_channels):
                stride = strides[stage_id] if unit_id == 0 else 1
                if block_id == 0:
                    drop_path_rate = 0.0
                else:
                    drop_path_rate = (block_id - 1) / max(num_blocks - 2, 1) * drop_path_max
                stage.add_module(
                    "unit{}".format(unit_id + 1),
                    MSTOP_Block(
                        in_channels=in_channels,
                        out_channels=unit_channels,
                        stride=stride,
                        groups=groups,
                        drop_path_rate=drop_path_rate,
                        se_mode=se_mode,
                        se_reduction=se_reduction,
                        attn_type=attn_type,
                        in_size=in_size,
                        **op,
                    ),
                )
                in_channels = unit_channels
                block_id += 1
            self.backbone.add_module("stage{}".format(stage_id + 1), stage)
        self.final_conv_channels = 1024
        self.backbone.add_module("final_conv", conv1x1_block(in_channels=in_channels, out_channels=self.final_conv_channels, activation="relu"))
        self.backbone.add_module("global_pool", torch.nn.AdaptiveAvgPool2d(output_size=1))
        in_channels = self.final_conv_channels

       
        self.classifier = Classifier(in_channels=in_channels, num_classes=num_classes, dropout=dropout)

        self.init_params()

    def init_params(self):
        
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
        
        self.classifier.init_params()

    def forward(self, x):
        x = self.backbone(x)
        x = self.classifier(x)
        return x


def build_MSTickNet(num_classes, cifar=False, groups=2,
                    drop_path_max=0.05, dropout=0.2,
                    se_mode='triplane', se_reduction=None, attn_type='se', **kwargs):
    init_conv_channels = 32
    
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
                     drop_path_max=drop_path_max,
                     dropout=dropout,
                     se_mode=se_mode,
                     se_reduction=se_reduction,
                     attn_type=attn_type,
                     **kwargs)


VARIANTS = {
    'xy':           dict(operator='xy'),
    'xz':           dict(operator='xz'),
    'yz':           dict(operator='yz'),
    'mult':         dict(operator='top', use_add_fusion=False),
    'conv2d_plane': dict(operator='top', use_add_fusion=True, use_conv1d_planes=False),
    'full':         dict(operator='top', use_add_fusion=True),
}
