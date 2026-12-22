import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int,
                 mid_channels: Optional[int] = None,
                 dropout_rate: float = 0.0):
        super().__init__()
        if mid_channels is None:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.dropout = nn.Dropout2d(dropout_rate) if dropout_rate > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.double_conv(x))


class ResBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int,
                 stride: int = 1, dropout_rate: float = 0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.dropout = nn.Dropout2d(dropout_rate) if dropout_rate > 0 else nn.Identity()

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out, inplace=True)
        return self.dropout(out)


class AttentionGate(nn.Module):
    def __init__(self, F_g: int, F_l: int, F_int: int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, bias=False),
            nn.BatchNorm2d(F_int)
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, bias=False),
            nn.BatchNorm2d(F_int)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi


class EncoderBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int,
                 use_resblock: bool = True, dropout_rate: float = 0.0):
        super().__init__()
        if use_resblock:
            self.conv = ResBlock(in_channels, out_channels,
                                  stride=1, dropout_rate=dropout_rate)
        else:
            self.conv = DoubleConv(in_channels, out_channels, dropout_rate=dropout_rate)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x: torch.Tensor) -> tuple:
        x = self.conv(x)
        p = self.pool(x)
        return x, p


class DecoderBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int,
                 use_attention: bool = False,
                 use_resblock: bool = True,
                 dropout_rate: float = 0.0):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels,
                                      kernel_size=2, stride=2)
        self.use_attention = use_attention
        if use_attention:
            self.attention = AttentionGate(
                F_g=out_channels, F_l=out_channels, F_int=out_channels // 2
            )
        if use_resblock:
            self.conv = ResBlock(out_channels * 2, out_channels,
                                  dropout_rate=dropout_rate)
        else:
            self.conv = DoubleConv(out_channels * 2, out_channels,
                                    dropout_rate=dropout_rate)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if self.use_attention:
            skip = self.attention(x, skip)
        x = torch.cat([x, skip], dim=1)
        x = self.conv(x)
        return x


class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.size()
        y = self.squeeze(x).view(b, c)
        y = self.excitation(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


class ASPP(nn.Module):
    def __init__(self, in_channels: int, out_channels: int,
                 atrous_rates: List[int] = [6, 12, 18]):
        super().__init__()
        self.conv1x1 = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)

        self.atrous_convs = nn.ModuleList()
        for rate in atrous_rates:
            conv = nn.Conv2d(
                in_channels, out_channels, 3,
                padding=rate, dilation=rate, bias=False
            )
            bn = nn.BatchNorm2d(out_channels)
            self.atrous_convs.append(nn.Sequential(conv, bn))

        self.global_avg = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.out_conv = nn.Conv2d(out_channels * (len(atrous_rates) + 2),
                                   out_channels, 1, bias=False)
        self.out_bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = [self.relu(self.bn1(self.conv1x1(x)))]
        for atrous_conv in self.atrous_convs:
            features.append(self.relu(atrous_conv(x)))
        gap = self.global_avg(x)
        gap = F.interpolate(gap, size=x.shape[2:], mode='bilinear', align_corners=False)
        features.append(self.relu(gap))
        out = torch.cat(features, dim=1)
        return self.relu(self.out_bn(self.out_conv(out)))
