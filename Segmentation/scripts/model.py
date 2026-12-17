"""U-Net with an ImageNet-pretrained ResNet-34 encoder, adapted to 4 SAR input channels.

Built from torchvision only (no extra segmentation library). The first convolution is
rebuilt for 4 channels: each new channel starts from the mean of the pretrained RGB
filters, scaled by 3/4 so the initial activation magnitude matches the RGB model.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet34, ResNet34_Weights


class ConvBlock(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        )


class Up(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.conv = ConvBlock(cin + cskip, cout)

    def forward(self, x, skip=None):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        if skip is not None:
            x = torch.cat([x, skip], 1)
        return self.conv(x)


class ResNet34UNet(nn.Module):
    def __init__(self, in_ch=4, num_classes=7, pretrained=True, dropout=0.1):
        super().__init__()
        enc = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
        w = enc.conv1.weight.data                                   # (64, 3, 7, 7)
        conv1 = nn.Conv2d(in_ch, 64, 7, stride=2, padding=3, bias=False)
        conv1.weight.data = w.mean(1, keepdim=True).repeat(1, in_ch, 1, 1) * (3 / in_ch)
        self.stem = nn.Sequential(conv1, enc.bn1, enc.relu)         # 1/2, 64
        self.pool = enc.maxpool
        self.l1, self.l2, self.l3, self.l4 = enc.layer1, enc.layer2, enc.layer3, enc.layer4
        self.d4 = Up(512, 256, 256)
        self.d3 = Up(256, 128, 128)
        self.d2 = Up(128, 64, 64)
        self.d1 = Up(64, 64, 32)
        self.d0 = Up(32, 0, 16)
        self.drop = nn.Dropout2d(dropout)
        self.head = nn.Conv2d(16, num_classes, 1)

    def forward(self, x):
        s0 = self.stem(x)                  # 1/2
        s1 = self.l1(self.pool(s0))        # 1/4
        s2 = self.l2(s1)                   # 1/8
        s3 = self.l3(s2)                   # 1/16
        s4 = self.l4(s3)                   # 1/32
        y = self.d4(s4, s3)
        y = self.d3(y, s2)
        y = self.d2(y, s1)
        y = self.d1(y, s0)
        y = self.d0(y)
        return self.head(self.drop(y))
