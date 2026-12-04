#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from typing import List, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


def init_weights(module):
    if isinstance(module, nn.Conv2d):
        nn.init.kaiming_normal_(module.weight)
        if module.bias is not None:
            nn.init.constant_(module.bias, 0)
    elif isinstance(module, nn.ConvTranspose2d):
        nn.init.kaiming_normal_(module.weight)
        if module.bias is not None:
            nn.init.constant_(module.bias, 0)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.constant_(module.weight, 1)
        nn.init.constant_(module.bias, 0)


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout_p: float = 0.0):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(inplace=True),
        ]
        if dropout_p > 0:
            layers.append(nn.Dropout2d(dropout_p))

        layers += [
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(inplace=True),
        ]
        if dropout_p > 0:
            layers.append(nn.Dropout2d(dropout_p))

        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class DownBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout_p: float = 0.0):
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv = ConvBlock(in_channels, out_channels, dropout_p=dropout_p)

    def forward(self, x):
        x = self.pool(x)
        x = self.conv(x)
        return x


class UpBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int, dropout_p: float = 0.0):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.conv = ConvBlock(in_channels // 2 + skip_channels, out_channels, dropout_p=dropout_p)

    def forward(self, x, skip):
        x = self.up(x)

        diff_y = skip.size(2) - x.size(2)
        diff_x = skip.size(3) - x.size(3)

        if diff_y != 0 or diff_x != 0:
            x = F.pad(
                x,
                [
                    diff_x // 2,
                    diff_x - diff_x // 2,
                    diff_y // 2,
                    diff_y - diff_y // 2,
                ],
            )

        x = torch.cat([skip, x], dim=1)
        x = self.conv(x)
        return x


class SpecialistHead(nn.Module):
    """
    单类别专家头：
    输入共享/分支 decoder 最终特征，输出单通道 logit
    """
    def __init__(self, in_channels: int, hidden_channels: int = 32):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(hidden_channels, 1, kernel_size=1, bias=True),
        )

    def forward(self, x):
        return self.head(x)


class DecoderBranch(nn.Module):
    """
    一个完整的解码分支：
    - 4 个 up blocks
    - 一个全类别主头
    - C 个单类别专家头
    """
    def __init__(
        self,
        feature_channels: List[int],
        dropout: List[float],
        num_classes: int,
    ):
        super().__init__()

        # feature_channels = [f0, f1, f2, f3, f4]
        self.up1 = UpBlock(feature_channels[4], feature_channels[3], feature_channels[3], dropout_p=dropout[3])
        self.up2 = UpBlock(feature_channels[3], feature_channels[2], feature_channels[2], dropout_p=dropout[2])
        self.up3 = UpBlock(feature_channels[2], feature_channels[1], feature_channels[1], dropout_p=dropout[1])
        self.up4 = UpBlock(feature_channels[1], feature_channels[0], feature_channels[0], dropout_p=dropout[0])

        # 主头：背景 + C 个前景类别
        self.main_head = nn.Conv2d(feature_channels[0], num_classes + 1, kernel_size=1)

        # 专家头：C 个 binary heads
        self.spec_heads = nn.ModuleList([
            SpecialistHead(in_channels=feature_channels[0], hidden_channels=feature_channels[0])
            for _ in range(num_classes)
        ])

    def forward(
        self,
        x4: torch.Tensor,
        x3: torch.Tensor,
        x2: torch.Tensor,
        x1: torch.Tensor,
        x0: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        d3 = self.up1(x4, x3)
        d2 = self.up2(d3, x2)
        d1 = self.up3(d2, x1)
        d0 = self.up4(d1, x0)  # 分支最终特征

        main_logits = self.main_head(d0)  # [B, C+1, H, W]

        spec_logits_list = []
        for head in self.spec_heads:
            logit_c = head(d0)  # [B,1,H,W]
            spec_logits_list.append(logit_c)
        spec_logits = torch.cat(spec_logits_list, dim=1)  # [B,C,H,W]

        return {
            "branch_feature": d0,
            "main_logits": main_logits,
            "spec_logits": spec_logits,
        }


class DualBranchGSUNet(nn.Module):
    """
    - 共享编码器
    - 两个独立解码器（seq / pair）
    - 每个解码器各自接：
        - 一个全类别主头
        - 一组单类别专家头

    输入:
        x: [B, 3, H, W]

    输出:
        {
            "main_logits_seq":  [B, C+1, H, W],
            "spec_logits_seq":  [B, C,   H, W],
            "main_logits_pair": [B, C+1, H, W],
            "spec_logits_pair": [B, C,   H, W],
            "feature_seq":      [B, f0,  H, W],
            "feature_pair":     [B, f0,  H, W],
        }
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 7,
        feature_channels: List[int] = None,
        dropout: List[float] = None,
    ):
        super().__init__()

        if feature_channels is None:
            feature_channels = [16, 32, 64, 128, 256]
        if dropout is None:
            dropout = [0.0, 0.0, 0.1, 0.2, 0.3]

        assert len(feature_channels) == 5, "feature_channels should have length 5."
        assert len(dropout) == 5, "dropout should have length 5."

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.feature_channels = feature_channels

        # -------------------------
        # Shared Encoder
        # -------------------------
        self.in_conv = ConvBlock(in_channels, feature_channels[0], dropout_p=dropout[0])
        self.down1 = DownBlock(feature_channels[0], feature_channels[1], dropout_p=dropout[1])
        self.down2 = DownBlock(feature_channels[1], feature_channels[2], dropout_p=dropout[2])
        self.down3 = DownBlock(feature_channels[2], feature_channels[3], dropout_p=dropout[3])
        self.down4 = DownBlock(feature_channels[3], feature_channels[4], dropout_p=dropout[4])

        # -------------------------
        # Two decoder branches
        # -------------------------
        self.decoder_seq = DecoderBranch(
            feature_channels=feature_channels,
            dropout=dropout,
            num_classes=num_classes,
        )
        self.decoder_pair = DecoderBranch(
            feature_channels=feature_channels,
            dropout=dropout,
            num_classes=num_classes,
        )

        self.apply(init_weights)

    def forward(self, x) -> Dict[str, torch.Tensor]:
        # -------------------------
        # Shared Encoder
        # -------------------------
        x0 = self.in_conv(x)   # [B, f0, H, W]
        x1 = self.down1(x0)    # [B, f1, H/2, W/2]
        x2 = self.down2(x1)    # [B, f2, H/4, W/4]
        x3 = self.down3(x2)    # [B, f3, H/8, W/8]
        x4 = self.down4(x3)    # [B, f4, H/16, W/16]

        # -------------------------
        # Sequential branch
        # -------------------------
        out_seq = self.decoder_seq(x4, x3, x2, x1, x0)

        # -------------------------
        # Pairwise branch
        # -------------------------
        out_pair = self.decoder_pair(x4, x3, x2, x1, x0)

        return {
            "main_logits_seq": out_seq["main_logits"],
            "spec_logits_seq": out_seq["spec_logits"],
            "feature_seq": out_seq["branch_feature"],

            "main_logits_pair": out_pair["main_logits"],
            "spec_logits_pair": out_pair["spec_logits"],
            "feature_pair": out_pair["branch_feature"],
        }


def build_dual_branch_gs_unet(
    in_channels: int = 3,
    num_classes: int = 7,
) -> DualBranchGSUNet:
    return DualBranchGSUNet(
        in_channels=in_channels,
        num_classes=num_classes,
    )