#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from .gs_unet import DualBranchGSUNet, build_dual_branch_gs_unet
from .unet import UNet


def net_factory(
    net_type: str = "dual_branch_gs_unet",
    in_channels: int = 3,
    num_classes: int = 7,
):

    net_type = net_type.lower()


    if net_type in [
        "dual_branch_gs_unet",
        "dual_gs_unet",
        "db_gs_unet",
    ]:
        model = build_dual_branch_gs_unet(
            in_channels=in_channels,
            num_classes=num_classes,
        )
        return model
    elif net_type == "unet":
        model = UNet(in_chns=in_channels, class_num=num_classes).cuda()
        return model

    raise ValueError(
        f"Unsupported network type: {net_type}. "
        f"Currently supported: "
        f"['dual_branch_gs_unet', 'dual_gs_unet', 'db_gs_unet']"
    )
