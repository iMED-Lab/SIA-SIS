#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, n_classes):
        super(DiceLoss, self).__init__()
        self.n_classes = n_classes

    def _one_hot_encoder(self, input_tensor):
        tensor_list = []
        for i in range(self.n_classes):
            temp_prob = input_tensor == i * torch.ones_like(input_tensor)
            tensor_list.append(temp_prob)
        output_tensor = torch.cat(tensor_list, dim=1)
        return output_tensor.float()

    def _one_hot_mask_encoder(self, input_tensor):
        tensor_list = []
        for i in range(self.n_classes):
            temp_prob = input_tensor * i == i * torch.ones_like(input_tensor)
            tensor_list.append(temp_prob)
        output_tensor = torch.cat(tensor_list, dim=1)
        return output_tensor.float()

    def _dice_loss(self, score, target):
        target = target.float()
        smooth = 1e-10
        intersect = torch.sum(score * target)
        y_sum = torch.sum(target * target)
        z_sum = torch.sum(score * score)
        loss = (2 * intersect + smooth) / (z_sum + y_sum + smooth)
        loss = 1 - loss
        return loss

    def _dice_mask_loss(self, score, target, mask):
        target = target.float()
        mask = mask.float()
        smooth = 1e-10
        intersect = torch.sum(score * target * mask)
        y_sum = torch.sum(target * target * mask)
        z_sum = torch.sum(score * score * mask)
        loss = (2 * intersect + smooth) / (z_sum + y_sum + smooth)
        loss = 1 - loss
        return loss

    def forward(self, inputs, target, mask=None, weight=None, softmax=False):
        if softmax:
            inputs = torch.softmax(inputs, dim=1)
        target = self._one_hot_encoder(target)
        if weight is None:
            weight = [1] * self.n_classes
        # print(inputs.shape, target.shape)
        assert inputs.size() == target.size(), 'predict & target shape do not match'
        class_wise_dice = []
        loss = 0.0
        if mask is not None:
            mask = self._one_hot_mask_encoder(mask)
            for i in range(0, self.n_classes):
                dice = self._dice_mask_loss(
                    inputs[:, i], target[:, i], mask[:, i])
                class_wise_dice.append(1.0 - dice.item())
                loss += dice * weight[i]
        else:
            for i in range(0, self.n_classes):
                dice = self._dice_loss(inputs[:, i], target[:, i])
                class_wise_dice.append(1.0 - dice.item())
                loss += dice * weight[i]
        return loss / self.n_classes


def binary_dice_loss(
    probs: torch.Tensor,
    targets: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Binary Dice loss for one batch of binary predictions.

    Args:
        probs: [B, H, W] or [B, 1, H, W], probabilities after sigmoid
        targets: [B, H, W] or [B, 1, H, W], binary targets in {0,1}
        eps: smoothing term

    Returns:
        scalar loss
    """
    if probs.dim() == 4 and probs.size(1) == 1:
        probs = probs[:, 0]
    if targets.dim() == 4 and targets.size(1) == 1:
        targets = targets[:, 0]

    probs = probs.float()
    targets = targets.float()

    probs = probs.contiguous().view(probs.size(0), -1)
    targets = targets.contiguous().view(targets.size(0), -1)

    intersection = torch.sum(probs * targets, dim=1)
    denominator = torch.sum(probs, dim=1) + torch.sum(targets, dim=1)

    dice = (2.0 * intersection + eps) / (denominator + eps)
    loss = 1.0 - dice
    return loss.mean()


def _binary_dice_loss_per_sample(
    probs: torch.Tensor,
    targets: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Per-sample binary Dice loss.

    Args:
        probs: [B, H, W]
        targets: [B, H, W]

    Returns:
        loss_per_sample: [B]
    """
    probs = probs.float().contiguous().view(probs.size(0), -1)
    targets = targets.float().contiguous().view(targets.size(0), -1)

    intersection = torch.sum(probs * targets, dim=1)
    denominator = torch.sum(probs, dim=1) + torch.sum(targets, dim=1)

    dice = (2.0 * intersection + eps) / (denominator + eps)
    loss = 1.0 - dice
    return loss


def compute_specialist_loss(
    spec_logits: torch.Tensor,
    spec_targets: torch.Tensor,
    bce_weight: float = 0.5,
    dice_weight: float = 0.5,
    eps: float = 1e-6,
) -> Dict[str, torch.Tensor]:
    """
    Unweighted specialist supervision loss.

    Args:
        spec_logits: [B, C, H, W]
        spec_targets: [B, C, H, W], binary targets in {0,1}
        bce_weight: weight for BCE loss
        dice_weight: weight for Dice loss

    Returns:
        dict with:
            - "loss": scalar
            - "loss_bce": scalar
            - "loss_dice": scalar
    """
    B, C, H, W = spec_logits.shape
    assert spec_targets.shape == (B, C, H, W), \
        f"spec_targets shape mismatch: expected {(B, C, H, W)}, got {tuple(spec_targets.shape)}"

    # BCE per-pixel -> per-sample per-class
    bce_map = F.binary_cross_entropy_with_logits(
        spec_logits,
        spec_targets.float(),
        reduction="none"
    )  # [B, C, H, W]
    bce_per_bc = bce_map.mean(dim=(2, 3))  # [B, C]
    loss_bce = bce_per_bc.mean()

    # Dice per-sample per-class
    spec_probs = torch.sigmoid(spec_logits)
    dice_per_bc = []

    for c in range(C):
        probs_c = spec_probs[:, c, :, :]       # [B, H, W]
        targets_c = spec_targets[:, c, :, :]   # [B, H, W]
        dice_loss_c = _binary_dice_loss_per_sample(
            probs=probs_c,
            targets=targets_c,
            eps=eps,
        )  # [B]
        dice_per_bc.append(dice_loss_c)

    dice_per_bc = torch.stack(dice_per_bc, dim=1)  # [B, C]
    loss_dice = dice_per_bc.mean()

    total_loss = bce_weight * loss_bce + dice_weight * loss_dice

    return {
        "loss": total_loss,
        "loss_bce": loss_bce,
        "loss_dice": loss_dice,
    }


def soft_kl_loss(
    student_logits: torch.Tensor,
    teacher_probs: torch.Tensor,
    reduction: str = "mean",
    eps: float = 1e-7,
) -> torch.Tensor:
    """
    One-way KL loss for soft distillation.

    Args:
        student_logits: [B, C, H, W]
        teacher_probs: [B, C, H, W], soft target probabilities
        reduction: reduction for kl_div, recommended 'mean'
        eps: numerical stability epsilon

    Returns:
        scalar loss
    """
    teacher_probs = teacher_probs.clamp(eps, 1.0 - eps)
    student_log_probs = F.log_softmax(student_logits, dim=1)

    loss = F.kl_div(student_log_probs, teacher_probs, reduction=reduction)
    return loss


def consistency_mse_loss(
    pred_a: torch.Tensor,
    pred_b: torch.Tensor,
    use_softmax: bool = True,
    detach_target: bool = False,
) -> torch.Tensor:
    """
    Symmetric-style consistency loss using MSE.

    This is intended for branch consistency, following common semi-supervised
    medical image segmentation practice.

    Args:
        pred_a: [B, C, H, W], logits or probs
        pred_b: [B, C, H, W], logits or probs
        use_softmax: if True, convert both inputs to probabilities by softmax
        detach_target: if True, detach pred_b after softmax

    Returns:
        scalar MSE consistency loss
    """
    if use_softmax:
        pred_a = F.softmax(pred_a, dim=1)
        pred_b = F.softmax(pred_b, dim=1)

    if detach_target:
        pred_b = pred_b.detach()

    loss = torch.mean((pred_a - pred_b) ** 2)
    return loss


def branch_prediction_consistency_loss(
    main_logits: torch.Tensor,
    agg_probs: torch.Tensor,
    detach_agg: bool = True,
) -> torch.Tensor:
    """
    Intra-branch consistency between branch main head prediction and
    branch specialist-aggregated prediction, implemented as MSE.

    Args:
        main_logits: [B, C, H, W]
        agg_probs: [B, C, H, W]
        detach_agg: whether to detach aggregated target probabilities

    Returns:
        scalar consistency loss
    """
    main_probs = F.softmax(main_logits, dim=1)
    if detach_agg:
        agg_probs = agg_probs.detach()
    loss = torch.mean((main_probs - agg_probs) ** 2)
    return loss


def cross_branch_prediction_consistency_loss(
    logits_a: torch.Tensor,
    logits_b: torch.Tensor,
) -> torch.Tensor:
    """
    Cross-branch prediction consistency using MSE on softmax probabilities.

    Args:
        logits_a: [B, C, H, W]
        logits_b: [B, C, H, W]

    Returns:
        scalar consistency loss
    """
    probs_a = F.softmax(logits_a, dim=1)
    probs_b = F.softmax(logits_b, dim=1)
    loss = torch.mean((probs_a - probs_b) ** 2)
    return loss


def topk_exclusive_loss(
    spec_logits: torch.Tensor,
    topk: int = 3,
    eps: float = 1e-7,
) -> torch.Tensor:
    """
    Pixel-wise TopK mutual exclusion loss over specialist probabilities.

    For each pixel, only top-k foreground probabilities among C specialists
    are selected. Pairwise products among these top-k probabilities are summed.

    Args:
        spec_logits: [B, C, H, W]
        topk: number of top probabilities used at each pixel
        eps: numerical stability epsilon

    Returns:
        scalar loss
    """
    spec_probs = torch.sigmoid(spec_logits).clamp(eps, 1.0 - eps)  # [B, C, H, W]
    B, C, H, W = spec_probs.shape

    k = min(topk, C)
    if k <= 1:
        return torch.zeros(1, device=spec_logits.device, dtype=spec_logits.dtype).mean()

    topk_vals, _ = torch.topk(spec_probs, k=k, dim=1)  # [B, k, H, W]

    loss = 0.0
    pair_count = 0

    for i in range(k):
        for j in range(i + 1, k):
            loss = loss + (topk_vals[:, i] * topk_vals[:, j]).mean()
            pair_count += 1

    if pair_count == 0:
        return torch.zeros(1, device=spec_logits.device, dtype=spec_logits.dtype).mean()

    loss = loss / float(pair_count)
    return loss


class LossMeter:
    """
    Simple utility for logging averaged losses during training.
    """
    def __init__(self):
        self.reset()

    def reset(self):
        self.storage = {}
        self.count = 0

    def update(self, loss_dict: Dict[str, torch.Tensor], n: int = 1):
        self.count += n
        for k, v in loss_dict.items():
            if torch.is_tensor(v):
                v = float(v.detach().cpu().item())
            else:
                v = float(v)
            if k not in self.storage:
                self.storage[k] = 0.0
            self.storage[k] += v * n

    def average(self) -> Dict[str, float]:
        if self.count == 0:
            return {k: 0.0 for k in self.storage.keys()}
        return {k: v / self.count for k, v in self.storage.items()}