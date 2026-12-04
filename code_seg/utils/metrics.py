#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from typing import Dict
import numpy as np
import torch


EPS = 1e-6


def iou(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Binary IoU.
    y_true, y_pred: bool or {0,1} arrays of the same shape
    """
    y_true = y_true.astype(np.uint8)
    y_pred = y_pred.astype(np.uint8)

    intersection = (y_true * y_pred).sum()
    union = y_true.sum() + y_pred.sum() - intersection
    return float((intersection + EPS) / (union + EPS))


def dice(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Binary Dice.
    y_true, y_pred: bool or {0,1} arrays of the same shape
    """
    y_true = y_true.astype(np.uint8)
    y_pred = y_pred.astype(np.uint8)

    intersection = (y_true * y_pred).sum()
    return float((2.0 * intersection + EPS) / (y_true.sum() + y_pred.sum() + EPS))


def pixel_accuracy(pred: np.ndarray, target: np.ndarray) -> float:
    """
    Global pixel accuracy over the whole image.
    """
    correct = (pred == target).sum()
    total = pred.size
    return float(correct / (float(total) + EPS))


def pixel_accuracy_per_class(pred: np.ndarray, target: np.ndarray) -> float:
    """
    PAC (Pixel Accuracy Per Class), computed only over foreground classes
    that actually appear in the GT of the current frame.

    For each foreground class c appearing in target:
        acc_c = correctly predicted pixels of class c / GT pixels of class c

    Final PAC is the mean of acc_c over all foreground classes present in GT.

    Special case:
        if target has no foreground:
            if pred also has no foreground -> 1
            else -> 0
    """
    result = []

    if target.sum() == 0:
        if pred.sum() == 0:
            return 1.0
        else:
            return 0.0

    present_classes = set(target.flatten())
    for type_id in present_classes:
        if type_id == 0:
            continue

        gt_mask = (target == type_id)
        correct_c = ((pred == type_id) & gt_mask).sum()
        total_c = gt_mask.sum()

        acc_c = float((correct_c + EPS) / (float(total_c) + EPS))
        result.append(acc_c)

    if len(result) == 0:
        # safety fallback; in practice target.sum()==0 has already been handled above
        if pred.sum() == 0:
            return 1.0
        else:
            return 0.0

    return float(np.mean(result))


def ch_iou(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """
    Ch_IoU:
    Mean IoU over foreground classes that actually appear in GT.
    """
    result = []

    if y_true.sum() == 0:
        if y_pred.sum() == 0:
            return 1.0
        else:
            return 0.0

    for type_id in set(y_true.flatten()):
        if type_id == 0:
            continue
        result.append(iou(y_true == type_id, y_pred == type_id))

    return float(np.mean(result))


def ch_dice(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """
    Ch_Dice:
    Mean Dice over foreground classes that actually appear in GT.
    """
    result = []

    if y_true.sum() == 0:
        if y_pred.sum() == 0:
            return 1.0
        else:
            return 0.0

    for type_id in set(y_true.flatten()):
        if type_id == 0:
            continue
        result.append(dice(y_true == type_id, y_pred == type_id))

    return float(np.mean(result))


def logits_to_prediction(logits: torch.Tensor) -> torch.Tensor:
    """
    Convert multi-class logits to predicted labels by argmax.

    Args:
        logits: [B, C, H, W]

    Returns:
        pred: [B, H, W]
    """
    pred = torch.argmax(logits, dim=1)
    return pred


def evaluate_batch(
    logits: torch.Tensor,
    target: torch.Tensor,
    num_classes: int,
    include_background: bool = False,
) -> Dict[str, torch.Tensor]:
    """
    Evaluate one batch of multi-class predictions.

    Note:
        num_classes / include_background are kept in the interface mainly for
        compatibility with the existing code, but Ch_Dice / Ch_IoU / PAC are
        computed following the class-present-in-GT logic.

    Args:
        logits: [B, C, H, W]
        target: [B, H, W]

    Returns:
        dict with:
            - "pred"
            - "ch_dice"
            - "ch_iou"
            - "pixel_acc"
            - "pac"
    """
    pred = logits_to_prediction(logits)

    total_ch_dice = 0.0
    total_ch_iou = 0.0
    total_pixel_acc = 0.0
    total_pac = 0.0

    batch_size = pred.shape[0]

    for b in range(batch_size):
        pred_np = pred[b].detach().cpu().numpy()
        target_np = target[b].detach().cpu().numpy()

        total_ch_dice += ch_dice(pred_np, target_np)
        total_ch_iou += ch_iou(pred_np, target_np)
        total_pixel_acc += pixel_accuracy(pred_np, target_np)
        total_pac += pixel_accuracy_per_class(pred_np, target_np)

    return {
        "pred": pred,
        "ch_dice": total_ch_dice,
        "ch_iou": total_ch_iou,
        "pixel_acc": total_pixel_acc,
        "pac": total_pac,
    }


class MetricMeter:
    """
    Accumulate validation/test metrics across batches.
    """
    def __init__(self, num_classes: int):
        self.num_classes = num_classes
        self.reset()

    def reset(self):
        self.total_samples = 0
        self.total_ch_dice = 0.0
        self.total_ch_iou = 0.0
        self.total_pixel_acc = 0.0
        self.total_pac = 0.0

    def update(self, metric_dict: Dict[str, torch.Tensor], batch_size: int):
        self.total_samples += batch_size
        self.total_ch_dice += float(metric_dict["ch_dice"])
        self.total_ch_iou += float(metric_dict["ch_iou"])
        self.total_pixel_acc += float(metric_dict["pixel_acc"])
        self.total_pac += float(metric_dict["pac"])

    def average(self) -> Dict[str, torch.Tensor]:
        if self.total_samples == 0:
            return {
                "ch_dice": 0.0,
                "ch_iou": 0.0,
                "pixel_acc": 0.0,
                "pac": 0.0,
            }

        return {
            "ch_dice": self.total_ch_dice / self.total_samples,
            "ch_iou": self.total_ch_iou / self.total_samples,
            "pixel_acc": self.total_pixel_acc / self.total_samples,
            "pac": self.total_pac / self.total_samples,
        }