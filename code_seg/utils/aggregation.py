#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import torch.nn.functional as F


def logits_to_probs(spec_logits: torch.Tensor) -> torch.Tensor:
    """
    Convert specialist logits to per-class foreground probabilities.

    Args:
        spec_logits: [B, C, H, W], each channel is a binary specialist logit

    Returns:
        spec_probs: [B, C, H, W], sigmoid probabilities
    """
    return torch.sigmoid(spec_logits)


def probs_to_bg_prob(spec_probs: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """
    Compute background probability from per-class foreground probabilities.

    STM-style soft aggregation:
        p_bg = prod_c (1 - p_c)

    Args:
        spec_probs: [B, C, H, W]
        eps: numerical stability epsilon

    Returns:
        bg_prob: [B, 1, H, W]
    """
    spec_probs = spec_probs.clamp(eps, 1.0 - eps)
    bg_prob = torch.prod(1.0 - spec_probs, dim=1, keepdim=True)
    bg_prob = bg_prob.clamp(eps, 1.0 - eps)
    return bg_prob


def probs_to_multiclass_probs(spec_probs: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """
    Convert per-class specialist probabilities into multi-class probabilities
    using STM-style soft aggregation.

    Steps:
        1) p_bg = prod_c (1 - p_c)
        2) concat [p_bg, p_1, ..., p_C]
        3) convert to logits via log(p / (1-p))
        4) softmax over class dimension

    Args:
        spec_probs: [B, C, H, W]
        eps: numerical stability epsilon

    Returns:
        agg_probs: [B, C+1, H, W]
    """
    spec_probs = spec_probs.clamp(eps, 1.0 - eps)
    bg_prob = probs_to_bg_prob(spec_probs, eps=eps)

    combined_probs = torch.cat([bg_prob, spec_probs], dim=1)  # [B, C+1, H, W]
    combined_probs = combined_probs.clamp(eps, 1.0 - eps)

    # STM-style probability -> logit transform
    combined_logits = torch.log(combined_probs / (1.0 - combined_probs))
    agg_probs = F.softmax(combined_logits, dim=1)

    return agg_probs


def probs_to_multiclass_logits(spec_probs: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """
    Convert per-class specialist probabilities into multi-class logits
    using STM-style soft aggregation.

    Args:
        spec_probs: [B, C, H, W]
        eps: numerical stability epsilon

    Returns:
        agg_logits: [B, C+1, H, W]
    """
    spec_probs = spec_probs.clamp(eps, 1.0 - eps)
    bg_prob = probs_to_bg_prob(spec_probs, eps=eps)

    combined_probs = torch.cat([bg_prob, spec_probs], dim=1)  # [B, C+1, H, W]
    combined_probs = combined_probs.clamp(eps, 1.0 - eps)

    agg_logits = torch.log(combined_probs / (1.0 - combined_probs))
    return agg_logits


def soft_aggregate(spec_probs: torch.Tensor, eps: float = 1e-7):
    """
    Convenience wrapper.

    Args:
        spec_probs: [B, C, H, W]

    Returns:
        agg_probs: [B, C+1, H, W]
        agg_logits: [B, C+1, H, W]
    """
    spec_probs = spec_probs.clamp(eps, 1.0 - eps)
    bg_prob = probs_to_bg_prob(spec_probs, eps=eps)
    combined_probs = torch.cat([bg_prob, spec_probs], dim=1).clamp(eps, 1.0 - eps)

    agg_logits = torch.log(combined_probs / (1.0 - combined_probs))
    agg_probs = F.softmax(agg_logits, dim=1)

    return agg_probs, agg_logits


def aggregate_from_logits(spec_logits: torch.Tensor, eps: float = 1e-7):
    """
    Most common training-time API:
        specialist logits -> sigmoid probs -> STM-style aggregation

    Args:
        spec_logits: [B, C, H, W]

    Returns:
        agg_probs: [B, C+1, H, W]
        agg_logits: [B, C+1, H, W]
    """
    spec_probs = logits_to_probs(spec_logits)
    agg_probs, agg_logits = soft_aggregate(spec_probs, eps=eps)
    return agg_probs, agg_logits


def aggregate_without_bg(spec_probs: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """
    Optional utility:
    Return only foreground class probabilities after aggregation.

    Args:
        spec_probs: [B, C, H, W]

    Returns:
        fg_probs: [B, C, H, W]
    """
    agg_probs = probs_to_multiclass_probs(spec_probs, eps=eps)
    return agg_probs[:, 1:, ...]