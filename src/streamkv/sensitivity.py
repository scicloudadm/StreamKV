"""Layer-wise compression sensitivity and attention distortion.

These quantities are produced in the offline calibration phase and used to seed
the online scheduler with a per-layer bit-width prior and quality floor.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch

from .cost_model import BIT_WIDTHS


def attention_distortion(attn: torch.Tensor, attn_compressed: torch.Tensor) -> float:
    """Mean per-head KL divergence between full-precision and compressed
    attention distributions.

    Args:
        attn, attn_compressed: tensors shaped ``(heads, queries, keys)`` holding
            attention probabilities (rows sum to 1).
    Returns:
        Average KL(attn || attn_compressed) over heads and queries.
    """
    eps = 1e-12
    p = attn.clamp_min(eps)
    q = attn_compressed.clamp_min(eps)
    kl = (p * (p.log() - q.log())).sum(dim=-1)  # (heads, queries)
    return float(kl.mean().item())


def sensitivity_from_gradnorm(grad_norms: Sequence[float]) -> list[float]:
    """Normalize per-layer task-loss gradient norms into a sensitivity profile
    s_l in [0, 1]."""
    if not grad_norms:
        return []
    m = max(grad_norms)
    if m <= 0:
        return [0.0] * len(grad_norms)
    return [g / m for g in grad_norms]


def sensitivity_prior(
    sensitivities: Sequence[float], r_base: float = 8.0, alpha: float = 0.6
) -> list[float]:
    """Sensitivity-aware initial compression ratios.

    Higher sensitivity -> lower compression ratio (more bits).
    """
    if not sensitivities:
        return []
    smax = max(sensitivities) or 1.0
    return [r_base * (1.0 - alpha * (s / smax)) for s in sensitivities]


def bit_floor_from_sensitivity(
    sensitivities: Sequence[float],
    bit_set: tuple[int, ...] = BIT_WIDTHS,
    high_sensitivity_quantile: float = 0.75,
) -> list[int]:
    """Map a sensitivity profile to per-layer minimum bit-widths.

    The most sensitive layers (above the quantile) get a higher floor so the
    scheduler cannot compress them below a quality-preserving level; this is how
    the global quality constraint is enforced by construction.
    """
    if not sensitivities:
        return []
    bits_sorted = sorted(bit_set)
    lo, mid, hi = bits_sorted[0], bits_sorted[len(bits_sorted) // 2], bits_sorted[-1]
    order = sorted(sensitivities)
    qhi = order[min(len(order) - 1, int(high_sensitivity_quantile * len(order)))]
    qmid = order[len(order) // 2]
    floors = []
    for s in sensitivities:
        if s >= qhi:
            floors.append(mid)
        elif s >= qmid:
            floors.append(min(bits_sorted, key=lambda b: abs(b - (lo + mid) / 2)))
        else:
            floors.append(lo)
    return floors


def bits_to_ratio(bits: int) -> float:
    """Compression ratio r_l = 16 / b_l relative to an fp16 baseline."""
    return 16.0 / bits


def ratio_to_bits(ratio: float) -> float:
    """Inverse of :func:`bits_to_ratio`."""
    return 16.0 / ratio
