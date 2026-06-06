"""Parallel-efficiency metrics.

Implements the overlap-efficiency definition, the standard speedup
and parallel-efficiency metrics, and the correlation/error statistics
used to validate the cost model.
"""

from __future__ import annotations

import math
from typing import Sequence


def overlap_efficiency(
    t_c: Sequence[float], t_x: Sequence[float], t_a: Sequence[float], t_end_to_end: float
) -> float:
    """Overlap efficiency eta in [0, 1].

    eta = 1 when all non-bottleneck work is hidden behind the slowest stage,
    eta = 0 when execution is fully sequential. Defined as:

        eta = 1 - (T_e2e - max_stage) / (sum_stages - max_stage)
    """
    sum_c, sum_x, sum_a = sum(t_c), sum(t_x), sum(t_a)
    total = sum_c + sum_x + sum_a
    bottleneck = max(sum_c, sum_x, sum_a)
    denom = total - bottleneck
    if denom <= 0:
        return 1.0
    eta = 1.0 - (t_end_to_end - bottleneck) / denom
    return float(min(1.0, max(0.0, eta)))


def speedup(t_single: float, t_p: float) -> float:
    """Strong-scaling speedup S(p) = T(1) / T(p)."""
    if t_p <= 0:
        raise ValueError("t_p must be positive")
    return t_single / t_p


def parallel_efficiency(t_single: float, t_p: float, p: int) -> float:
    """Parallel efficiency E(p) = S(p) / p."""
    if p <= 0:
        raise ValueError("p must be positive")
    return speedup(t_single, t_p) / p


def pearson_r(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Pearson correlation coefficient used to validate the cost model."""
    n = len(xs)
    if n != len(ys) or n < 2:
        raise ValueError("xs and ys must have equal length >= 2")
    mx = sum(xs) / n
    my = sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx <= 0 or vy <= 0:
        return 0.0
    return cov / math.sqrt(vx * vy)


def mape(pred: Sequence[float], meas: Sequence[float]) -> float:
    """Mean absolute percentage error (%) of predictions against measurements."""
    if len(pred) != len(meas) or not pred:
        raise ValueError("pred and meas must have equal, non-zero length")
    return 100.0 * sum(abs(p - m) / abs(m) for p, m in zip(pred, meas) if m != 0) / len(pred)
