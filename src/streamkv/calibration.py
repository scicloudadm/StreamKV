"""Offline differentiable calibration.

This module is used *only* in the offline calibration phase. It produces the
per-layer bit-width prior and sensitivity profile that seed the online
scheduler; it is never invoked inside the serving loop.

It provides the two relaxations used to make compression
differentiable -- a straight-through estimator for quantization and a
Gumbel-Softmax relaxation for token masking -- and the combined
objective L_total = L_task + lambda1 L_latency + lambda2 L_memory.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .cost_model import CostModel, LayerProfile


class STEQuantize(torch.autograd.Function):
    """Straight-through estimator: quantize on the forward pass, pass the
    gradient through unchanged on the backward pass."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, bits: torch.Tensor):
        b = int(bits.round().clamp(1, 16).item())
        if b >= 16:
            return x
        qmax = (1 << b) - 1
        xmin, xmax = x.min(), x.max()
        scale = (xmax - xmin).clamp_min(1e-8) / qmax
        codes = torch.round((x - xmin) / scale).clamp(0, qmax)
        return codes * scale + xmin

    @staticmethod
    def backward(ctx, grad_output):
        # identity w.r.t. x; no gradient to the (discrete) bit count
        return grad_output, None


def ste_quantize(x: torch.Tensor, bits: torch.Tensor) -> torch.Tensor:
    return STEQuantize.apply(x, bits)


def gumbel_softmax_mask(logits: torch.Tensor, tau: float = 1.0, hard: bool = False) -> torch.Tensor:
    """Differentiable relaxation of a binary keep/evict mask.

    Returns retention probabilities in [0, 1]; with ``hard=True`` returns a
    straight-through one-hot-style 0/1 mask.
    """
    # Gumbel(0,1) noise with the uniform sample kept strictly inside (0,1) so
    # neither logarithm can hit +/- inf.
    u = torch.rand_like(logits).clamp(1e-6, 1.0 - 1e-6)
    g = -torch.log(-torch.log(u))
    y = torch.sigmoid((logits + g) / tau)
    if hard:
        y_hard = (y > 0.5).to(y.dtype)
        y = (y_hard - y).detach() + y
    return y


@dataclass
class CalibrationResult:
    prior_bits: list[int]
    sensitivities: list[float]
    bit_floor: list[int]
    loss_curve: list[float]


class DifferentiableCalibrator:
    """Optimizes continuous per-layer bit-widths under the joint objective.

    The task term uses the layer's measured compression sensitivity (e.g. the
    Fisher/gradient signal collected on a calibration set) as the curvature of a
    quadratic quality-loss surrogate: low bit-widths on sensitive layers incur a
    large penalty. The latency and memory terms come directly from the analytical
    cost model, so the calibrated prior already reflects the
    compression--communication trade-off the scheduler later optimizes online.
    """

    def __init__(
        self,
        cost_model: CostModel,
        lambda_latency: float = 0.1,
        lambda_memory: float = 0.01,
        lambda_bits: float = 1.5,
        bit_min: float = 2.0,
        bit_max: float = 8.0,
    ):
        self.cost = cost_model
        self.lam_l = lambda_latency
        self.lam_m = lambda_memory
        self.lam_bits = lambda_bits
        self.bit_min = bit_min
        self.bit_max = bit_max

    def calibrate(
        self,
        layers: list[LayerProfile],
        sensitivities: list[float],
        memory_budget_bytes: float = float("inf"),
        steps: int = 300,
        lr: float = 0.05,
        seed: int = 42,
    ) -> CalibrationResult:
        torch.manual_seed(seed)
        n = len(layers)
        # unconstrained parameter -> bits via sigmoid into [bit_min, bit_max]
        theta = torch.zeros(n, requires_grad=True)
        sens = torch.tensor(sensitivities, dtype=torch.float32)
        sens = sens / sens.max().clamp_min(1e-8)
        opt = torch.optim.Adam([theta], lr=lr)

        # reference latency/memory at fp16 for normalization
        ref_lat = sum(
            self.cost.compression_time_us(l, 16) + self.cost.transfer_time_us(l, 16)
            for l in layers
        )

        curve = []
        for _ in range(steps):
            opt.zero_grad()
            bits = self.bit_min + (self.bit_max - self.bit_min) * torch.sigmoid(theta)
            # task quality surrogate: penalty grows as bits fall below the max,
            # scaled by per-layer sensitivity
            quality_gap = (self.bit_max - bits) / (self.bit_max - self.bit_min)
            l_task = (sens * quality_gap.pow(2)).mean()
            # bit-budget incentive: prefer fewer bits everywhere, balanced by the
            # sensitivity-weighted quality term so only tolerant (low-sensitivity)
            # layers are driven down -- this is what produces a heterogeneous prior
            l_bits = (bits / self.bit_max).mean()
            # latency and memory from the cost model (differentiable in bits)
            l_lat = torch.zeros(())
            l_mem = torch.zeros(())
            for i, layer in enumerate(layers):
                b = bits[i]
                # transfer time ~ payload(b)/bandwidth; payload linear in b
                payload = 2.0 * max(layer.seq - self.cost.residual_len, 0) * layer.dim * b / 8.0
                l_lat = l_lat + payload / (self.cost.bandwidth_gbps * 1e9) * 1e6
                l_mem = l_mem + payload
            l_lat = l_lat / max(ref_lat, 1e-8)
            mem_over = torch.relu(l_mem - memory_budget_bytes) if memory_budget_bytes != float("inf") else torch.zeros(())
            loss = l_task + self.lam_bits * l_bits + self.lam_l * l_lat + self.lam_m * mem_over
            loss.backward()
            opt.step()
            curve.append(float(loss.item()))

        with torch.no_grad():
            bits = self.bit_min + (self.bit_max - self.bit_min) * torch.sigmoid(theta)
        prior = [int(round(b)) for b in bits.tolist()]
        from .sensitivity import bit_floor_from_sensitivity

        floor = bit_floor_from_sensitivity(sensitivities)
        return CalibrationResult(
            prior_bits=prior,
            sensitivities=list(sensitivities),
            bit_floor=floor,
            loss_curve=curve,
        )
