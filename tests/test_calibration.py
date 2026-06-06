"""Offline calibration: STE gradient flow and sensitivity-aware prior."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import torch

from streamkv.calibration import DifferentiableCalibrator, gumbel_softmax_mask, ste_quantize
from streamkv.cost_model import CostModel
from streamkv.profiles import build_layers


def test_ste_passes_gradient():
    x = torch.randn(64, requires_grad=True)
    y = ste_quantize(x, torch.tensor(3.0))
    y.sum().backward()
    # straight-through: gradient w.r.t. x is all ones
    assert torch.allclose(x.grad, torch.ones_like(x))


def test_ste_forward_is_quantized():
    x = torch.linspace(-1, 1, 256)
    y = ste_quantize(x, torch.tensor(2.0))  # 2 bits -> at most 4 distinct levels
    assert torch.unique(y).numel() <= 4


def test_gumbel_mask_in_unit_interval():
    logits = torch.randn(100)
    m = gumbel_softmax_mask(logits, tau=0.5)
    assert m.min() >= 0.0 and m.max() <= 1.0


def test_calibration_gives_more_bits_to_sensitive_layers():
    cost = CostModel()
    layers = build_layers("llama2-7b", seq=4096)
    n = len(layers)
    # boundary-heavy sensitivity
    sens = [1.0 if (i < 4 or i > n - 5) else 0.1 for i in range(n)]
    res = DifferentiableCalibrator(cost).calibrate(layers, sens, steps=150)
    early = sum(res.prior_bits[:4]) / 4
    middle = sum(res.prior_bits[n // 2 - 2 : n // 2 + 2]) / 4
    assert early >= middle  # sensitive boundary layers keep more bits
    assert len(res.bit_floor) == n
