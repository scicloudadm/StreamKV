"""Group-wise quantization: round-trip fidelity and independent K/V bit-widths."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import torch

from streamkv.quant import dequantize_kv, kv_footprint_bytes, quantize_kv


def test_roundtrip_error_decreases_with_bits():
    torch.manual_seed(0)
    k = torch.randn(4, 1024, 128)
    v = torch.randn(4, 1024, 128)
    errs = []
    for b in (2, 4, 8):
        qk, qv = quantize_kv(k, v, b, b, group_size=32, residual_len=128)
        dk, _ = dequantize_kv(qk, qv)
        errs.append((k - dk).abs().mean().item())
    assert errs[0] > errs[1] > errs[2]


def test_independent_kv_bitwidths():
    k = torch.randn(2, 512, 128)
    v = torch.randn(2, 512, 128)
    qk, qv = quantize_kv(k, v, bits_k=2, bits_v=8)
    assert qk.bits == 2 and qv.bits == 8
    # value (8-bit) should reconstruct more accurately than key (2-bit)
    dk, dv = dequantize_kv(qk, qv)
    assert (v - dv).abs().mean() < (k - dk).abs().mean()


def test_residual_window_is_lossless():
    k = torch.randn(1, 200, 64)
    v = torch.randn(1, 200, 64)
    # residual_len >= seq -> everything kept in fp16 -> exact
    qk, qv = quantize_kv(k, v, 2, 2, residual_len=200)
    dk, dv = dequantize_kv(qk, qv)
    assert torch.allclose(dk, k, atol=1e-5)
    assert torch.allclose(dv, v, atol=1e-5)


def test_footprint_monotone_in_bits():
    f2 = kv_footprint_bytes(4096, 128, 2, 2)
    f4 = kv_footprint_bytes(4096, 128, 4, 4)
    f8 = kv_footprint_bytes(4096, 128, 8, 8)
    assert f2 < f4 < f8


def test_shape_preserved():
    k = torch.randn(3, 777, 96)  # non-multiple of group size
    v = torch.randn(3, 777, 96)
    qk, qv = quantize_kv(k, v, 4, 4, group_size=32)
    dk, dv = dequantize_kv(qk, qv)
    assert dk.shape == k.shape and dv.shape == v.shape
