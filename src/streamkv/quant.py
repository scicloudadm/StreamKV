"""Group-wise KV-cache quantization.

Implements the asymmetric, per-group quantizer used for the KV cache. Following
KIVI, keys are quantized per channel and values per token; both share the same
group-wise machinery here and may be assigned *independent* bit-widths
(b_k, b_v), which is the degree of freedom the scheduler exploits.

A fixed window of the most recent ``residual`` tokens is kept in full precision,
again following KIVI; those tokens dominate the next-token attention and are the
least compressible.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

FP16_BITS = 16


@dataclass
class QuantizedTensor:
    """A quantized tensor plus the metadata needed to invert the quantizer."""

    codes: torch.Tensor      # integer codes in [0, 2**bits - 1]
    scale: torch.Tensor      # per-group scale
    zero: torch.Tensor       # per-group zero point
    residual: torch.Tensor   # recent tokens kept in full precision
    bits: int
    group_size: int
    residual_len: int
    orig_shape: tuple

    def footprint_bits(self) -> float:
        """Total stored bits: quantized body + full-precision residual + metadata."""
        n_quant = self.codes.numel()
        n_resid = self.residual.numel()
        # one fp16 scale and zero per group
        n_groups = self.scale.numel()
        return (
            n_quant * self.bits
            + n_resid * FP16_BITS
            + n_groups * 2 * FP16_BITS
        )


def _quantize_groupwise(
    x: torch.Tensor, bits: int, group_size: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Asymmetric min--max quantization over contiguous groups of the last dim.

    Returns integer codes and the per-group (scale, zero) needed to dequantize.
    """
    if bits >= FP16_BITS:
        # No quantization: store as-is with unit scale so the round-trip is exact.
        scale = torch.ones(*x.shape[:-1], 1, dtype=x.dtype, device=x.device)
        zero = torch.zeros_like(scale)
        return x.clone(), scale, zero

    *lead, dim = x.shape
    if dim % group_size != 0:
        # Pad the last dimension up to a multiple of the group size; the padding
        # is dropped on dequantization via the stored original shape.
        pad = group_size - (dim % group_size)
        x = torch.nn.functional.pad(x, (0, pad))
        dim = x.shape[-1]
    groups = dim // group_size
    xg = x.reshape(*lead, groups, group_size)

    gmin = xg.amin(dim=-1, keepdim=True)
    gmax = xg.amax(dim=-1, keepdim=True)
    qmax = (1 << bits) - 1
    scale = (gmax - gmin).clamp_min(1e-8) / qmax
    zero = gmin
    codes = torch.round((xg - zero) / scale).clamp_(0, qmax)
    return codes.to(torch.int32), scale, zero


def _dequantize_groupwise(
    codes: torch.Tensor,
    scale: torch.Tensor,
    zero: torch.Tensor,
    group_size: int,
    out_dim: int,
) -> torch.Tensor:
    if codes.dtype not in (torch.int32, torch.int64):
        # bits >= 16 path stored the raw values.
        return codes
    xg = codes.to(scale.dtype) * scale + zero
    *lead, groups, _ = xg.shape
    x = xg.reshape(*lead, groups * group_size)
    return x[..., :out_dim]


def quantize_kv(
    keys: torch.Tensor,
    values: torch.Tensor,
    bits_k: int,
    bits_v: int,
    group_size: int = 32,
    residual_len: int = 128,
) -> tuple[QuantizedTensor, QuantizedTensor]:
    """Quantize a layer's keys and values with (possibly different) bit-widths.

    Args:
        keys, values: tensors shaped ``(..., seq, dim)``.
        bits_k, bits_v: target bit-widths for keys and values (e.g. 2, 4).
        group_size: quantization group size G.
        residual_len: number of most-recent tokens kept in fp16 (default 128).

    Returns:
        Quantized keys and values.
    """
    if keys.dim() < 2 or values.dim() < 2:
        raise ValueError("keys/values must be at least 2-D (..., seq, dim)")

    def _one(x: torch.Tensor, bits: int) -> QuantizedTensor:
        seq = x.shape[-2]
        r = min(residual_len, seq)
        body, resid = x[..., : seq - r, :], x[..., seq - r :, :]
        codes, scale, zero = _quantize_groupwise(body, bits, group_size)
        return QuantizedTensor(
            codes=codes,
            scale=scale,
            zero=zero,
            residual=resid.clone(),
            bits=bits,
            group_size=group_size,
            residual_len=r,
            orig_shape=tuple(x.shape),
        )

    return _one(keys, bits_k), _one(values, bits_v)


def dequantize_kv(qk: QuantizedTensor, qv: QuantizedTensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Invert :func:`quantize_kv`, concatenating the fp16 residual window back."""

    def _one(q: QuantizedTensor) -> torch.Tensor:
        out_dim = q.orig_shape[-1]
        body = _dequantize_groupwise(q.codes, q.scale, q.zero, q.group_size, out_dim)
        if q.residual_len == 0:
            return body
        return torch.cat([body, q.residual], dim=-2)

    return _one(qk), _one(qv)


def kv_footprint_bytes(
    seq: int,
    dim: int,
    bits_k: int,
    bits_v: int,
    group_size: int = 32,
    residual_len: int = 128,
) -> float:
    """Analytic stored size in bytes for one layer's KV cache.

    Matches the footprint used by the scheduler's memory constraint:
    quantized body at the chosen bit-widths, fp16 residual window, and per-group
    scale/zero metadata.
    """
    body = max(seq - residual_len, 0)
    groups = (dim + group_size - 1) // group_size
    bits = 0.0
    for bits_w in (bits_k, bits_v):
        if bits_w >= FP16_BITS:
            bits += body * dim * FP16_BITS
        else:
            bits += body * dim * bits_w + body * groups * 2 * FP16_BITS
        bits += min(residual_len, seq) * dim * FP16_BITS
    return bits / 8.0
