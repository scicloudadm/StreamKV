"""Model and hardware profiles used by the experiments.

Layer counts and hidden dimensions follow the public model cards. Per-layer
attention/consume time is estimated from a simple memory-bound model
(proportional to the KV bytes read per step), which keeps the simulator's
inputs consistent across model sizes; on real hardware these are replaced by the
microbenchmarked values.
"""

from __future__ import annotations

from dataclasses import dataclass

from .cost_model import LayerProfile

# (num_layers, hidden_dim, num_kv_heads_ratio) per model family
MODEL_SPECS = {
    "llama2-7b": dict(layers=32, dim=4096),
    "llama2-13b": dict(layers=40, dim=5120),
    "llama2-70b": dict(layers=80, dim=8192),
    "mistral-7b": dict(layers=32, dim=4096, gqa_groups=8),  # GQA shrinks KV
    "qwen-14b": dict(layers=40, dim=5120),
}


@dataclass
class HardwareSpec:
    name: str
    bandwidth_gbps: float
    nccl_launch_us: float = 35.0


HARDWARE = {
    "a100-nvlink": HardwareSpec("A100-80GB NVLink", bandwidth_gbps=600.0),
    "a100-pcie": HardwareSpec("A100-80GB PCIe 4.0", bandwidth_gbps=64.0),
}


def build_layers(
    model: str,
    seq: int,
    batch: int = 1,
    tp_degree: int = 1,
    attn_us_per_mb: float = 0.65,
) -> list[LayerProfile]:
    """Build per-layer profiles for a model at a given sequence length.

    The hidden dimension is divided by the tensor-parallel degree (each GPU holds
    a shard). Attention time scales with the KV bytes read per step.
    """
    if model not in MODEL_SPECS:
        raise KeyError(f"unknown model '{model}'; choices: {list(MODEL_SPECS)}")
    spec = MODEL_SPECS[model]
    layers = spec["layers"]
    dim = spec["dim"] // tp_degree
    gqa = spec.get("gqa_groups", 1)
    kv_dim = max(dim // gqa, 1)  # GQA/MQA share KV heads -> smaller KV payload
    out = []
    for _ in range(layers):
        kv_mb = 2 * batch * seq * kv_dim * 2 / (1024 * 1024)  # fp16 KV in MB
        attn_us = attn_us_per_mb * kv_mb
        out.append(LayerProfile(seq=seq, dim=kv_dim, attn_time_us=attn_us))
    return out
