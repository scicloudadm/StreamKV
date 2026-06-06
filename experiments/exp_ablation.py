"""Component ablation.

Throughput in StreamKV is governed by two coupled factors: the per-step pipeline
latency (set by overlap) and the achievable batch size (set by the KV-cache
footprint, which the per-layer bit-widths control). We therefore report

    throughput proxy  ~  batch_max / step_latency

where ``batch_max`` is how many requests fit in the KV memory budget at the
variant's bit-widths. This couples the bit-selection components (adaptive
controller, differentiable prior) to throughput through memory headroom -- the
mechanism of memory headroom -- while the streaming scheduler acts through the
step latency.

Variants:
  full              -- sensitivity-floored DP schedule, overlapped
  no_streaming      -- same bit-widths, stages run sequentially
  no_adaptive       -- controller cannot tighten under pressure (floor + 1 level)
  no_differentiable -- uniform 4-bit floor (no sensitivity prior)
  fixed_4bit        -- uniform 4-bit, overlapped

Usage:
    python experiments/exp_ablation.py
"""

from __future__ import annotations

import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from streamkv.cost_model import CostModel
from streamkv.profiles import HARDWARE, build_layers
from streamkv.quant import kv_footprint_bytes
from streamkv.scheduler import DPScheduler
from streamkv.sensitivity import bit_floor_from_sensitivity
from streamkv.simulator import PipelineSimulator

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
KV_BUDGET_BYTES = 40 * 1024 ** 3  # usable KV memory budget per GPU


def boundary_sensitivity(n):
    import math

    return [
        math.exp(-((i / (n - 1)) ** 2) / 0.05)
        + math.exp(-(((i / (n - 1)) - 1) ** 2) / 0.05)
        + 0.15
        for i in range(n)
    ]


def per_request_footprint(layers, bits):
    return sum(
        kv_footprint_bytes(l.seq, l.dim, b, b, group_size=32, residual_len=128)
        for l, b in zip(layers, bits)
    )


def main():
    os.makedirs(RESULTS, exist_ok=True)
    hw = HARDWARE["a100-nvlink"]
    cost = CostModel(bandwidth_gbps=hw.bandwidth_gbps, nccl_launch_us=hw.nccl_launch_us)
    layers = build_layers("llama2-13b", seq=4096, batch=1, tp_degree=8)
    sens = boundary_sensitivity(len(layers))
    floor = bit_floor_from_sensitivity(sens)
    sched = DPScheduler(cost, chunk_factor=2)
    sim = PipelineSimulator(cost, chunk_factor=2)

    full_bits = sched.schedule(layers, bit_floor=floor).per_layer_bitwidths(len(layers))
    uniform4_floor = [4] * len(layers)
    no_diff_bits = sched.schedule(layers, bit_floor=uniform4_floor).per_layer_bitwidths(len(layers))
    no_adapt_floor = [min(8, f + 1) for f in floor]
    no_adapt_bits = sched.schedule(layers, bit_floor=no_adapt_floor).per_layer_bitwidths(len(layers))

    def throughput(bits, sequential=False):
        br = sim.step(layers, bits)
        latency = br.sequential_us if sequential else br.pipelined_us
        batch_max = max(1.0, KV_BUDGET_BYTES / per_request_footprint(layers, bits))
        return batch_max / (latency / 1000.0)  # requests-per-second proxy

    configs = {
        "full": throughput(full_bits),
        "no_streaming": throughput(full_bits, sequential=True),
        "no_adaptive": throughput(no_adapt_bits),
        "no_differentiable": throughput(no_diff_bits),
        "fixed_4bit": throughput([4] * len(layers)),
    }
    base = configs["full"]
    rows = []
    for name, tp in configs.items():
        rel = tp / base
        rows.append((name, round(tp, 2), round(100 * (rel - 1), 1)))
        print(f"{name:18s}  throughput_proxy={tp:8.2f}  delta_vs_full={100*(rel-1):+.1f}%")

    csv_path = os.path.join(RESULTS, "ablation.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "throughput_proxy", "delta_vs_full_pct"])
        w.writerows(rows)
    print(f"wrote {csv_path}")


if __name__ == "__main__":
    main()
