"""Chunk-size sensitivity.

Sweeps the chunk factor chi and reports pipelined throughput proxy, overlap
efficiency and ITL, so the trade-off between fine-grained overlap (small chi)
and launch-overhead amortization (large chi) can be read off.

Usage:
    python experiments/exp_chunk_sensitivity.py
"""

from __future__ import annotations

import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from streamkv.cost_model import CostModel
from streamkv.profiles import HARDWARE, build_layers
from streamkv.simulator import PipelineSimulator

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def main():
    os.makedirs(RESULTS, exist_ok=True)
    hw = HARDWARE["a100-nvlink"]
    cost = CostModel(bandwidth_gbps=hw.bandwidth_gbps, nccl_launch_us=hw.nccl_launch_us)
    layers = build_layers("llama2-13b", seq=4096, batch=16, tp_degree=8)
    bits = [4] * len(layers)

    rows = []
    for chi in (1, 2, 4, 8):
        sim = PipelineSimulator(cost, chunk_factor=chi)
        br = sim.step(layers, bits)
        itl_ms = br.pipelined_us / 1000.0
        # throughput proxy: inverse of per-step latency, scaled for readability
        tput = 1e6 / br.pipelined_us
        rows.append((chi, round(tput, 2), round(br.overlap_efficiency, 3), round(itl_ms, 2)))
        print(f"chi={chi}  tput_proxy={tput:.2f}  eta={br.overlap_efficiency:.3f}  ITL={itl_ms:.2f}ms")

    best = max(rows, key=lambda r: r[1])
    print(f"best chunk factor: chi={best[0]}")

    csv_path = os.path.join(RESULTS, "chunk_sensitivity.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["chunk_factor", "throughput_proxy", "overlap_efficiency", "itl_ms"])
        w.writerows(rows)
    print(f"wrote {csv_path}")


if __name__ == "__main__":
    main()
