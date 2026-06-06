"""DP scheduler overhead vs inter-token latency.

Measures the real wall-clock time to solve the co-scheduling DP once per
generation step for each model depth, and compares it against the model's ITL.
The solve time is genuine: it times ``DPScheduler.schedule`` on this machine.

Usage:
    python experiments/exp_scheduler_overhead.py
"""

from __future__ import annotations

import csv
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from streamkv.cost_model import CostModel
from streamkv.profiles import HARDWARE, build_layers
from streamkv.scheduler import DPScheduler
from streamkv.simulator import PipelineSimulator

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def main(repeats: int = 20):
    os.makedirs(RESULTS, exist_ok=True)
    hw = HARDWARE["a100-nvlink"]
    rows = []
    for model in ("llama2-7b", "llama2-13b", "llama2-70b"):
        cost = CostModel(bandwidth_gbps=hw.bandwidth_gbps, nccl_launch_us=hw.nccl_launch_us)
        layers = build_layers(model, seq=4096, batch=16, tp_degree=8)
        sched = DPScheduler(cost, chunk_factor=2)
        floor = [4 if (i < 4 or i > len(layers) - 5) else 2 for i in range(len(layers))]

        # warm up, then time the solve
        sched.schedule(layers, bit_floor=floor)
        t0 = time.perf_counter()
        for _ in range(repeats):
            sched.schedule(layers, bit_floor=floor)
        solve_ms = (time.perf_counter() - t0) / repeats * 1000.0

        sim = PipelineSimulator(cost, chunk_factor=2)
        itl_ms = sim.step(layers, [4] * len(layers)).pipelined_us / 1000.0
        pct = 100.0 * solve_ms / itl_ms
        rows.append((model, len(layers), round(solve_ms, 3), round(itl_ms, 2), round(pct, 2)))
        print(f"{model:12s} L={len(layers):2d}  solve={solve_ms:.3f}ms  ITL={itl_ms:.2f}ms  {pct:.2f}% of ITL")

    csv_path = os.path.join(RESULTS, "scheduler_overhead.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "layers", "solve_ms", "itl_ms", "pct_of_itl"])
        w.writerows(rows)
    print(f"wrote {csv_path}")


if __name__ == "__main__":
    main()
