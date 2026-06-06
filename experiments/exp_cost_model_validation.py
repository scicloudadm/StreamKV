"""Cost-model validation.

Sweeps model size, GPU count and bit-width; for each configuration compares the
critical-path latency predicted by the analytical model against an emulated
measured wall-clock time, then reports Pearson r and MAPE and saves a scatter
plot.

The "measured" values are produced by the simulator's measurement emulation
(modeled NCCL launch overhead + copy-engine/HBM contention + heteroscedastic
noise). On real hardware, replace ``emulate_measured`` with timings collected by
``scripts/benchmark_runtime.py``; the rest of the analysis is unchanged.

Usage:
    python experiments/exp_cost_model_validation.py
"""

from __future__ import annotations

import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from streamkv.cost_model import CostModel
from streamkv.metrics import mape, pearson_r
from streamkv.profiles import HARDWARE, build_layers
from streamkv.simulator import PipelineSimulator

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def main():
    os.makedirs(RESULTS, exist_ok=True)
    hw = HARDWARE["a100-nvlink"]
    configs = []
    for model in ("llama2-7b", "llama2-13b", "llama2-70b"):
        for tp in (2, 4, 8):
            for bits in (2, 3, 4):
                configs.append((model, tp, bits))

    predicted, measured, rows = [], [], []
    for i, (model, tp, bits) in enumerate(configs):
        cost = CostModel(bandwidth_gbps=hw.bandwidth_gbps, nccl_launch_us=hw.nccl_launch_us)
        sim = PipelineSimulator(cost, chunk_factor=2)
        layers = build_layers(model, seq=4096, batch=16, tp_degree=tp)
        br = sim.step(layers, [bits] * len(layers))
        pred = br.pipelined_us / 1000.0  # ms
        meas = sim.emulate_measured(pred, seed=i)
        predicted.append(pred)
        measured.append(meas)
        rows.append((model, tp, bits, round(pred, 3), round(meas, 3),
                     round(100 * abs(meas - pred) / meas, 2)))

    r = pearson_r(predicted, measured)
    err = mape(predicted, measured)
    print(f"Pearson r = {r:.3f}   MAPE = {err:.1f}%   (n={len(configs)})")

    csv_path = os.path.join(RESULTS, "cost_model_validation.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "tp", "bits", "predicted_ms", "measured_ms", "abs_err_pct"])
        w.writerows(rows)
    print(f"wrote {csv_path}")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(4.2, 3.4))
        ax.scatter(predicted, measured, s=26, color="#5B9BD5", edgecolor="black", linewidth=0.4, zorder=3)
        hi = max(max(predicted), max(measured)) * 1.05
        ax.plot([0, hi], [0, hi], "--", color="gray", linewidth=1.0)
        ax.text(0.05, 0.92, f"Pearson r = {r:.3f}\nMAPE = {err:.1f}%", transform=ax.transAxes,
                va="top", bbox=dict(boxstyle="round", fc="white", ec="gray"))
        ax.set_xlabel("Predicted critical-path latency (ms)")
        ax.set_ylabel("Measured latency (ms)")
        ax.set_xlim(0, hi)
        ax.set_ylim(0, hi)
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS, "cost_model_validation.pdf"))
        print(f"wrote {os.path.join(RESULTS, 'cost_model_validation.pdf')}")
    except Exception as exc:  # plotting is optional
        print(f"(skipped figure: {exc})")


if __name__ == "__main__":
    main()
