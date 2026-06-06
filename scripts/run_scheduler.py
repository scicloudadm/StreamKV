"""Run the offline calibration + online DP scheduler for a model/config.

Builds per-layer profiles, calibrates a sensitivity-aware bit-width prior and
quality floor, then solves the co-scheduling DP and prints the chosen per-layer
bit-widths and the pipelined step latency.

Usage:
    python scripts/run_scheduler.py --config configs/default.yaml
"""

from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401

from streamkv.calibration import DifferentiableCalibrator
from streamkv.cost_model import CostModel
from streamkv.profiles import HARDWARE, build_layers
from streamkv.scheduler import DPScheduler
from streamkv.sensitivity import sensitivity_from_gradnorm
from streamkv.utils import get_logger, load_config, set_seed


def boundary_sensitivity(num_layers: int) -> list[float]:
    """Boundary-heavy sensitivity profile: early and late layers are more
    sensitive than middle layers. Used as a
    stand-in for the calibration-set gradient norms when no model is attached."""
    import math

    raw = []
    for i in range(num_layers):
        x = i / max(num_layers - 1, 1)
        raw.append(math.exp(-((x - 0.0) ** 2) / 0.05) + math.exp(-((x - 1.0) ** 2) / 0.05) + 0.15)
    return sensitivity_from_gradnorm(raw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--grad-norms", default=None, help="optional path to a JSON list of per-layer gradient norms")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 42))
    log = get_logger()

    hw = HARDWARE[cfg["hardware"]]
    cost = CostModel(
        bandwidth_gbps=hw.bandwidth_gbps,
        nccl_launch_us=hw.nccl_launch_us,
        group_size=cfg["compression"]["group_size"],
        residual_len=cfg["compression"]["residual_len"],
    )
    layers = build_layers(
        cfg["model"], seq=cfg["sequence_length"], batch=cfg["batch_size"],
        tp_degree=cfg["tensor_parallel"],
    )

    if args.grad_norms:
        import json

        with open(args.grad_norms) as f:
            sens = sensitivity_from_gradnorm(json.load(f))
    else:
        sens = boundary_sensitivity(len(layers))

    calib = DifferentiableCalibrator(
        cost,
        lambda_latency=cfg["calibration"]["lambda_latency"],
        lambda_memory=cfg["calibration"]["lambda_memory"],
    )
    result = calib.calibrate(layers, sens, steps=cfg["calibration"]["steps"], lr=cfg["calibration"]["lr"])
    log.info("calibrated prior bits: %s", result.prior_bits)
    log.info("bit floor: %s", result.bit_floor)

    sched = DPScheduler(
        cost,
        chunk_factor=cfg["scheduler"]["chunk_factor"],
        bit_set=tuple(cfg["compression"]["bit_set"]),
        time_bin_us=cfg["scheduler"]["time_bin_us"],
    )
    schedule = sched.schedule(layers, bit_floor=result.bit_floor)
    per_layer = schedule.per_layer_bitwidths(len(layers))
    log.info("scheduled per-layer bit-widths: %s", per_layer)
    log.info("pipelined step latency: %.2f us", schedule.makespan_us)
    log.info("peak KV footprint: %.2f MB", schedule.peak_mem_bytes / 1024 / 1024)


if __name__ == "__main__":
    main()
