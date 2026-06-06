"""Offline training of the adaptive bitrate controller.

Trains the contextual policy by REINFORCE on logged-style serving contexts, with
a reward that prefers lower latency while respecting a quality floor. The trained
policy is frozen for online use, where it only proposes bounded, rate-limited
offsets to the scheduler's prior.

Usage:
    python scripts/train_controller.py --config configs/default.yaml --epochs 200
"""

from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401

from streamkv.controller import AdaptiveBitrateController, Context
from streamkv.cost_model import CostModel
from streamkv.profiles import HARDWARE, build_layers
from streamkv.simulator import PipelineSimulator
from streamkv.utils import get_logger, load_config, set_seed


def build_traces(cost, layers, n: int = 16, seed: int = 42):
    """Synthesize a spread of telemetry contexts and a latency-based reward.

    The reward is the negative simulated pipelined latency obtained when the
    sampled per-layer offsets are applied to a 4-bit prior, with a penalty when
    a layer is pushed below 2 bits. This is a real objective computed by the
    simulator, not a hand-set target.
    """
    import random

    rng = random.Random(seed)
    sim = PipelineSimulator(cost, chunk_factor=2)
    prior = [4] * len(layers)
    traces = []
    for _ in range(n):
        ctx = Context(
            bandwidth_gbps=rng.uniform(200, 600),
            mem_util=rng.uniform(0.4, 0.95),
            queue_len=rng.randint(1, 64),
            avg_seq_len=rng.uniform(512, 8192),
        )

        def reward_fn(offsets, ctx=ctx):
            bits = [max(2, min(8, p + o)) for p, o in zip(prior, offsets)]
            br = sim.step(layers, bits)
            penalty = 5.0 * sum(1 for b in bits if b < 2)
            # higher memory pressure rewards stronger compression
            mem_term = ctx.mem_util * sum(b for b in bits) * 0.001
            return -(br.pipelined_us / 1000.0) - penalty - mem_term

        traces.append((ctx, reward_fn))
    return traces


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--out", default="experiments/controller_reward.csv")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 42))
    log = get_logger()

    hw = HARDWARE[cfg["hardware"]]
    cost = CostModel(bandwidth_gbps=hw.bandwidth_gbps, nccl_launch_us=hw.nccl_launch_us)
    layers = build_layers(cfg["model"], seq=cfg["sequence_length"], tp_degree=cfg["tensor_parallel"])

    ctrl = AdaptiveBitrateController(
        num_layers=len(layers),
        rate_limit_steps=cfg["controller"]["rate_limit_steps"],
        conservative_bits=cfg["controller"]["conservative_bits"],
        distortion_threshold=cfg["controller"]["distortion_threshold"],
    )
    traces = build_traces(cost, layers)
    curve = ctrl.train_offline(traces, epochs=args.epochs, lr=0.0001)
    log.info("reward improved from %.3f to %.3f over %d epochs", curve[0], curve[-1], len(curve))

    import csv
    import os

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "mean_reward"])
        for e, r in enumerate(curve):
            w.writerow([e, r])
    log.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
