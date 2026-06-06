"""Adaptive bitrate controller: bounded offsets, guardrail, fallback."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from streamkv.controller import AdaptiveBitrateController, Context


def test_offsets_are_bounded():
    ctrl = AdaptiveBitrateController(num_layers=8)
    ctx = Context(bandwidth_gbps=400, mem_util=0.7, queue_len=10, avg_seq_len=2048)
    offs = ctrl.propose_offsets(ctx)
    assert len(offs) == 8
    assert all(o in (-1, 0, 1) for o in offs)


def test_apply_prior_snaps_to_bit_set():
    ctrl = AdaptiveBitrateController(num_layers=4, bit_set=(2, 3, 4, 6, 8))
    out = ctrl.apply_prior([4, 4, 4, 8], [1, -1, 0, 1])
    assert all(b in (2, 3, 4, 6, 8) for b in out)
    # +1 from 8 stays clamped at 8
    assert out[3] == 8


def test_guardrail_raises_distorted_layers():
    ctrl = AdaptiveBitrateController(num_layers=3, conservative_bits=8, distortion_threshold=0.05)
    bits = [2, 2, 2]
    distortion = [0.01, 0.20, 0.03]  # middle layer exceeds threshold
    out = ctrl.guardrail(bits, distortion)
    assert out == [2, 8, 2]


def test_fallback_returns_prior():
    ctrl = AdaptiveBitrateController(num_layers=5)
    prior = [4, 4, 6, 4, 2]
    assert ctrl.fallback(prior) == prior


def test_offline_training_improves_reward():
    ctrl = AdaptiveBitrateController(num_layers=4)
    # simple reward: prefer offset 0 (stable), penalize extremes
    ctxs = [Context(500, 0.5, 8, 2048), Context(300, 0.9, 32, 4096)]
    traces = [(c, lambda offs: -sum(abs(o) for o in offs)) for c in ctxs]
    curve = ctrl.train_offline(traces, epochs=80, lr=1e-3)
    assert curve[-1] >= curve[0]
