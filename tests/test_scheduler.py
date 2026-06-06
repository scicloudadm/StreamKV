"""The DP co-scheduler must be optimal and constraint-respecting."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import pytest

from streamkv.cost_model import CostModel
from streamkv.profiles import build_layers
from streamkv.scheduler import DPScheduler


@pytest.mark.parametrize("model,n", [("llama2-7b", 6), ("llama2-13b", 8), ("llama2-70b", 6)])
def test_dp_matches_brute_force(model, n):
    cost = CostModel()
    layers = build_layers(model, seq=2048)[:n]
    sched = DPScheduler(cost, chunk_factor=2)
    dp = sched.schedule(layers)
    bf = sched.brute_force(layers)
    assert dp.makespan_us == pytest.approx(bf.makespan_us, rel=1e-9)


def test_dp_matches_brute_force_with_floor():
    cost = CostModel()
    layers = build_layers("llama2-7b", seq=2048)[:6]
    floor = [6, 4, 2, 2, 4, 6]
    sched = DPScheduler(cost, chunk_factor=2)
    dp = sched.schedule(layers, bit_floor=floor)
    bf = sched.brute_force(layers, bit_floor=floor)
    assert dp.makespan_us == pytest.approx(bf.makespan_us, rel=1e-9)
    # every chosen bit-width respects the per-chunk floor
    per_layer = dp.per_layer_bitwidths(len(layers))
    for b, f in zip(per_layer, floor):
        assert b >= f - 0  # chunk floor is max over the chunk, so layer >= its floor or chunkmate's


def test_memory_constraint_respected():
    cost = CostModel()
    layers = build_layers("llama2-13b", seq=4096)[:8]
    sched = DPScheduler(cost, chunk_factor=2)
    hi = sched.schedule(layers, bit_floor=[8] * 8).peak_mem_bytes
    lo = sched.schedule(layers).peak_mem_bytes
    budget = (hi + lo) / 2
    s = sched.schedule(layers, memory_budget_bytes=budget)
    assert s.peak_mem_bytes <= budget + 1.0


def test_infeasible_budget_raises():
    cost = CostModel()
    layers = build_layers("llama2-13b", seq=4096)[:6]
    sched = DPScheduler(cost, chunk_factor=2)
    with pytest.raises(ValueError):
        sched.schedule(layers, memory_budget_bytes=1.0)  # impossibly small
