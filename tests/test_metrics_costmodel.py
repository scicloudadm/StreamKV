"""Cost model and parallel-efficiency metrics."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import pytest

from streamkv.cost_model import CostModel
from streamkv.metrics import mape, overlap_efficiency, parallel_efficiency, pearson_r, speedup
from streamkv.profiles import build_layers
from streamkv.simulator import PipelineSimulator


def test_transfer_time_monotone_in_bits():
    cost = CostModel()
    layer = build_layers("llama2-13b", seq=4096)[0]
    t2 = cost.transfer_time_us(layer, 2)
    t4 = cost.transfer_time_us(layer, 4)
    t8 = cost.transfer_time_us(layer, 8)
    assert t2 < t4 < t8


def test_fp16_has_no_compression_cost():
    cost = CostModel()
    layer = build_layers("llama2-7b", seq=2048)[0]
    assert cost.compression_time_us(layer, 16) == 0.0


def test_overlap_efficiency_bounds():
    # fully sequential -> eta = 0
    assert overlap_efficiency([10], [10], [10], 30.0) == pytest.approx(0.0, abs=1e-9)
    # perfectly overlapped -> eta = 1
    assert overlap_efficiency([10, 10], [10, 10], [10, 10], 20.0) == pytest.approx(1.0, abs=1e-9)


def test_speedup_and_efficiency():
    assert speedup(100.0, 25.0) == pytest.approx(4.0)
    assert parallel_efficiency(100.0, 25.0, 4) == pytest.approx(1.0)


def test_pipelined_not_slower_than_sequential():
    cost = CostModel()
    layers = build_layers("llama2-13b", seq=4096)
    sim = PipelineSimulator(cost, chunk_factor=2)
    br = sim.step(layers, [4] * len(layers))
    assert br.pipelined_us <= br.sequential_us


def test_pearson_and_mape():
    xs = [1, 2, 3, 4, 5]
    ys = [1.1, 2.0, 3.2, 3.9, 5.1]
    assert pearson_r(xs, ys) > 0.99
    assert mape(xs, ys) < 10.0
