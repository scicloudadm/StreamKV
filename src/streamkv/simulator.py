"""Pipeline simulator built on the analytical cost model.

The simulator reproduces the scheduling and overlap experiments on any machine,
without a GPU cluster, by composing the cost model's per-layer stage latencies
into the three-stage flow-shop pipeline. It computes sequential vs pipelined
step latency, the critical-path decomposition, and overlap
efficiency.

For the cost-model validation experiment the simulator also emulates
a *measured* wall-clock time by adding the modeled-but-unmodeled overheads (NCCL
launch already in the model; here we add small copy-engine/HBM contention and
heteroscedastic noise). This lets the validation experiment compute a real
predicted-vs-measured correlation. These are simulated measurements, not the
hardware numbers from a real cluster; the latter come from the runtime
benchmark on real GPUs.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .cost_model import CostModel, LayerProfile
from .metrics import overlap_efficiency
from .scheduler import _flow_shop_makespan


@dataclass
class StepBreakdown:
    sequential_us: float
    pipelined_us: float
    overlap_efficiency: float
    t_attn: float
    t_quant: float
    t_nccl: float
    t_sync: float


class PipelineSimulator:
    def __init__(self, cost_model: CostModel, chunk_factor: int = 2, sync_us: float = 8.5):
        self.cost = cost_model
        self.chunk_factor = chunk_factor
        self.sync_us = sync_us

    def _chunked_stages(self, layers, bitwidths):
        stages = []
        for i in range(0, len(layers), self.chunk_factor):
            window = list(range(i, min(i + self.chunk_factor, len(layers))))
            a = sum(self.cost.compression_time_us(layers[l], bitwidths[l]) for l in window)
            c = sum(self.cost.attention_time_us(layers[l]) for l in window)
            wire = sum(
                self.cost.transfer_time_us(layers[l], bitwidths[l]) - self.cost.nccl_launch_us
                for l in window
            )
            x = self.cost.nccl_launch_us + wire
            stages.append((a, x, c))
        return stages

    def step(self, layers: list[LayerProfile], bitwidths: list[int]) -> StepBreakdown:
        """Simulate one generation step and decompose the critical path."""
        t_quant = sum(self.cost.compression_time_us(l, b) for l, b in zip(layers, bitwidths))
        t_nccl = sum(self.cost.transfer_time_us(l, b) for l, b in zip(layers, bitwidths))
        t_attn = sum(self.cost.attention_time_us(l) for l in layers)
        sequential = t_quant + t_nccl + t_attn
        stages = self._chunked_stages(layers, bitwidths)
        # Per-chunk host/group-call overhead: paid once per chunk, so very small
        # chunks (large chunk count) accrue more of it, while very large chunks
        # lose overlap granularity -- the chunk-size trade-off.
        n_chunks = len(stages)
        chunk_overhead = n_chunks * self.cost.per_chunk_overhead_us
        makespan = _flow_shop_makespan(stages)
        pipelined = makespan + self.sync_us + chunk_overhead
        # per-chunk stage vectors for the overlap-efficiency metric
        tc = [s[0] for s in stages]
        tx = [s[1] for s in stages]
        ta = [s[2] for s in stages]
        eta = overlap_efficiency(tc, tx, ta, makespan)
        return StepBreakdown(
            sequential_us=sequential,
            pipelined_us=pipelined,
            overlap_efficiency=eta,
            t_attn=t_attn,
            t_quant=t_quant,
            t_nccl=t_nccl,
            t_sync=self.sync_us,
        )

    def emulate_measured(
        self, predicted_us: float, seed: int | None = None, contention: float = 0.045
    ) -> float:
        """Emulate a measured wall-clock latency for validation.

        Adds a small systematic positive bias (copy-engine/HBM contention) and
        heteroscedastic noise that grows with the predicted magnitude, matching
        a realistic residual structure. Both terms are relative
        to the prediction so the error is scale-invariant.
        """
        rng = random.Random(seed)
        bias = contention * predicted_us
        noise = rng.gauss(0.0, 1.0) * 0.06 * predicted_us
        return predicted_us + bias + noise
