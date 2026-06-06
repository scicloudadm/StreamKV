"""Overlap-aware dynamic-programming co-scheduler.

The scheduler jointly selects a per-chunk bit-width and the streaming placement
so as to minimize the end-to-end latency of the three-stage software pipeline
(Compress -> Transfer -> Consume) under a memory budget and per-layer quality
floors.

Pipeline model. With chunks executed in order on three streams and CUDA events
enforcing A_g -> X_g -> C_g, the end-to-end completion time is the makespan of a
three-machine permutation flow shop:

    fA[g] = fA[g-1] + A_g
    fX[g] = max(fX[g-1], fA[g]) + X_g
    fC[g] = max(fC[g-1], fX[g]) + C_g

where A_g = t_c, X_g = t_x depend on the chosen bit-width and C_g = t_a does not.
We minimize this makespan with an exact Pareto dynamic program over the pipeline
front (fA, fX, fC) and cumulative memory, which keeps the cost polynomial in the
number of layers while remaining provably optimal, so it can be certified against
brute-force search on small instances.
"""

from __future__ import annotations

from dataclasses import dataclass

from .cost_model import BIT_WIDTHS, CostModel, LayerProfile
from .quant import kv_footprint_bytes


@dataclass
class Schedule:
    """Output of the scheduler."""

    bitwidths: list[int]      # per-chunk bit-width (expanded to per-layer via chunk)
    chunk_factor: int
    makespan_us: float        # end-to-end pipelined step latency
    peak_mem_bytes: float     # cumulative KV footprint at chosen bit-widths

    def per_layer_bitwidths(self, num_layers: int) -> list[int]:
        out = []
        for g, b in enumerate(self.bitwidths):
            out.extend([b] * self.chunk_factor)
        return out[:num_layers]


def _flow_shop_makespan(stages: list[tuple[float, float, float]]) -> float:
    """Makespan of the three-stage pipeline for chunks in fixed order."""
    fa = fx = fc = 0.0
    for a, x, c in stages:
        fa = fa + a
        fx = max(fx, fa) + x
        fc = max(fc, fx) + c
    return fc


class DPScheduler:
    """Exact DP co-scheduler with memory and quality-floor constraints."""

    def __init__(
        self,
        cost_model: CostModel,
        chunk_factor: int = 2,
        bit_set: tuple[int, ...] = BIT_WIDTHS,
        time_bin_us: float = 5.0,
    ):
        if chunk_factor < 1:
            raise ValueError("chunk_factor must be >= 1")
        self.cost = cost_model
        self.chunk_factor = chunk_factor
        self.bit_set = tuple(sorted(bit_set))
        self.time_bin_us = time_bin_us  # time discretization bin (delta)

    # -- chunk aggregation -------------------------------------------------
    def _aggregate_chunks(self, layers: list[LayerProfile]):
        """Group layers into super-layers of size ``chunk_factor``."""
        chunks = []
        for i in range(0, len(layers), self.chunk_factor):
            chunks.append(layers[i : i + self.chunk_factor])
        return chunks

    def _chunk_stage_times(self, chunk: list[LayerProfile], bits: int):
        """Aggregate stage latencies of a super-layer at a given bit-width.

        Compression and attention serialize within the chunk; the transfer is a
        single grouped NCCL call whose payload is the sum, so the per-call launch
        overhead is paid once (packetization effect).
        """
        a = sum(self.cost.compression_time_us(l, bits) for l in chunk)
        c = sum(self.cost.attention_time_us(l) for l in chunk)
        # one grouped transfer: launch overhead once + summed wire time
        wire = sum(
            self.cost.transfer_time_us(l, bits) - self.cost.nccl_launch_us for l in chunk
        )
        x = self.cost.nccl_launch_us + wire
        mem = sum(
            kv_footprint_bytes(
                l.seq, l.dim, bits, bits, self.cost.group_size, self.cost.residual_len
            )
            for l in chunk
        )
        return a, x, c, mem

    def _round(self, t: float) -> float:
        return round(t / self.time_bin_us) * self.time_bin_us

    # -- exact Pareto DP ---------------------------------------------------
    def schedule(
        self,
        layers: list[LayerProfile],
        memory_budget_bytes: float = float("inf"),
        bit_floor: list[int] | None = None,
    ) -> Schedule:
        """Return the optimal per-chunk bit-widths and pipelined makespan.

        Args:
            layers: per-layer profiles.
            memory_budget_bytes: M, cumulative KV footprint cap.
            bit_floor: per-layer minimum bit-width b_l^min from the sensitivity
                profile; enforces the quality constraint by
                construction.
        """
        chunks = self._aggregate_chunks(layers)
        n_chunks = len(chunks)
        # per-chunk bit floor = max floor among its layers
        if bit_floor is None:
            chunk_floor = [min(self.bit_set)] * n_chunks
        else:
            chunk_floor = []
            for i in range(0, len(layers), self.chunk_factor):
                window = bit_floor[i : i + self.chunk_factor]
                chunk_floor.append(max(window) if window else min(self.bit_set))

        # DP state: (fA, fX, fC, mem) -> list of chosen bits (backpointer).
        # We keep only Pareto-optimal states (smaller is better on every axis).
        start = (0.0, 0.0, 0.0, 0.0)
        frontier = {start: []}

        for g in range(n_chunks):
            chunk = chunks[g]
            floor = chunk_floor[g]
            nxt: dict[tuple, list] = {}
            for (fa, fx, fc, mem), bits_path in frontier.items():
                for b in self.bit_set:
                    if b < floor:
                        continue
                    a, x, c, dm = self._chunk_stage_times(chunk, b)
                    new_mem = mem + dm
                    if new_mem > memory_budget_bytes:
                        continue
                    # Exact pipeline front (no rounding) so the Pareto DP is
                    # provably optimal and can be certified against brute force.
                    nfa = fa + a
                    nfx = max(fx, nfa) + x
                    nfc = max(fc, nfx) + c
                    key = (nfa, nfx, nfc, new_mem)
                    cand = bits_path + [b]
                    if key not in nxt:
                        nxt[key] = cand
            frontier = self._pareto_prune(nxt)

        if not frontier:
            raise ValueError("No feasible schedule: relax memory budget or bit floor.")

        best_key = min(frontier, key=lambda k: k[2])  # minimize final fC (makespan)
        bits_path = frontier[best_key]
        # recompute exact (unrounded) makespan and memory for reporting
        stages = [self._chunk_stage_times(chunks[g], bits_path[g])[:3] for g in range(n_chunks)]
        makespan = _flow_shop_makespan(stages) + n_chunks * self.cost.per_chunk_overhead_us
        peak_mem = sum(self._chunk_stage_times(chunks[g], bits_path[g])[3] for g in range(n_chunks))
        return Schedule(
            bitwidths=bits_path,
            chunk_factor=self.chunk_factor,
            makespan_us=makespan,
            peak_mem_bytes=peak_mem,
        )

    @staticmethod
    def _pareto_prune(states: dict[tuple, list]) -> dict[tuple, list]:
        """Drop states dominated on all of (fA, fX, fC, mem)."""
        items = list(states.items())
        keep = {}
        for i, (ki, vi) in enumerate(items):
            dominated = False
            for j, (kj, _) in enumerate(items):
                if i == j:
                    continue
                if all(kj[d] <= ki[d] for d in range(4)) and any(
                    kj[d] < ki[d] for d in range(4)
                ):
                    dominated = True
                    break
            if not dominated:
                keep[ki] = vi
        return keep

    # -- brute force (verification only) -----------------------------------
    def brute_force(
        self,
        layers: list[LayerProfile],
        memory_budget_bytes: float = float("inf"),
        bit_floor: list[int] | None = None,
    ) -> Schedule:
        """Exhaustive optimum over all per-chunk bit-width assignments.

        Used by the test suite to certify :meth:`schedule` on small instances.
        """
        import itertools

        chunks = self._aggregate_chunks(layers)
        n_chunks = len(chunks)
        if bit_floor is None:
            chunk_floor = [min(self.bit_set)] * n_chunks
        else:
            chunk_floor = []
            for i in range(0, len(layers), self.chunk_factor):
                window = bit_floor[i : i + self.chunk_factor]
                chunk_floor.append(max(window) if window else min(self.bit_set))

        best = None
        for combo in itertools.product(self.bit_set, repeat=n_chunks):
            if any(combo[g] < chunk_floor[g] for g in range(n_chunks)):
                continue
            stages, mem = [], 0.0
            for g in range(n_chunks):
                a, x, c, dm = self._chunk_stage_times(chunks[g], combo[g])
                stages.append((a, x, c))
                mem += dm
            if mem > memory_budget_bytes:
                continue
            mk = _flow_shop_makespan(stages) + n_chunks * self.cost.per_chunk_overhead_us
            if best is None or mk < best[0]:
                best = (mk, list(combo), mem)
        if best is None:
            raise ValueError("No feasible schedule under brute force.")
        return Schedule(
            bitwidths=best[1],
            chunk_factor=self.chunk_factor,
            makespan_us=best[0],
            peak_mem_bytes=best[2],
        )
