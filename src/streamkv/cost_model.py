"""Analytical cost model for the compression--communication pipeline.

The scheduler reasons over three per-layer stage latencies:

    t_c(l, b)  compression (quantization) time
    t_x(l, b)  inter-GPU transfer time over NVLink/PCIe
    t_a(l)     attention (consume) time, independent of b

For quantization-based compression f_c is approximately linear in the number of
processed elements, so t_c is modelled as a fixed launch cost plus a term linear
in n*d. The transfer time is the compressed payload divided by interconnect
bandwidth, plus a per-call NCCL launch overhead. These are the terms the
validation experiment checks against measured wall-clock time.

All times are in microseconds.
"""

from __future__ import annotations

from dataclasses import dataclass, field

BIT_WIDTHS: tuple[int, ...] = (2, 3, 4, 6, 8)
FP16_BITS = 16


@dataclass
class LayerProfile:
    """Static description of one transformer layer for cost estimation."""

    seq: int           # sequence length n
    dim: int           # hidden dimension d (per tensor-parallel shard)
    attn_time_us: float  # measured attention/consume time t_a (bit-width independent)


@dataclass
class CostModel:
    """Parameters of the analytical cost model.

    Defaults reflect an NVLink-class A100 node. ``nccl_launch_us`` is the
    per-call overhead (~35 us); ``quant_launch_us`` is the
    fixed kernel-launch component of compression.
    """

    bandwidth_gbps: float = 600.0        # gamma, NVLink bytes/s in GB/s
    nccl_launch_us: float = 35.0         # per-call NCCL launch overhead
    quant_launch_us: float = 8.0         # fixed quantization launch cost
    quant_throughput_gbps: float = 1200.0  # effective quantizer throughput
    per_chunk_overhead_us: float = 2.5   # host enqueue + group-call setup per chunk
    group_size: int = 32
    residual_len: int = 128

    def _payload_bytes(self, seq: int, dim: int, bits: int) -> float:
        """Compressed payload (keys+values) for one layer at ``bits`` bit-width."""
        body = max(seq - self.residual_len, 0)
        groups = (dim + self.group_size - 1) // self.group_size
        if bits >= FP16_BITS:
            per_tensor = body * dim * FP16_BITS
        else:
            per_tensor = body * dim * bits + body * groups * 2 * FP16_BITS
        per_tensor += min(self.residual_len, seq) * dim * FP16_BITS
        return 2.0 * per_tensor / 8.0  # factor 2: keys and values

    def compression_time_us(self, layer: LayerProfile, bits: int) -> float:
        """t_c(l, b): linear-in-elements quantization time.

        FP16 (bits >= 16) means no compression, so t_c is zero.
        """
        if bits >= FP16_BITS:
            return 0.0
        elements = 2.0 * layer.seq * layer.dim  # keys + values
        bytes_processed = elements * FP16_BITS / 8.0
        transfer = bytes_processed / (self.quant_throughput_gbps * 1e9) * 1e6
        return self.quant_launch_us + transfer

    def transfer_time_us(self, layer: LayerProfile, bits: int) -> float:
        """t_x(l, b): payload / bandwidth + launch overhead."""
        payload = self._payload_bytes(layer.seq, layer.dim, bits)
        wire = payload / (self.bandwidth_gbps * 1e9) * 1e6
        return self.nccl_launch_us + wire

    def attention_time_us(self, layer: LayerProfile) -> float:
        """t_a(l): attention/consume time, independent of bit-width."""
        return layer.attn_time_us

    def stage_latencies(self, layer: LayerProfile, bits: int) -> tuple[float, float, float]:
        """Return (t_c, t_x, t_a) for a layer at a given bit-width."""
        return (
            self.compression_time_us(layer, bits),
            self.transfer_time_us(layer, bits),
            self.attention_time_us(layer),
        )

    def sequential_step_us(self, layers, bitwidths) -> float:
        """End-to-end latency with no overlap: sum of all stages."""
        total = 0.0
        for layer, b in zip(layers, bitwidths):
            tc, tx, ta = self.stage_latencies(layer, b)
            total += tc + tx + ta
        return total

    def pipelined_step_us(self, layers, bitwidths, sync_us: float = 8.5) -> float:
        """End-to-end latency under ideal three-stage overlap.

        Bounded by the slowest aggregate stage plus a synchronization term.
        """
        sum_c = sum_x = sum_a = 0.0
        for layer, b in zip(layers, bitwidths):
            tc, tx, ta = self.stage_latencies(layer, b)
            sum_c += tc
            sum_x += tx
            sum_a += ta
        return max(sum_c, sum_x, sum_a) + sync_us


@dataclass
class ProfiledCostTable:
    """Cost tables keyed by (layer index, bit-width), as produced by the
    single-layer microbenchmark. Wraps a :class:`CostModel` so the
    scheduler and simulator consume identical numbers."""

    layers: list = field(default_factory=list)
    model: CostModel = field(default_factory=CostModel)

    def table(self, bits_set=BIT_WIDTHS):
        out = {}
        for i, layer in enumerate(self.layers):
            for b in bits_set:
                out[(i, b)] = self.model.stage_latencies(layer, b)
        return out
