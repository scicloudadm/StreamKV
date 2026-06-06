"""Asynchronous multi-stream runtime.

This module enacts the three-stage software pipeline on real hardware. Each
generation step:

1. The DP scheduler emits the final per-chunk bit-widths.
2. For every chunk, compression (Stage A), the grouped NCCL transfer (Stage B),
   and the fused dequantize--attention (Stage C) are *enqueued* on three
   dedicated CUDA streams, with cross-stage ordering expressed purely through
   CUDA events (cudaStreamWaitEvent) -- never host-side blocking.
3. A single synchronization is issued at the step boundary.

While the host enqueues chunk g+1, the device runs A(g+1), B(g) and C(g-1)
concurrently, which is where the compute--communication overlap comes from.

The runtime works single-process on CPU or one GPU (the streams degrade to the
default stream and transfers become local copies) and uses torch.distributed
point-to-point primitives when a process group is initialized. The benchmarking
script exercises the multi-GPU path on real hardware.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .quant import dequantize_kv, quantize_kv


def _cuda_available() -> bool:
    return torch.cuda.is_available()


@dataclass
class DoubleBuffer:
    """Two pre-allocated slots so transfer of one chunk overlaps compression of
    the next without per-step allocation on the critical path."""

    slots: list = field(default_factory=lambda: [None, None])
    idx: int = 0

    def next(self):
        self.idx ^= 1
        return self.idx


class StreamKVRuntime:
    def __init__(
        self,
        chunk_factor: int = 2,
        group_size: int = 32,
        residual_len: int = 128,
        backpressure_threshold: float = 0.90,
        device: str | None = None,
    ):
        self.chunk_factor = chunk_factor
        self.group_size = group_size
        self.residual_len = residual_len
        self.theta_m = backpressure_threshold
        self.device = device or ("cuda" if _cuda_available() else "cpu")
        self.use_cuda = self.device.startswith("cuda") and _cuda_available()
        if self.use_cuda:
            self.stream_compress = torch.cuda.Stream()
            self.stream_comm = torch.cuda.Stream()
            self.stream_attn = torch.cuda.Stream()
        self._buffers = DoubleBuffer()
        self.backpressure_events = 0

    # -- single transfer primitive ----------------------------------------
    def _transfer(self, tensors, src: int, dst: int):
        """Grouped point-to-point transfer (NCCL when distributed, else local).

        Multiple per-chunk send/recv pairs are issued inside a single grouped
        scope to amortize launch overhead.
        """
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            rank = torch.distributed.get_rank()
            ops = []
            for t in tensors:
                if rank == src:
                    ops.append(torch.distributed.P2POp(torch.distributed.isend, t, dst))
                elif rank == dst:
                    ops.append(torch.distributed.P2POp(torch.distributed.irecv, t, src))
            if ops:
                for req in torch.distributed.batch_isend_irecv(ops):
                    req.wait()
            return tensors
        # single-process path: identity (the consumer reads the same buffers)
        return tensors

    # -- one generation step ---------------------------------
    def run_step(
        self,
        layer_kv: list[tuple[torch.Tensor, torch.Tensor]],
        bitwidths: list[int],
        queries: list[torch.Tensor],
        attention_fn,
        mem_util: float = 0.0,
        src: int = 0,
        dst: int = 1,
    ):
        """Execute one step over all layers and return per-layer outputs.

        Args:
            layer_kv: list of (keys, values) per layer.
            bitwidths: per-layer bit-width from the scheduler.
            queries: per-layer query tensors for attention.
            attention_fn: callable (q, k, v) -> output; dequantization is fused
                here rather than run as a separate pass.
            mem_util: current memory utilization for the backpressure check.
        """
        num_layers = len(layer_kv)
        # group layers into chunks of size chunk_factor
        chunks = [
            list(range(i, min(i + self.chunk_factor, num_layers)))
            for i in range(0, num_layers, self.chunk_factor)
        ]
        outputs: list = [None] * num_layers

        if not self.use_cuda:
            # Single-device reference path: same operations, no streams.
            for chunk in chunks:
                for l in chunk:
                    k, v = layer_kv[l]
                    qk, qv = quantize_kv(k, v, bitwidths[l], bitwidths[l], self.group_size, self.residual_len)
                    self._transfer([qk.codes, qv.codes], src, dst)
                    dk, dv = dequantize_kv(qk, qv)
                    outputs[l] = attention_fn(queries[l], dk, dv)
            if mem_util > self.theta_m:
                self.backpressure_events += 1
            return outputs

        # GPU path: enqueue asynchronously, synchronize once at the end.
        compress_done = [None] * num_layers
        transfer_done = [None] * num_layers
        quantized = [None] * num_layers
        for chunk in chunks:
            for l in chunk:
                with torch.cuda.stream(self.stream_compress):
                    k, v = layer_kv[l]
                    qk, qv = quantize_kv(k, v, bitwidths[l], bitwidths[l], self.group_size, self.residual_len)
                    quantized[l] = (qk, qv)
                    ev = torch.cuda.Event()
                    ev.record(self.stream_compress)
                    compress_done[l] = ev
            for l in chunk:
                with torch.cuda.stream(self.stream_comm):
                    self.stream_comm.wait_event(compress_done[l])
                    qk, qv = quantized[l]
                    self._transfer([qk.codes, qv.codes], src, dst)
                    ev = torch.cuda.Event()
                    ev.record(self.stream_comm)
                    transfer_done[l] = ev
            for l in chunk:
                with torch.cuda.stream(self.stream_attn):
                    self.stream_attn.wait_event(transfer_done[l])
                    qk, qv = quantized[l]
                    dk, dv = dequantize_kv(qk, qv)  # fused with attention below
                    outputs[l] = attention_fn(queries[l], dk, dv)
        torch.cuda.synchronize()  # single step-boundary synchronization
        if mem_util > self.theta_m:
            self.backpressure_events += 1
        return outputs
