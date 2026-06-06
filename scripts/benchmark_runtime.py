"""Multi-GPU runtime benchmark.

Exercises the asynchronous multi-stream runtime on real hardware and reports the
measured per-step latency. Requires at least one CUDA device; with a
torch.distributed process group of >= 2 ranks it uses NCCL point-to-point
transfers between a producer and a consumer GPU.

Single GPU:
    python scripts/benchmark_runtime.py --model llama2-13b --steps 50

Two GPUs (NCCL):
    torchrun --nproc_per_node=2 scripts/benchmark_runtime.py --model llama2-13b
"""

from __future__ import annotations

import argparse
import os
import time

import _bootstrap  # noqa: F401

import torch

from streamkv.profiles import MODEL_SPECS
from streamkv.runtime import StreamKVRuntime
from streamkv.utils import get_logger, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llama2-13b", choices=list(MODEL_SPECS))
    ap.add_argument("--seq", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=2)
    ap.add_argument("--steps", type=int, default=50)
    args = ap.parse_args()

    set_seed(42)
    log = get_logger()
    spec = MODEL_SPECS[args.model]
    num_layers, dim = spec["layers"], spec["dim"]

    if "RANK" in os.environ and torch.cuda.is_available():
        torch.distributed.init_process_group(backend="nccl")
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        device = f"cuda:{local_rank}"
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    rt = StreamKVRuntime(chunk_factor=args.chunk, device=device)
    head_dim = 128
    n_heads = dim // head_dim
    layer_kv = [
        (
            torch.randn(args.batch, n_heads, args.seq, head_dim, device=device, dtype=torch.float16),
            torch.randn(args.batch, n_heads, args.seq, head_dim, device=device, dtype=torch.float16),
        )
        for _ in range(num_layers)
    ]
    queries = [torch.randn(args.batch, n_heads, 1, head_dim, device=device, dtype=torch.float16) for _ in range(num_layers)]

    def attention_fn(q, k, v):
        return torch.nn.functional.scaled_dot_product_attention(q.float(), k.float(), v.float())

    bits = [args.bits] * num_layers
    rt.run_step(layer_kv, bits, queries, attention_fn)  # warm up
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(args.steps):
        rt.run_step(layer_kv, bits, queries, attention_fn)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    per_step_ms = (time.perf_counter() - t0) / args.steps * 1000.0
    log.info("device=%s model=%s per-step latency=%.2f ms", device, args.model, per_step_ms)


if __name__ == "__main__":
    main()
