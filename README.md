# StreamKV

Co-scheduling of KV-cache compression and inter-GPU communication for multi-GPU
LLM inference.

## What's this about?

During autoregressive decoding the KV cache has to be compressed, moved across
NVLink/PCIe, and consumed by attention. These stages form a pipeline, and the
catch is that they are coupled: compressing harder shrinks the transfer but adds
compute, which shifts where the bottleneck sits. Picking a per-layer bit-width
without knowing the communication schedule (or vice versa) leaves performance on
the table.

StreamKV treats the two as one problem. An offline step calibrates a per-layer
bit-width prior from layer sensitivity; at run time a dynamic-programming
scheduler picks the final per-layer bit-widths and the streaming schedule that
minimize the pipelined step latency under a memory budget, and a small runtime
runs compression, NCCL transfer and fused dequantize-attention on three CUDA
streams so they overlap.

## Layout

```
src/streamkv/
  cost_model.py   per-layer compression/transfer/attention cost model
  quant.py        group-wise KV quantization (independent key/value bit-widths)
  scheduler.py    dynamic-programming co-scheduler (+ brute-force verifier)
  controller.py   adaptive bitrate controller (REINFORCE, label-free guardrail)
  calibration.py  offline differentiable calibration (STE, Gumbel-Softmax)
  sensitivity.py  layer sensitivity, attention distortion
  runtime.py      asynchronous multi-stream runtime
  simulator.py    pipeline simulator on top of the cost model
  metrics.py      overlap efficiency, speedup, parallel efficiency
configs/          YAML configs for the experiments
scripts/          entry points (scheduler, controller training, GPU benchmark)
experiments/      reproduction scripts that emit CSVs/figures
tests/            unit tests
```



## Getting started

### Prerequisites
- Python 3.8+
- PyTorch 2.1+ (CPU is enough for the scheduler/analysis; a GPU is needed for the
  runtime benchmark, multiple GPUs for the NCCL path)

### Installation
```bash
git clone https://github.com/vectorlab5/StreamKV.git
cd StreamKV
pip install -r requirements.txt
```

## Usage

### Calibrate a prior and run the scheduler
```bash
python scripts/run_scheduler.py --config configs/default.yaml
```
Prints the calibrated per-layer prior, the quality floor, and the scheduled
per-layer bit-widths with the resulting pipelined step latency.

### Reproduce the analysis experiments (no cluster needed)
```bash
bash scripts/run_all.sh
```
This runs the cost-model validation, scheduler-overhead, chunk-size sensitivity
and ablation experiments on the cost model and simulator, writing results to
`experiments/results/`. These are the scheduling-side results; they run on CPU.

### Benchmark the runtime on real hardware
```bash
# single GPU
python scripts/benchmark_runtime.py --model llama2-13b --steps 50
# two GPUs over NCCL
torchrun --nproc_per_node=2 scripts/benchmark_runtime.py --model llama2-13b
```
The end-to-end throughput/latency numbers require real multi-GPU hardware; this
script measures the multi-stream runtime directly.

### Tests
```bash
pytest -q
```
The scheduler tests certify the dynamic program against brute-force search; the
quantizer, calibration, controller and cost-model tests check the rest.

## A note on reproducibility

The scheduler, cost model and simulator are deterministic and run anywhere, so
the scheduling, validation, overhead and ablation experiments reproduce on a
laptop. The cost-model validation script compares the analytical prediction
against a wall-clock time produced by the simulator's measurement emulation; to
validate against your own hardware, swap in timings from
`scripts/benchmark_runtime.py`. Set `seed: 42` (the default) for repeatable runs.

## Common issues

**No CUDA device?** Everything except `benchmark_runtime.py` runs on CPU. The
runtime falls back to a single-device reference path.

**Scheduler feels slow on an 80-layer model?** Increase `chunk_factor` (it
reduces the number of super-layers the DP reasons over).

## License
MIT. See [LICENSE](LICENSE).
