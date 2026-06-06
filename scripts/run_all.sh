#!/bin/bash
# Reproduce the analysis-side results in one command. These run on CPU and need
# no GPU cluster: they exercise the cost model, scheduler, and simulator behind
# the scheduling, validation, overhead and ablation results.
#
# The hardware throughput/latency tables additionally require real multi-GPU
# runs via scripts/benchmark_runtime.py (see README).
set -e
cd "$(dirname "$0")/.."

echo "=== Offline calibration + DP schedule ==="
python scripts/run_scheduler.py --config configs/default.yaml

echo "=== Cost-model validation ==="
python experiments/exp_cost_model_validation.py

echo "=== DP scheduler overhead ==="
python experiments/exp_scheduler_overhead.py

echo "=== Chunk-size sensitivity ==="
python experiments/exp_chunk_sensitivity.py

echo "=== Component ablation ==="
python experiments/exp_ablation.py

echo "=== Adaptive bitrate controller training ==="
python scripts/train_controller.py --config configs/default.yaml --epochs 150

echo "=== All analysis experiments completed. Results in experiments/results/ ==="
