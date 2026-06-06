"""StreamKV: overlap-aware compression--communication co-scheduling for
multi-GPU LLM inference.

Modules:

    cost_model.py   per-layer compression and transfer cost model
    quant.py        group-wise KV quantization (independent key/value bit-widths)
    scheduler.py    dynamic-programming co-scheduler
    controller.py   adaptive bitrate controller + guardrail
    calibration.py  offline differentiable calibration (STE/Gumbel)
    sensitivity.py  layer-wise sensitivity and attention distortion
    runtime.py      asynchronous multi-stream runtime
    simulator.py    pipeline simulator built on the cost model
    metrics.py      overlap efficiency, speedup, parallel efficiency
"""

from .cost_model import CostModel, LayerProfile, BIT_WIDTHS
from .quant import quantize_kv, dequantize_kv, kv_footprint_bytes
from .scheduler import DPScheduler, Schedule
from .controller import AdaptiveBitrateController, Context
from .metrics import overlap_efficiency, speedup, parallel_efficiency

__all__ = [
    "CostModel",
    "LayerProfile",
    "BIT_WIDTHS",
    "quantize_kv",
    "dequantize_kv",
    "kv_footprint_bytes",
    "DPScheduler",
    "Schedule",
    "AdaptiveBitrateController",
    "Context",
    "overlap_efficiency",
    "speedup",
    "parallel_efficiency",
]

__version__ = "0.1.0"
