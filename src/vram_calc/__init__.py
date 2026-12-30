"""Exact LLM training and inference VRAM calculator."""

from .calculator import GIB, MIB, MemoryBreakdown, VRAMRequest, calculate_vram, evaluate_gpu_fit
from .catalog import GPU_CATALOG, MODEL_CATALOG, GPUSpec, ModelConfig, get_gpu, get_model

__all__ = [
    "GIB",
    "GPU_CATALOG",
    "GPUSpec",
    "MIB",
    "MODEL_CATALOG",
    "MemoryBreakdown",
    "ModelConfig",
    "VRAMRequest",
    "calculate_vram",
    "evaluate_gpu_fit",
    "get_gpu",
    "get_model",
]
__version__ = "0.1.0"
