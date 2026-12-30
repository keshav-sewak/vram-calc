"""Verified model architecture configurations and GPU hardware profiles."""

from dataclasses import asdict, dataclass
from typing import Dict, Optional


@dataclass(frozen=True)
class ModelConfig:
    """Transformer architectural hyperparameters matching Hugging Face config.json."""

    id: str
    name: str
    family: str
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    intermediate_size: int
    vocab_size: int
    tie_word_embeddings: bool = False
    qkv_bias: bool = False
    head_dim: Optional[int] = None
    max_position_embeddings: int = 32768

    @property
    def effective_head_dim(self) -> int:
        if self.head_dim is not None:
            return self.head_dim
        return self.hidden_size // self.num_attention_heads

    def to_dict(self) -> Dict[str, object]:
        data = asdict(self)
        data["effective_head_dim"] = self.effective_head_dim
        return data


@dataclass(frozen=True)
class GPUSpec:
    """GPU hardware capacity and bandwidth characteristics."""

    id: str
    name: str
    vram_gb: float
    usable_vram_gb: float
    fp16_tflops: float
    bandwidth_gb_s: float
    tier: str

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


# Architectural parameters verified from official Hugging Face config.json files.
MODEL_CATALOG: Dict[str, ModelConfig] = {
    "qwen-2.5-0.5b": ModelConfig(
        id="qwen-2.5-0.5b",
        name="Qwen2.5-0.5B",
        family="Qwen2.5",
        hidden_size=896,
        num_hidden_layers=24,
        num_attention_heads=14,
        num_key_value_heads=2,
        intermediate_size=4864,
        vocab_size=151936,
        tie_word_embeddings=True,
        qkv_bias=True,
        max_position_embeddings=32768,
    ),
    "llama-3.2-1b": ModelConfig(
        id="llama-3.2-1b",
        name="Llama-3.2-1B",
        family="Llama 3.2",
        hidden_size=2048,
        num_hidden_layers=16,
        num_attention_heads=32,
        num_key_value_heads=8,
        intermediate_size=8192,
        vocab_size=128256,
        tie_word_embeddings=True,
        qkv_bias=False,
        max_position_embeddings=131072,
    ),
    "llama-3.2-3b": ModelConfig(
        id="llama-3.2-3b",
        name="Llama-3.2-3B",
        family="Llama 3.2",
        hidden_size=3072,
        num_hidden_layers=28,
        num_attention_heads=24,
        num_key_value_heads=8,
        intermediate_size=8192,
        vocab_size=128256,
        tie_word_embeddings=True,
        qkv_bias=False,
        max_position_embeddings=131072,
    ),
    "qwen-2.5-3b": ModelConfig(
        id="qwen-2.5-3b",
        name="Qwen2.5-3B",
        family="Qwen2.5",
        hidden_size=2048,
        num_hidden_layers=36,
        num_attention_heads=16,
        num_key_value_heads=2,
        intermediate_size=11008,
        vocab_size=151936,
        tie_word_embeddings=True,
        qkv_bias=True,
        max_position_embeddings=32768,
    ),
    "qwen-2.5-7b": ModelConfig(
        id="qwen-2.5-7b",
        name="Qwen2.5-7B",
        family="Qwen2.5",
        hidden_size=3584,
        num_hidden_layers=28,
        num_attention_heads=28,
        num_key_value_heads=4,
        intermediate_size=18944,
        vocab_size=152064,
        tie_word_embeddings=False,
        qkv_bias=True,
        max_position_embeddings=131072,
    ),
    "mistral-7b-v0.3": ModelConfig(
        id="mistral-7b-v0.3",
        name="Mistral-7B-v0.3",
        family="Mistral",
        hidden_size=4096,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=8,
        intermediate_size=14336,
        vocab_size=32768,
        tie_word_embeddings=False,
        qkv_bias=False,
        max_position_embeddings=32768,
    ),
    "llama-3.1-8b": ModelConfig(
        id="llama-3.1-8b",
        name="Llama-3.1-8B",
        family="Llama 3.1",
        hidden_size=4096,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=8,
        intermediate_size=14336,
        vocab_size=128256,
        tie_word_embeddings=False,
        qkv_bias=False,
        max_position_embeddings=131072,
    ),
    "qwen-2.5-14b": ModelConfig(
        id="qwen-2.5-14b",
        name="Qwen2.5-14B",
        family="Qwen2.5",
        hidden_size=5120,
        num_hidden_layers=48,
        num_attention_heads=40,
        num_key_value_heads=8,
        intermediate_size=13824,
        vocab_size=152064,
        tie_word_embeddings=False,
        qkv_bias=True,
        max_position_embeddings=131072,
    ),
    "qwen-2.5-32b": ModelConfig(
        id="qwen-2.5-32b",
        name="Qwen2.5-32B",
        family="Qwen2.5",
        hidden_size=5120,
        num_hidden_layers=64,
        num_attention_heads=40,
        num_key_value_heads=8,
        intermediate_size=27648,
        vocab_size=152064,
        tie_word_embeddings=False,
        qkv_bias=True,
        max_position_embeddings=131072,
    ),
    "llama-3.1-70b": ModelConfig(
        id="llama-3.1-70b",
        name="Llama-3.1-70B",
        family="Llama 3.1",
        hidden_size=8192,
        num_hidden_layers=80,
        num_attention_heads=64,
        num_key_value_heads=8,
        intermediate_size=28672,
        vocab_size=128256,
        tie_word_embeddings=False,
        qkv_bias=False,
        max_position_embeddings=131072,
    ),
}

# Note: 16 GB cards typically expose ~15.0 GiB (16.1 GB) or ~14.74 GiB usable VRAM under CUDA/Colab.
GPU_CATALOG: Dict[str, GPUSpec] = {
    "t4-16gb": GPUSpec(
        id="t4-16gb",
        name="NVIDIA T4 (16 GB)",
        vram_gb=16.0,
        usable_vram_gb=15.0,
        fp16_tflops=65.0,
        bandwidth_gb_s=300.0,
        tier="Free Cloud / Colab",
    ),
    "rtx-4090-24gb": GPUSpec(
        id="rtx-4090-24gb",
        name="NVIDIA RTX 4090 (24 GB)",
        vram_gb=24.0,
        usable_vram_gb=23.6,
        fp16_tflops=165.2,
        bandwidth_gb_s=1008.0,
        tier="Consumer / Prosumer",
    ),
    "l4-24gb": GPUSpec(
        id="l4-24gb",
        name="NVIDIA L4 (24 GB)",
        vram_gb=24.0,
        usable_vram_gb=22.5,
        fp16_tflops=121.0,
        bandwidth_gb_s=300.0,
        tier="Cloud Inference",
    ),
    "a10g-24gb": GPUSpec(
        id="a10g-24gb",
        name="NVIDIA A10G (24 GB)",
        vram_gb=24.0,
        usable_vram_gb=22.5,
        fp16_tflops=125.0,
        bandwidth_gb_s=600.0,
        tier="Cloud Workhorse",
    ),
    "a100-40gb": GPUSpec(
        id="a100-40gb",
        name="NVIDIA A100 (40 GB)",
        vram_gb=40.0,
        usable_vram_gb=39.5,
        fp16_tflops=312.0,
        bandwidth_gb_s=1555.0,
        tier="Datacenter",
    ),
    "a100-80gb": GPUSpec(
        id="a100-80gb",
        name="NVIDIA A100 (80 GB)",
        vram_gb=80.0,
        usable_vram_gb=79.2,
        fp16_tflops=312.0,
        bandwidth_gb_s=2039.0,
        tier="Datacenter",
    ),
    "h100-80gb": GPUSpec(
        id="h100-80gb",
        name="NVIDIA H100 (80 GB)",
        vram_gb=80.0,
        usable_vram_gb=79.2,
        fp16_tflops=989.0,
        bandwidth_gb_s=3350.0,
        tier="Frontier",
    ),
}


def get_model(model_id: str) -> ModelConfig:
    """Resolve a model preset by case-insensitive ID or display name."""
    key = model_id.strip().lower()
    if key in MODEL_CATALOG:
        return MODEL_CATALOG[key]
    for model in MODEL_CATALOG.values():
        if model.name.lower() == key:
            return model
    available = ", ".join(MODEL_CATALOG.keys())
    raise KeyError(f"Unknown model '{model_id}'. Available presets: {available}")


def get_gpu(gpu_id: str) -> GPUSpec:
    """Resolve a GPU hardware preset by case-insensitive ID."""
    key = gpu_id.strip().lower()
    if key in GPU_CATALOG:
        return GPU_CATALOG[key]
    available = ", ".join(GPU_CATALOG.keys())
    raise KeyError(f"Unknown GPU '{gpu_id}'. Available presets: {available}")
