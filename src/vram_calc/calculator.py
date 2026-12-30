"""First-principles GPU memory calculation engine for Transformer LLMs."""

from dataclasses import asdict, dataclass
from typing import Dict, List, Literal, Optional, Tuple

from .catalog import GPU_CATALOG, GPUSpec, ModelConfig

PrecisionType = Literal["fp32", "fp16", "bf16", "int8", "int4"]
ModeType = Literal["inference", "lora", "qlora", "full_ft"]
OptimizerType = Literal["adamw_fp32", "adamw_8bit", "sgd"]
KVPrecisionType = Literal["fp32", "fp16", "bf16", "fp8", "int8", "int4"]
LoraTargetType = Literal["qkv_o", "all_linear"]

GIB = 1024**3
MIB = 1024**2

PRECISION_BYTES: Dict[str, float] = {
    "fp32": 4.0,
    "fp16": 2.0,
    "bf16": 2.0,
    "int8": 1.0,
    "int4": 0.5,
}

KV_PRECISION_BYTES: Dict[str, float] = {
    "fp32": 4.0,
    "fp16": 2.0,
    "bf16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "int4": 0.5,
}


@dataclass(frozen=True)
class ParameterBreakdown:
    """Exact architectural parameter counts."""

    linear_params: int
    embedding_params: int
    norm_params: int
    bias_params: int
    total_params: int


@dataclass(frozen=True)
class VRAMRequest:
    """Configuration for a single VRAM estimation query."""

    model: ModelConfig
    precision: PrecisionType = "fp16"
    mode: ModeType = "inference"
    batch_size: int = 1
    seq_len: int = 2048
    kv_precision: Optional[KVPrecisionType] = None
    lora_rank: int = 16
    lora_targets: LoraTargetType = "all_linear"
    optimizer: OptimizerType = "adamw_fp32"
    gradient_checkpointing: bool = False
    flash_attention: bool = True
    quant_group_size: int = 128
    cuda_overhead_gb: float = 0.85

    def __post_init__(self) -> None:
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if self.seq_len < 1:
            raise ValueError("seq_len must be >= 1")
        if self.lora_rank < 1:
            raise ValueError("lora_rank must be >= 1")
        if self.quant_group_size < 16:
            raise ValueError("quant_group_size must be >= 16")
        if self.cuda_overhead_gb < 0:
            raise ValueError("cuda_overhead_gb must be >= 0")
        if self.precision not in PRECISION_BYTES:
            raise ValueError(f"Unsupported precision: {self.precision}")
        if self.mode not in ("inference", "lora", "qlora", "full_ft"):
            raise ValueError(f"Unsupported mode: {self.mode}")
        if self.optimizer not in ("adamw_fp32", "adamw_8bit", "sgd"):
            raise ValueError(f"Unsupported optimizer: {self.optimizer}")
        if self.lora_targets not in ("qkv_o", "all_linear"):
            raise ValueError(f"Unsupported lora_targets: {self.lora_targets}")
        if self.kv_precision is not None and self.kv_precision not in KV_PRECISION_BYTES:
            raise ValueError(f"Unsupported kv_precision: {self.kv_precision}")


@dataclass(frozen=True)
class GPUFitVerdict:
    """Compatibility verdict against a target GPU."""

    gpu_id: str
    gpu_name: str
    vram_gb: float
    usable_vram_gb: float
    total_required_gb: float
    utilization_pct: float
    headroom_gb: float
    status: Literal["FITS", "TIGHT", "OOM"]
    tier: str


@dataclass(frozen=True)
class MemoryBreakdown:
    """Detailed byte-level and GiB-level VRAM breakdown."""

    model_name: str
    precision: str
    mode: str
    total_params: int
    trainable_params: int
    trainable_pct: float
    weights_bytes: int
    lora_adapters_bytes: int
    kv_cache_bytes: int
    activations_bytes: int
    gradients_bytes: int
    optimizer_bytes: int
    theoretical_tensor_bytes: int
    cuda_overhead_bytes: int
    total_bytes: int
    gpu_verdicts: Tuple[GPUFitVerdict, ...]
    notes: Tuple[str, ...]

    @property
    def total_gib(self) -> float:
        return self.total_bytes / GIB

    @property
    def theoretical_tensor_gib(self) -> float:
        return self.theoretical_tensor_bytes / GIB

    def to_dict(self) -> Dict[str, object]:
        def to_gib(num_bytes: int) -> float:
            return round(num_bytes / GIB, 4)

        return {
            "model_name": self.model_name,
            "precision": self.precision,
            "mode": self.mode,
            "total_params": self.total_params,
            "trainable_params": self.trainable_params,
            "trainable_pct": round(self.trainable_pct, 4),
            "components_bytes": {
                "weights": self.weights_bytes,
                "lora_adapters": self.lora_adapters_bytes,
                "kv_cache": self.kv_cache_bytes,
                "activations": self.activations_bytes,
                "gradients": self.gradients_bytes,
                "optimizer": self.optimizer_bytes,
                "theoretical_tensors": self.theoretical_tensor_bytes,
                "cuda_overhead": self.cuda_overhead_bytes,
                "total": self.total_bytes,
            },
            "components_gib": {
                "weights": to_gib(self.weights_bytes),
                "lora_adapters": to_gib(self.lora_adapters_bytes),
                "kv_cache": to_gib(self.kv_cache_bytes),
                "activations": to_gib(self.activations_bytes),
                "gradients": to_gib(self.gradients_bytes),
                "optimizer": to_gib(self.optimizer_bytes),
                "theoretical_tensors": to_gib(self.theoretical_tensor_bytes),
                "cuda_overhead": to_gib(self.cuda_overhead_bytes),
                "total": to_gib(self.total_bytes),
            },
            "gpu_verdicts": [asdict(v) for v in self.gpu_verdicts],
            "notes": list(self.notes),
        }


def count_parameters(model: ModelConfig) -> ParameterBreakdown:
    """Count exact parameters by layer role (linear, embedding, norm, bias)."""
    d = model.hidden_size
    d_ff = model.intermediate_size
    L = model.num_hidden_layers
    h_q = model.num_attention_heads
    h_kv = model.num_key_value_heads
    d_h = model.effective_head_dim
    V = model.vocab_size

    q_dim = h_q * d_h
    kv_dim = h_kv * d_h

    attn_linear_per_layer = d * q_dim + d * kv_dim + d * kv_dim + q_dim * d
    mlp_linear_per_layer = 3 * d * d_ff
    linear_params = L * (attn_linear_per_layer + mlp_linear_per_layer)

    bias_per_layer = (q_dim + 2 * kv_dim) if model.qkv_bias else 0
    bias_params = L * bias_per_layer

    norm_params = L * (2 * d) + d

    embed_tokens = V * d
    lm_head = 0 if model.tie_word_embeddings else (V * d)
    embedding_params = embed_tokens + lm_head

    total_params = linear_params + embedding_params + norm_params + bias_params
    return ParameterBreakdown(
        linear_params=linear_params,
        embedding_params=embedding_params,
        norm_params=norm_params,
        bias_params=bias_params,
        total_params=total_params,
    )


def count_lora_parameters(
    model: ModelConfig,
    rank: int,
    targets: LoraTargetType = "all_linear",
) -> int:
    """Count trainable LoRA adapter parameters across targeted projections."""
    d = model.hidden_size
    d_ff = model.intermediate_size
    L = model.num_hidden_layers
    q_dim = model.num_attention_heads * model.effective_head_dim
    kv_dim = model.num_key_value_heads * model.effective_head_dim

    per_layer = (
        rank * (d + q_dim)
        + rank * (d + kv_dim)
        + rank * (d + kv_dim)
        + rank * (q_dim + d)
    )
    if targets == "all_linear":
        per_layer += 3 * rank * (d + d_ff)
    return L * per_layer


def calculate_weights_bytes(
    params: ParameterBreakdown,
    precision: PrecisionType,
    quant_group_size: int = 128,
) -> int:
    """Compute base model weight memory, keeping embeddings/norms unquantized for INT8/INT4."""
    if precision in ("fp32", "fp16", "bf16"):
        bpe = PRECISION_BYTES[precision]
        return int(round(params.total_params * bpe))

    # Quantized checkpoints (bitsandbytes INT8/NF4, AWQ, GPTQ) keep embeddings, norms, and biases in FP16/BF16.
    non_linear_bytes = (params.embedding_params + params.norm_params + params.bias_params) * 2
    if precision == "int8":
        # 1 byte per linear weight + per-channel/group FP16 scale overhead (~2 bytes per row, approximated cleanly)
        linear_bytes = int(round(params.linear_params * 1.015625))
    elif precision == "int4":
        # 0.5 byte/weight + 2 bytes FP16 scale per group_size weights (or NF4 double-quant overhead)
        scale_overhead_per_param = 2.0 / quant_group_size
        linear_bytes = int(round(params.linear_params * (0.5 + scale_overhead_per_param)))
    else:
        raise ValueError(f"Unsupported precision: {precision}")
    return linear_bytes + non_linear_bytes


def calculate_kv_cache_bytes(
    model: ModelConfig,
    batch_size: int,
    seq_len: int,
    kv_precision: KVPrecisionType = "fp16",
) -> int:
    """Compute KV-cache size: 2 * L * H_kv * d_h * B * S * bytes_per_elem."""
    bpe = KV_PRECISION_BYTES[kv_precision]
    elements = (
        2
        * model.num_hidden_layers
        * model.num_key_value_heads
        * model.effective_head_dim
        * batch_size
        * seq_len
    )
    return int(round(elements * bpe))


def calculate_activations_bytes(req: VRAMRequest) -> int:
    """Estimate peak activation tensors during inference prefill or training backward pass."""
    m = req.model
    B = req.batch_size
    S = req.seq_len
    L = m.num_hidden_layers
    d = m.hidden_size
    d_ff = m.intermediate_size
    h_q = m.num_attention_heads
    h_kv = m.num_key_value_heads
    d_h = m.effective_head_dim
    V = m.vocab_size

    act_bpe = 4 if req.precision == "fp32" else 2

    if req.mode == "inference":
        # Inference stores only transient layer workspace + final logits for last token (or chunked prefill).
        # Prefill materializes transient hidden + MLP buffers for 1 active layer plus attention scores if eager.
        layer_workspace = B * S * (2 * d + 2 * d_ff) * act_bpe
        if not req.flash_attention:
            # Standard attention materializes (B, h_q, S, S) score + probability matrices.
            layer_workspace += B * h_q * S * S * act_bpe
        logits_buffer = B * V * 4  # FP32 cast for next-token sampling
        return int(layer_workspace + logits_buffer)

    # Training pass: saved autograd tensors per layer (Korthikanti et al. / PyTorch SDPA-aligned).
    # Per layer with FlashAttention:
    # - 4 hidden-state tensors (input LN, QKV input, post-attn LN, MLP input): 4 * B * S * d
    # - Q, K, V, O saved for backward SDPA: B * S * (2 * h_q * d_h + 2 * h_kv * d_h)
    # - Softmax log-sum-exp (LSE) in FP32: B * h_q * S * 4
    # - SwiGLU MLP intermediates (gate, up, act*up): 3 * B * S * d_ff
    qkv_o_elements = B * S * (2 * h_q * d_h + 2 * h_kv * d_h)
    hidden_saved = 4 * B * S * d
    mlp_saved = 3 * B * S * d_ff
    per_layer_bytes = (hidden_saved + qkv_o_elements + mlp_saved) * act_bpe + (B * h_q * S * 4)

    if not req.flash_attention:
        # Eager attention saves (B, h_q, S, S) attention weights + dropout mask per layer.
        per_layer_bytes += B * h_q * S * S * (act_bpe + 1)

    # Cross-entropy loss upcasts logits to FP32: (B, S, V) * 4 bytes.
    logits_fp32_bytes = B * S * V * 4

    if req.gradient_checkpointing:
        # Store only boundary residual inputs across L layers + 1 active recomputed layer + logits.
        checkpoint_inputs = L * B * S * d * act_bpe
        return int(checkpoint_inputs + per_layer_bytes + logits_fp32_bytes)

    return int(L * per_layer_bytes + logits_fp32_bytes)


def calculate_training_states(
    trainable_params: int,
    mode: ModeType,
    precision: PrecisionType,
    optimizer: OptimizerType,
) -> Tuple[int, int]:
    """Return (gradients_bytes, optimizer_bytes) for a given training setup."""
    if mode == "inference":
        return 0, 0

    grad_bpe = 4 if precision == "fp32" else 2
    gradients_bytes = trainable_params * grad_bpe

    if optimizer == "sgd":
        # SGD without momentum uses no extra state (with FP32 master copy in mixed precision: 4 bytes).
        opt_bpe = 0 if precision == "fp32" else 4
    elif optimizer == "adamw_8bit":
        # 8-bit m & v (2 bytes) + FP32 master copy if mixed precision (4 bytes).
        opt_bpe = 2 if precision == "fp32" else 6
    else:
        # Standard AdamW FP32: m (4B) + v (4B) + FP32 master copy if mixed precision (4B).
        opt_bpe = 8 if precision == "fp32" else 12

    optimizer_bytes = trainable_params * opt_bpe
    return int(gradients_bytes), int(optimizer_bytes)


def evaluate_gpu_fit(total_bytes: int, gpu: GPUSpec) -> GPUFitVerdict:
    """Assess whether total_bytes fits within a GPU's usable VRAM budget."""
    total_gb = total_bytes / GIB
    utilization_pct = (total_gb / gpu.usable_vram_gb) * 100.0 if gpu.usable_vram_gb > 0 else 999.0
    headroom_gb = gpu.usable_vram_gb - total_gb

    if total_gb <= gpu.usable_vram_gb * 0.85:
        status: Literal["FITS", "TIGHT", "OOM"] = "FITS"
    elif total_gb <= gpu.usable_vram_gb:
        status = "TIGHT"
    else:
        status = "OOM"

    return GPUFitVerdict(
        gpu_id=gpu.id,
        gpu_name=gpu.name,
        vram_gb=gpu.vram_gb,
        usable_vram_gb=gpu.usable_vram_gb,
        total_required_gb=round(total_gb, 2),
        utilization_pct=round(utilization_pct, 1),
        headroom_gb=round(headroom_gb, 2),
        status=status,
        tier=gpu.tier,
    )


def calculate_vram(req: VRAMRequest) -> MemoryBreakdown:
    """Compute complete LLM VRAM requirements and GPU hardware verdicts."""
    params = count_parameters(req.model)
    notes: List[str] = []

    effective_precision: PrecisionType = req.precision
    if req.mode == "qlora" and req.precision != "int4":
        notes.append(
            f"QLoRA typically quantizes frozen base weights to INT4; using requested '{req.precision}'."
        )
    if req.mode == "full_ft" and req.precision in ("int8", "int4"):
        notes.append(
            f"Full fine-tuning is incompatible with quantized '{req.precision}' base weights; "
            "compute reflects BF16/FP16 trainable weights for full_ft realism."
        )
        effective_precision = "bf16"

    weights_bytes = calculate_weights_bytes(
        params, effective_precision, quant_group_size=req.quant_group_size
    )

    lora_adapters_bytes = 0
    if req.mode in ("lora", "qlora"):
        trainable_params = count_lora_parameters(req.model, req.lora_rank, req.lora_targets)
        lora_adapters_bytes = trainable_params * 2  # BF16/FP16 LoRA A/B weights
    elif req.mode == "full_ft":
        trainable_params = params.total_params
    else:
        trainable_params = 0

    if req.mode == "inference":
        kv_prec: KVPrecisionType = req.kv_precision or (
            "fp16" if effective_precision in ("fp16", "bf16", "int8", "int4") else "fp16"
        )
        kv_cache_bytes = calculate_kv_cache_bytes(
            req.model, req.batch_size, req.seq_len, kv_precision=kv_prec
        )
    else:
        # Training uses use_cache=False (no autoregressive KV-cache retained).
        kv_cache_bytes = 0

    activations_bytes = calculate_activations_bytes(req)
    gradients_bytes, optimizer_bytes = calculate_training_states(
        trainable_params, req.mode, effective_precision, req.optimizer
    )

    theoretical_tensor_bytes = (
        weights_bytes
        + lora_adapters_bytes
        + kv_cache_bytes
        + activations_bytes
        + gradients_bytes
        + optimizer_bytes
    )
    cuda_overhead_bytes = int(round(req.cuda_overhead_gb * GIB))
    total_bytes = theoretical_tensor_bytes + cuda_overhead_bytes

    # Diagnostic warnings / engineering hints
    if req.mode in ("lora", "qlora", "full_ft") and not req.gradient_checkpointing:
        act_gib = activations_bytes / GIB
        if act_gib > 4.0:
            notes.append(
                f"Activations take {act_gib:.2f} GiB. Enabling --grad-checkpoint cuts activation memory significantly."
            )
    if req.mode in ("lora", "qlora", "full_ft") and req.model.vocab_size >= 128000:
        logits_gib = (req.batch_size * req.seq_len * req.model.vocab_size * 4) / GIB
        notes.append(
            f"Large vocab ({req.model.vocab_size:,}) FP32 loss logits allocate {logits_gib:.2f} GiB; "
            "chunked cross-entropy (e.g. Liger Kernel) can reduce this peak."
        )
    if not req.flash_attention and req.seq_len >= 4096:
        notes.append(
            "Eager attention materializes O(S^2) scores; FlashAttention/SDPA avoids this quadratic spike."
        )
    if effective_precision == "int4":
        emb_gib = (params.embedding_params * 2) / GIB
        notes.append(
            f"Embeddings + LM head stay in FP16/BF16 ({emb_gib:.2f} GiB) even in INT4 quantization."
        )

    verdicts = tuple(evaluate_gpu_fit(total_bytes, gpu) for gpu in GPU_CATALOG.values())
    trainable_pct = (trainable_params / params.total_params) * 100.0 if params.total_params > 0 else 0.0

    return MemoryBreakdown(
        model_name=req.model.name,
        precision=effective_precision,
        mode=req.mode,
        total_params=params.total_params,
        trainable_params=trainable_params,
        trainable_pct=trainable_pct,
        weights_bytes=weights_bytes,
        lora_adapters_bytes=lora_adapters_bytes,
        kv_cache_bytes=kv_cache_bytes,
        activations_bytes=activations_bytes,
        gradients_bytes=gradients_bytes,
        optimizer_bytes=optimizer_bytes,
        theoretical_tensor_bytes=theoretical_tensor_bytes,
        cuda_overhead_bytes=cuda_overhead_bytes,
        total_bytes=total_bytes,
        gpu_verdicts=verdicts,
        notes=tuple(notes),
    )
