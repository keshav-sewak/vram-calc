"""Benchmark script verifying vram-calc predictions against PyTorch CUDA allocations.

Run on a CUDA machine (e.g., Google Colab T4 or RTX 4090):
    PYTHONPATH=src python3 benchmarks/verify_cuda_memory.py
"""

import sys

try:
    import torch
    import torch.nn as nn
except ImportError:
    print("PyTorch is required to run CUDA memory verification. Install via `pip install torch`.")
    sys.exit(1)

from vram_calc import GIB, MIB, VRAMRequest, calculate_vram
from vram_calc.calculator import calculate_kv_cache_bytes, count_parameters
from vram_calc.catalog import ModelConfig


class ScaledLlamaBlock(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        d = cfg.hidden_size
        q_dim = cfg.num_attention_heads * cfg.effective_head_dim
        kv_dim = cfg.num_key_value_heads * cfg.effective_head_dim
        self.input_norm = nn.Parameter(torch.ones(d))
        self.q_proj = nn.Linear(d, q_dim, bias=False)
        self.k_proj = nn.Linear(d, kv_dim, bias=False)
        self.v_proj = nn.Linear(d, kv_dim, bias=False)
        self.o_proj = nn.Linear(q_dim, d, bias=False)
        self.post_norm = nn.Parameter(torch.ones(d))
        self.gate_proj = nn.Linear(d, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(d, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, d, bias=False)


class ScaledLlama(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([ScaledLlamaBlock(cfg) for _ in range(cfg.num_hidden_layers)])
        self.norm = nn.Parameter(torch.ones(cfg.hidden_size))
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)


def main() -> int:
    cfg = ModelConfig(
        id="bench-llama-150m",
        name="ScaledLlama-150M",
        family="Llama",
        hidden_size=768,
        num_hidden_layers=12,
        num_attention_heads=12,
        num_key_value_heads=4,
        intermediate_size=2048,
        vocab_size=32000,
        tie_word_embeddings=False,
    )

    if not torch.cuda.is_available():
        print("No CUDA GPU detected; verifying CPU parameter & tensor-byte parity only.")
        model = ScaledLlama(cfg).to(dtype=torch.float16)
        actual_params = sum(p.numel() for p in model.parameters())
        calc_params = count_parameters(cfg).total_params
        actual_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        pred = calculate_vram(VRAMRequest(model=cfg, precision="fp16", mode="inference"))
        print(f"Params: predicted={calc_params:,}, actual={actual_params:,}")
        print(f"Weights: predicted={pred.weights_bytes / MIB:.2f} MiB, actual={actual_bytes / MIB:.2f} MiB")
        return 0

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(device)
    print(f"Verifying on CUDA device: {gpu_name}")

    # 1. Inference weights + KV cache (batch=4, seq=2048)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    model = ScaledLlama(cfg).to(device=device, dtype=torch.float16)
    kv = [
        (
            torch.empty((4, cfg.num_key_value_heads, 2048, cfg.effective_head_dim), device=device, dtype=torch.float16),
            torch.empty((4, cfg.num_key_value_heads, 2048, cfg.effective_head_dim), device=device, dtype=torch.float16),
        )
        for _ in range(cfg.num_hidden_layers)
    ]
    actual_inf = torch.cuda.max_memory_allocated(device)
    pred_inf = calculate_vram(VRAMRequest(model=cfg, precision="fp16", mode="inference", batch_size=4, seq_len=2048))
    expected_inf = pred_inf.weights_bytes + calculate_kv_cache_bytes(cfg, 4, 2048, "fp16")
    print(
        f"[Inference FP16 + KV] predicted={expected_inf / MIB:.2f} MiB | "
        f"torch.cuda.max_memory_allocated={actual_inf / MIB:.2f} MiB | "
        f"delta={(actual_inf - expected_inf) / MIB:+.3f} MiB"
    )
    del kv, model
    torch.cuda.empty_cache()

    # 2. Full FT FP32 weights + gradients + AdamW
    torch.cuda.reset_peak_memory_stats(device)
    model_fp32 = ScaledLlama(cfg).to(device=device, dtype=torch.float32)
    opt = torch.optim.AdamW(model_fp32.parameters(), lr=1e-4)
    loss = sum((p.sum() for p in model_fp32.parameters()))
    loss.backward()
    opt.step()
    actual_train = torch.cuda.max_memory_allocated(device)
    pred_train = calculate_vram(VRAMRequest(model=cfg, precision="fp32", mode="full_ft", optimizer="adamw_fp32"))
    expected_train = pred_train.weights_bytes + pred_train.gradients_bytes + pred_train.optimizer_bytes
    print(
        f"[Full-FT FP32 AdamW]  predicted={expected_train / GIB:.3f} GiB | "
        f"torch.cuda.max_memory_allocated={actual_train / GIB:.3f} GiB | "
        f"delta={(actual_train - expected_train) / MIB:+.3f} MiB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
