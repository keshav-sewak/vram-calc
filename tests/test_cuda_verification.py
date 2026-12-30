"""PyTorch & CUDA memory verification tests comparing formulas to real allocations."""

import unittest

from vram_calc import VRAMRequest, calculate_vram
from vram_calc.calculator import calculate_kv_cache_bytes, count_parameters
from vram_calc.catalog import ModelConfig

try:
    import torch
    import torch.nn as nn

    HAS_TORCH = True
    HAS_CUDA = torch.cuda.is_available()
except ImportError:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    HAS_TORCH = False
    HAS_CUDA = False


def build_mini_llama_config() -> ModelConfig:
    """Create a scaled-down Llama-style GQA + SwiGLU config for fast tensor testing."""
    return ModelConfig(
        id="mini-llama",
        name="MiniLlama-Test",
        family="Llama",
        hidden_size=512,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=2,
        intermediate_size=1408,
        vocab_size=8192,
        tie_word_embeddings=False,
        qkv_bias=False,
    )


if HAS_TORCH:

    class MiniLlamaBlock(nn.Module):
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

    class MiniLlamaModel(nn.Module):
        def __init__(self, cfg: ModelConfig) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
            self.layers = nn.ModuleList([MiniLlamaBlock(cfg) for _ in range(cfg.num_hidden_layers)])
            self.norm = nn.Parameter(torch.ones(cfg.hidden_size))
            self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)


class PyTorchVerificationTests(unittest.TestCase):
    @unittest.skipUnless(HAS_TORCH, "PyTorch not installed in this environment")
    def test_exact_parameter_and_weight_bytes_parity(self) -> None:
        cfg = build_mini_llama_config()
        model = MiniLlamaModel(cfg).to(dtype=torch.float16)
        actual_params = sum(p.numel() for p in model.parameters())
        expected = count_parameters(cfg)
        self.assertEqual(actual_params, expected.total_params)

        actual_weight_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        breakdown = calculate_vram(VRAMRequest(model=cfg, precision="fp16", mode="inference"))
        self.assertEqual(actual_weight_bytes, breakdown.weights_bytes)

    @unittest.skipUnless(HAS_CUDA, "CUDA GPU required to measure torch.cuda.max_memory_allocated()")
    def test_cuda_weights_kv_and_adamw_memory_allocated(self) -> None:
        cfg = build_mini_llama_config()
        device = torch.device("cuda")
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

        # 1. Verify FP16 weights + KV-cache tensor allocation matches vram-calc
        model = MiniLlamaModel(cfg).to(device=device, dtype=torch.float16)
        kv_tensors = [
            (
                torch.empty(
                    (2, cfg.num_key_value_heads, 512, cfg.effective_head_dim),
                    device=device,
                    dtype=torch.float16,
                ),
                torch.empty(
                    (2, cfg.num_key_value_heads, 512, cfg.effective_head_dim),
                    device=device,
                    dtype=torch.float16,
                ),
            )
            for _ in range(cfg.num_hidden_layers)
        ]
        allocated = torch.cuda.max_memory_allocated(device)
        predicted_weights = calculate_vram(
            VRAMRequest(model=cfg, precision="fp16", mode="inference", batch_size=2, seq_len=512)
        )
        expected_bytes = predicted_weights.weights_bytes + calculate_kv_cache_bytes(
            cfg, batch_size=2, seq_len=512, kv_precision="fp16"
        )
        self.assertAlmostEqual(allocated, expected_bytes, delta=2 * 1024 * 1024)
        del kv_tensors

        # 2. Verify FP32 weights + gradients + AdamW states allocation
        torch.cuda.empty_cache()
        model_fp32 = MiniLlamaModel(cfg).to(device=device, dtype=torch.float32)
        del model
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

        optimizer = torch.optim.AdamW(model_fp32.parameters(), lr=1e-4)
        loss = sum((p.sum() for p in model_fp32.parameters()))
        loss.backward()
        optimizer.step()
        peak_train_alloc = torch.cuda.max_memory_allocated(device)

        pred_train = calculate_vram(
            VRAMRequest(
                model=cfg,
                precision="fp32",
                mode="full_ft",
                batch_size=1,
                seq_len=1,
                optimizer="adamw_fp32",
            )
        )
        expected_train_state = (
            pred_train.weights_bytes + pred_train.gradients_bytes + pred_train.optimizer_bytes
        )
        self.assertAlmostEqual(peak_train_alloc, expected_train_state, delta=8 * 1024 * 1024)


if __name__ == "__main__":
    unittest.main()
