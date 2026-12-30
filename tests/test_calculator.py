"""Unit tests for the exact LLM VRAM calculation engine."""

import unittest

from vram_calc import (
    GIB,
    VRAMRequest,
    calculate_vram,
    get_gpu,
    get_model,
)
from vram_calc.calculator import (
    calculate_kv_cache_bytes,
    calculate_weights_bytes,
    count_lora_parameters,
    count_parameters,
)


class CalculatorMathTests(unittest.TestCase):
    def test_verified_model_parameter_counts(self) -> None:
        llama_8b = count_parameters(get_model("llama-3.1-8b")).total_params
        self.assertAlmostEqual(llama_8b / 1e9, 8.03, places=2)

        llama_1b = count_parameters(get_model("llama-3.2-1b")).total_params
        self.assertAlmostEqual(llama_1b / 1e9, 1.24, places=2)

        qwen_7b = count_parameters(get_model("qwen-2.5-7b")).total_params
        self.assertAlmostEqual(qwen_7b / 1e9, 7.62, places=2)

        mistral_7b = count_parameters(get_model("mistral-7b-v0.3")).total_params
        self.assertAlmostEqual(mistral_7b / 1e9, 7.25, places=2)

    def test_kv_cache_exact_gqa_formula(self) -> None:
        # Llama-3.1-8B: L=32, H_kv=8, head_dim=128
        model = get_model("llama-3.1-8b")
        kv_bytes = calculate_kv_cache_bytes(model, batch_size=2, seq_len=4096, kv_precision="fp16")
        expected = 2 * 32 * 8 * 128 * 2 * 4096 * 2
        self.assertEqual(kv_bytes, expected)

        # FP8 KV cache cuts KV memory strictly in half
        kv_fp8 = calculate_kv_cache_bytes(model, batch_size=2, seq_len=4096, kv_precision="fp8")
        self.assertEqual(kv_fp8 * 2, kv_bytes)

    def test_int4_keeps_embeddings_in_fp16(self) -> None:
        # Llama-3.2-1B has 128,256 * 2048 = 262.67M tied embedding params (~0.49 GiB in FP16).
        # Naive 0.5 bytes/param underestimates by ~0.37 GiB.
        model = get_model("llama-3.2-1b")
        params = count_parameters(model)
        int4_bytes = calculate_weights_bytes(params, "int4", quant_group_size=128)
        naive_bytes = int(params.total_params * 0.5)
        self.assertGreater(int4_bytes, naive_bytes + 300 * 1024 * 1024)

    def test_t4_and_4090_fit_verdicts_for_llama_8b(self) -> None:
        model = get_model("llama-3.1-8b")
        # FP16 inference on T4 (16 GB / 15.0 GiB usable) should OOM (~16+ GiB needed)
        fp16_inf = calculate_vram(
            VRAMRequest(model=model, precision="fp16", mode="inference", batch_size=1, seq_len=2048)
        )
        verdicts_fp16 = {v.gpu_id: v for v in fp16_inf.gpu_verdicts}
        self.assertEqual(verdicts_fp16["t4-16gb"].status, "OOM")
        self.assertEqual(verdicts_fp16["rtx-4090-24gb"].status, "FITS")

        # INT4 inference on T4 should fit comfortably
        int4_inf = calculate_vram(
            VRAMRequest(model=model, precision="int4", mode="inference", batch_size=1, seq_len=2048)
        )
        verdicts_int4 = {v.gpu_id: v for v in int4_inf.gpu_verdicts}
        self.assertEqual(verdicts_int4["t4-16gb"].status, "FITS")

    def test_qlora_vs_full_ft_memory_reduction(self) -> None:
        model = get_model("llama-3.1-8b")
        qlora = calculate_vram(
            VRAMRequest(
                model=model,
                precision="int4",
                mode="qlora",
                batch_size=1,
                seq_len=1024,
                gradient_checkpointing=True,
                optimizer="adamw_8bit",
            )
        )
        full_ft = calculate_vram(
            VRAMRequest(
                model=model,
                precision="bf16",
                mode="full_ft",
                batch_size=1,
                seq_len=1024,
                gradient_checkpointing=True,
                optimizer="adamw_fp32",
            )
        )
        self.assertLess(qlora.total_bytes, full_ft.total_bytes * 0.15)
        self.assertGreater(qlora.trainable_params, 10_000_000)
        self.assertLess(qlora.trainable_pct, 1.0)
        self.assertEqual(full_ft.trainable_pct, 100.0)
        self.assertEqual(
            {v.gpu_id: v for v in qlora.gpu_verdicts}["t4-16gb"].status,
            "FITS",
        )
        self.assertEqual(
            {v.gpu_id: v for v in full_ft.gpu_verdicts}["rtx-4090-24gb"].status,
            "OOM",
        )

    def test_lora_parameter_counts(self) -> None:
        model = get_model("qwen-2.5-7b")
        attn_only = count_lora_parameters(model, rank=16, targets="qkv_o")
        all_lin = count_lora_parameters(model, rank=16, targets="all_linear")
        self.assertGreater(all_lin, attn_only * 2)

    def test_gradient_checkpointing_and_flash_attention_impact(self) -> None:
        model = get_model("llama-3.1-8b")
        no_ckpt = calculate_vram(
            VRAMRequest(
                model=model,
                precision="int4",
                mode="qlora",
                batch_size=2,
                seq_len=4096,
                gradient_checkpointing=False,
                flash_attention=True,
            )
        )
        with_ckpt = calculate_vram(
            VRAMRequest(
                model=model,
                precision="int4",
                mode="qlora",
                batch_size=2,
                seq_len=4096,
                gradient_checkpointing=True,
                flash_attention=True,
            )
        )
        eager = calculate_vram(
            VRAMRequest(
                model=model,
                precision="int4",
                mode="qlora",
                batch_size=2,
                seq_len=4096,
                gradient_checkpointing=False,
                flash_attention=False,
            )
        )
        self.assertLess(with_ckpt.activations_bytes, no_ckpt.activations_bytes)
        self.assertGreater(eager.activations_bytes, no_ckpt.activations_bytes)

    def test_validation_guards(self) -> None:
        model = get_model("llama-3.2-1b")
        with self.assertRaises(ValueError):
            VRAMRequest(model=model, batch_size=0)
        with self.assertRaises(ValueError):
            VRAMRequest(model=model, seq_len=0)
        with self.assertRaises(KeyError):
            get_model("does-not-exist")
        with self.assertRaises(KeyError):
            get_gpu("v100-missing")


if __name__ == "__main__":
    unittest.main()
