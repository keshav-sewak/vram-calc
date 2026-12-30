# vram-calc

**Exact, first-principles GPU VRAM estimator for LLM inference, LoRA, QLoRA, and full fine-tuning — with a zero-dependency CLI, local Web UI, and PyTorch `torch.cuda.max_memory_allocated()` verification tests.**

Most online VRAM calculators multiply `total_params * bytes_per_param * 1.2` and silently get OOM wrong on real GPUs—especially for modern models like **Llama-3**, **Qwen2.5**, and **Mistral**, where large vocabularies (`128k–152k` tokens) keep `1.5–2.2 GiB` in FP16 embeddings/logits and Grouped-Query Attention (GQA) drastically changes KV-cache growth.

`vram-calc` models every tensor component from architectural `config.json` dimensions and answers immediately: **"Will this fit safely on a 16 GB T4, 24 GB RTX 4090, or 80 GB A100/H100?"**

---

## Architecture & Memory Flow

```mermaid
flowchart LR
    Cfg["Model Config (Llama / Qwen / Mistral / Custom)"] --> Params["Exact Layerwise Param Counter"]
    Params --> Weights["Base Weights (INT4/INT8 keep Embed + LM Head in FP16)"]
    Cfg --> KV["KV Cache (2 * L * H_kv * d_h * B * S * b_kv)"]
    Cfg --> Act["Activations (FlashAttention vs Eager + Grad Checkpointing + FP32 Logits)"]
    Params --> Train["Trainable LoRA / Full-FT Gradients + Optimizer States"]
    Weights --> Sum["Theoretical Tensors (~torch.cuda.max_memory_allocated)"]
    KV --> Sum
    Act --> Sum
    Train --> Sum
    Sum --> Total["+ CUDA Context & Allocator Overhead -> GPU Fit Matrix (FITS / TIGHT / OOM)"]
```

---

## Key Features

- **Zero Runtime Dependencies:** Core library, CLI, and HTTP Web UI run purely on Python 3.9+ standard library (`pip install -e .` or `PYTHONPATH=src python3 -m vram_calc`).
- **Authentic Hugging Face `config.json` Presets:** Verified architectural specs for `Qwen2.5` (`0.5B`, `3B`, `7B`, `14B`, `32B`), `Llama-3.1/3.2` (`1B`, `3B`, `8B`, `70B`), and `Mistral-7B-v0.3`, plus `--model custom` overrides.
- **Non-Naive Quantization Accounting:** Keeps `embed_tokens`, `lm_head`, and `RMSNorm` layers in FP16/BF16 during `INT8`/`INT4` quantization plus group-scale overhead (`group_size=128`).
- **GQA & FlashAttention Modeling:** Computes exact KV-cache reduction from `num_key_value_heads` (`H_kv`), models $O(S^2)$ eager attention spikes vs FlashAttention/SDPA, and captures FP32 cross-entropy logit peaks `(B * S * V * 4)`.
- **CLI + Interactive Web UI:** Terminal breakdown bars, multi-mode GPU comparison matrix, JSON output, and an accessible dark/light local Web UI (`vram-calc serve`) with shareable URL parameters.
- **PyTorch / CUDA Verification Suite:** Includes `tests/test_cuda_verification.py` and `benchmarks/verify_cuda_memory.py` to cross-check parameter counts and tensor allocations against `torch.cuda.max_memory_allocated()`.

---

## Quick Start

### 1. Run Directly (Zero Dependencies)

```bash
git clone https://github.com/keshav-sewak/vram-calc.git
cd vram-calc

# Check QLoRA fit for Llama-3.1-8B on T4 / RTX 4090
PYTHONPATH=src python3 -m vram_calc check \
  --model llama-3.1-8b \
  --precision int4 \
  --mode qlora \
  --batch-size 4 \
  --seq-len 2048 \
  --grad-checkpoint

# Compare all precisions and modes across GPUs
PYTHONPATH=src python3 -m vram_calc matrix --model qwen-2.5-7b --seq-len 4096

# Launch the interactive local Web UI at http://127.0.0.1:8765
PYTHONPATH=src python3 -m vram_calc serve
```

### 2. Install as a CLI Package

```bash
pip install -e .
vram-calc check --model mistral-7b-v0.3 --precision fp16 --mode inference --seq-len 8192
```

---

## Example CLI Output

```text
Llama-3.1-8B  |  mode=qlora  |  precision=INT4
Parameters: 8.03B total  •  41.9M trainable (0.52%)
--------------------------------------------------------------------------
Base Weights             5.31 GiB  [#########...............]   38.6%
LoRA Adapters            80.0 MiB  [#.......................]    0.6%
Activations              6.98 GiB  [############............]   50.7%
Gradients                80.0 MiB  [#.......................]    0.6%
Optimizer States         0.47 GiB  [#.......................]    3.4%
CUDA / Alloc Overhead    0.85 GiB  [#.......................]    6.2%
--------------------------------------------------------------------------
Theoretical Tensors     12.91 GiB  (matches torch.cuda.max_memory_allocated)
TOTAL ESTIMATED VRAM    13.76 GiB

GPU Compatibility Verdict
   TIGHT  NVIDIA T4 (16 GB)         13.76 /  15.0 GiB usable  ( 91.7%, headroom +1.24 GiB)
   FITS   NVIDIA RTX 4090 (24 GB)   13.76 /  23.6 GiB usable  ( 58.3%, headroom +9.84 GiB)
   FITS   NVIDIA L4 (24 GB)         13.76 /  22.5 GiB usable  ( 61.2%, headroom +8.74 GiB)
   FITS   NVIDIA A10G (24 GB)       13.76 /  22.5 GiB usable  ( 61.2%, headroom +8.74 GiB)
   FITS   NVIDIA A100 (40 GB)       13.76 /  39.5 GiB usable  ( 34.8%, headroom +25.74 GiB)
   FITS   NVIDIA A100 (80 GB)       13.76 /  79.2 GiB usable  ( 17.4%, headroom +65.44 GiB)
   FITS   NVIDIA H100 (80 GB)       13.76 /  79.2 GiB usable  ( 17.4%, headroom +65.44 GiB)

Engineering Notes:
  - Large vocab (128,256) FP32 loss logits allocate 3.91 GiB; chunked cross-entropy (e.g. Liger Kernel) can reduce this peak.
  - Embeddings + LM head stay in FP16/BF16 (1.96 GiB) even in INT4 quantization.
```

---

## First-Principles Formulas

| Component | Formula Used | Why It Matters |
| :--- | :--- | :--- |
| **Base Weights** | $\text{Linear} \times (b_q + \frac{2}{g}) + (\text{Embed} + \text{LMHead} + \text{Norm}) \times 2$ | Embeddings in Llama-3.2-1B (`128k` vocab) stay in FP16 (`~0.49 GiB`), invalidating naive `0.5 B/param` estimates. |
| **KV Cache** | $2 \cdot L \cdot H_{kv} \cdot d_h \cdot B \cdot S \cdot b_{kv}$ | Accurately reflects Grouped-Query Attention (e.g., `H_kv=4` in Qwen2.5-7B vs `H_q=28`). |
| **LoRA / QLoRA** | $P_{\text{lora}} = L \cdot \sum_{\text{targets}} r(m + n)$ | Computes exact adapter weights (`2B`), gradients (`2B`), and AdamW states (`12B` FP32 / `6B` 8-bit) only on `P_lora`. |
| **Activations** | Saved autograd layer tensors + FP32 loss logits $(B \cdot S \cdot V \cdot 4)$ | Captures both FlashAttention vs $O(S^2)$ eager attention and gradient checkpointing savings. |
| **GPU Verdict** | `FITS` ($\le 85\%$ usable), `TIGHT` ($85\%\text{–}100\%$), `OOM` ($> 100\%$) | Separates theoretical tensor allocation from usable VRAM (`15.0 GiB` on T4) and CUDA context (`0.85 GiB` default). |

---

## Testing & CUDA Memory Verification

Run the deterministic unit tests (runs everywhere with zero external dependencies):

```bash
make test
```

Verify predictions against live PyTorch tensors and `torch.cuda.max_memory_allocated()` on any machine with PyTorch + an NVIDIA GPU (such as Google Colab T4 or RTX 4090):

```bash
pip install -e ".[torch,dev]"
pytest -v
PYTHONPATH=src python3 benchmarks/verify_cuda_memory.py
```

---

## Supported Model Presets

Run `vram-calc models` or `vram-calc gpus` for full architectural details across:
- **Llama:** `llama-3.2-1b`, `llama-3.2-3b`, `llama-3.1-8b`, `llama-3.1-70b`
- **Qwen:** `qwen-2.5-0.5b`, `qwen-2.5-3b`, `qwen-2.5-7b`, `qwen-2.5-14b`, `qwen-2.5-32b`
- **Mistral:** `mistral-7b-v0.3`
- **Custom:** `--model custom` with `--hidden-size`, `--num-layers`, `--num-heads`, `--num-kv-heads`, `--intermediate-size`, `--vocab-size`

---

## License

MIT
