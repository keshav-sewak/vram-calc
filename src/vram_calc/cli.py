"""Sleek zero-dependency CLI for vram-calc."""

import argparse
import json
import os
import sys
from typing import List, Optional

from .calculator import (
    GIB,
    MIB,
    MemoryBreakdown,
    VRAMRequest,
    calculate_vram,
    count_parameters,
)
from .catalog import GPU_CATALOG, MODEL_CATALOG, ModelConfig, get_gpu, get_model


def _supports_color() -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    return sys.stdout.isatty()


def _c(text: str, code: str, use_color: bool) -> str:
    if not use_color:
        return text
    return f"\033[{code}m{text}\033[0m"


def _fmt_bytes(num_bytes: int) -> str:
    if num_bytes == 0:
        return "0.00 GiB"
    if num_bytes < 100 * MIB:
        return f"{num_bytes / MIB:6.1f} MiB"
    return f"{num_bytes / GIB:6.2f} GiB"


def _fmt_params(n: int) -> str:
    if n >= 1_000_000_000:
        return f"{n / 1_000_000_000:.2f}B"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    return f"{n:,}"


def _build_bar(value: int, total: int, width: int = 24) -> str:
    if total <= 0 or value <= 0:
        return "." * width
    filled = max(1, round((value / total) * width))
    filled = min(filled, width)
    return "#" * filled + "." * (width - filled)


def _render_check(result: MemoryBreakdown, gpu_filter: Optional[str] = None) -> str:
    color = _supports_color()
    lines: List[str] = []
    header = (
        f"{result.model_name}  |  mode={result.mode}  |  precision={result.precision.upper()}"
    )
    lines.append(_c(header, "1;36", color))
    lines.append(
        f"Parameters: {_fmt_params(result.total_params)} total  •  "
        f"{_fmt_params(result.trainable_params)} trainable ({result.trainable_pct:.2f}%)"
    )
    lines.append("-" * 74)

    rows = [
        ("Base Weights", result.weights_bytes),
        ("LoRA Adapters", result.lora_adapters_bytes),
        ("KV Cache", result.kv_cache_bytes),
        ("Activations", result.activations_bytes),
        ("Gradients", result.gradients_bytes),
        ("Optimizer States", result.optimizer_bytes),
        ("CUDA / Alloc Overhead", result.cuda_overhead_bytes),
    ]
    for label, val in rows:
        if val == 0 and label in ("LoRA Adapters", "KV Cache", "Gradients", "Optimizer States"):
            continue
        pct = (val / result.total_bytes * 100.0) if result.total_bytes else 0.0
        bar = _build_bar(val, result.total_bytes)
        lines.append(f"{label:<22} {_fmt_bytes(val):>10}  [{bar}]  {pct:5.1f}%")

    lines.append("-" * 74)
    lines.append(
        f"{'Theoretical Tensors':<22} {_fmt_bytes(result.theoretical_tensor_bytes):>10}  "
        f"(matches torch.cuda.max_memory_allocated)"
    )
    lines.append(
        _c(
            f"{'TOTAL ESTIMATED VRAM':<22} {_fmt_bytes(result.total_bytes):>10}",
            "1;37",
            color,
        )
    )
    lines.append("")
    lines.append(_c("GPU Compatibility Verdict", "1", color))

    verdicts = result.gpu_verdicts
    if gpu_filter:
        target = get_gpu(gpu_filter)
        verdicts = tuple(v for v in verdicts if v.gpu_id == target.id)

    for v in verdicts:
        if v.status == "FITS":
            badge = _c(" FITS  ", "1;32", color)
        elif v.status == "TIGHT":
            badge = _c(" TIGHT ", "1;33", color)
        else:
            badge = _c(" OOM   ", "1;31", color)
        headroom_str = f"{v.headroom_gb:+.2f} GiB"
        lines.append(
            f"  {badge} {v.gpu_name:<24} "
            f"{v.total_required_gb:6.2f} / {v.usable_vram_gb:5.1f} GiB usable  "
            f"({v.utilization_pct:5.1f}%, headroom {headroom_str})"
        )

    if result.notes:
        lines.append("")
        lines.append(_c("Engineering Notes:", "1;33", color))
        for note in result.notes:
            lines.append(f"  - {note}")

    return "\n".join(lines)


def _render_matrix(model: ModelConfig, batch_size: int, seq_len: int, grad_ckpt: bool) -> str:
    color = _supports_color()
    lines: List[str] = [
        _c(
            f"VRAM Matrix — {model.name} (batch={batch_size}, seq_len={seq_len}, grad_ckpt={grad_ckpt})",
            "1;36",
            color,
        ),
        f"{'Mode':<12} {'Precision':<10} {'Total GiB':>10} {'T4 16GB':>10} {'4090 24GB':>11} {'A100 80GB':>11}",
        "-" * 70,
    ]
    combos = [
        ("inference", "fp16"),
        ("inference", "int8"),
        ("inference", "int4"),
        ("lora", "fp16"),
        ("qlora", "int4"),
        ("full_ft", "bf16"),
    ]
    for mode, prec in combos:
        res = calculate_vram(
            VRAMRequest(
                model=model,
                precision=prec,  # type: ignore[arg-type]
                mode=mode,  # type: ignore[arg-type]
                batch_size=batch_size,
                seq_len=seq_len,
                gradient_checkpointing=grad_ckpt,
            )
        )
        verdict_map = {v.gpu_id: v for v in res.gpu_verdicts}
        t4 = verdict_map["t4-16gb"].status
        rtx = verdict_map["rtx-4090-24gb"].status
        a100 = verdict_map["a100-80gb"].status
        lines.append(
            f"{mode:<12} {prec.upper():<10} {res.total_gib:10.2f} {t4:>10} {rtx:>11} {a100:>11}"
        )
    return "\n".join(lines)


def _resolve_model_from_args(args: argparse.Namespace) -> ModelConfig:
    model_arg = getattr(args, "model", None)
    if model_arg and model_arg.strip().lower() != "custom":
        return get_model(model_arg)
    return ModelConfig(
        id="custom",
        name=args.custom_name or "Custom Transformer",
        family="Custom",
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_layers,
        num_attention_heads=args.num_heads,
        num_key_value_heads=args.num_kv_heads or args.num_heads,
        intermediate_size=args.intermediate_size,
        vocab_size=args.vocab_size,
        tie_word_embeddings=args.tie_embeddings,
        qkv_bias=args.qkv_bias,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vram-calc",
        description="Exact LLM Training & Inference VRAM Calculator (CLI + Web UI).",
    )
    sub = parser.add_subparsers(dest="command")

    # check
    p_check = sub.add_parser("check", help="Calculate VRAM and GPU fit verdicts.")
    p_check.add_argument("--model", default="llama-3.1-8b", help="Model preset ID (see `models`).")
    p_check.add_argument("--precision", default="int4", choices=["fp32", "fp16", "bf16", "int8", "int4"])
    p_check.add_argument("--mode", default="inference", choices=["inference", "lora", "qlora", "full_ft"])
    p_check.add_argument("--batch-size", type=int, default=1)
    p_check.add_argument("--seq-len", type=int, default=2048)
    p_check.add_argument("--kv-precision", default=None, choices=["fp32", "fp16", "bf16", "fp8", "int8", "int4"])
    p_check.add_argument("--lora-rank", type=int, default=16)
    p_check.add_argument("--lora-targets", default="all_linear", choices=["qkv_o", "all_linear"])
    p_check.add_argument("--optimizer", default="adamw_fp32", choices=["adamw_fp32", "adamw_8bit", "sgd"])
    p_check.add_argument("--grad-checkpoint", action="store_true")
    p_check.add_argument("--no-flash-attention", action="store_true")
    p_check.add_argument("--cuda-overhead-gb", type=float, default=0.85)
    p_check.add_argument("--gpu", default=None, help="Filter verdict to one GPU ID (e.g. t4-16gb).")
    p_check.add_argument("--json", action="store_true", help="Output structured JSON.")
    # Custom architecture flags
    p_check.add_argument("--custom-name", default=None)
    p_check.add_argument("--hidden-size", type=int, default=4096)
    p_check.add_argument("--num-layers", type=int, default=32)
    p_check.add_argument("--num-heads", type=int, default=32)
    p_check.add_argument("--num-kv-heads", type=int, default=None)
    p_check.add_argument("--intermediate-size", type=int, default=14336)
    p_check.add_argument("--vocab-size", type=int, default=128256)
    p_check.add_argument("--tie-embeddings", action="store_true")
    p_check.add_argument("--qkv-bias", action="store_true")

    # matrix
    p_matrix = sub.add_parser("matrix", help="Compare precisions and modes across T4/4090/A100.")
    p_matrix.add_argument("--model", default="llama-3.1-8b")
    p_matrix.add_argument("--batch-size", type=int, default=1)
    p_matrix.add_argument("--seq-len", type=int, default=2048)
    p_matrix.add_argument("--grad-checkpoint", action="store_true")

    # models
    sub.add_parser("models", help="List built-in verified model presets.")

    # gpus
    sub.add_parser("gpus", help="List GPU hardware presets.")

    # serve
    p_serve = sub.add_parser("serve", help="Launch the lightweight local web UI.")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8765)
    p_serve.add_argument("--no-browser", action="store_true")

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 0

    if args.command == "models":
        print(f"{'Model ID':<18} {'Name':<18} {'Params':>8} {'Layers':>6} {'Hidden':>7} {'Q/KV':>7} {'Vocab':>8}")
        print("-" * 78)
        for m in MODEL_CATALOG.values():
            p = count_parameters(m).total_params
            print(
                f"{m.id:<18} {m.name:<18} {_fmt_params(p):>8} "
                f"{m.num_hidden_layers:>6} {m.hidden_size:>7} "
                f"{m.num_attention_heads:>3}/{m.num_key_value_heads:<3} {m.vocab_size:>8,}"
            )
        return 0

    if args.command == "gpus":
        print(f"{'GPU ID':<16} {'Name':<26} {'Advertised':>10} {'Usable GiB':>10} {'Bandwidth':>11} {'Tier'}")
        print("-" * 86)
        for g in GPU_CATALOG.values():
            print(
                f"{g.id:<16} {g.name:<26} {g.vram_gb:>7.1f} GB {g.usable_vram_gb:>10.1f} "
                f"{g.bandwidth_gb_s:>7.0f} GB/s  {g.tier}"
            )
        return 0

    if args.command == "matrix":
        model = get_model(args.model)
        print(_render_matrix(model, args.batch_size, args.seq_len, args.grad_checkpoint))
        return 0

    if args.command == "serve":
        from .web.server import run_server

        run_server(host=args.host, port=args.port, open_browser=not args.no_browser)
        return 0

    if args.command == "check":
        model = _resolve_model_from_args(args)
        req = VRAMRequest(
            model=model,
            precision=args.precision,
            mode=args.mode,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            kv_precision=args.kv_precision,
            lora_rank=args.lora_rank,
            lora_targets=args.lora_targets,
            optimizer=args.optimizer,
            gradient_checkpointing=args.grad_checkpoint,
            flash_attention=not args.no_flash_attention,
            cuda_overhead_gb=args.cuda_overhead_gb,
        )
        result = calculate_vram(req)
        if args.json:
            print(json.dumps(result.to_dict(), indent=2))
        else:
            print(_render_check(result, gpu_filter=args.gpu))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
