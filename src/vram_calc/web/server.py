"""Zero-dependency HTTP server and JSON API for the vram-calc web UI."""

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from typing import Any, Dict, Optional
import webbrowser

from ..calculator import VRAMRequest, calculate_vram, count_parameters
from ..catalog import GPU_CATALOG, MODEL_CATALOG, ModelConfig, get_model

STATIC_DIR = Path(__file__).resolve().parent / "static"

CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
}


def parse_request_payload(payload: Dict[str, Any]) -> VRAMRequest:
    """Validate and convert JSON payload into a VRAMRequest."""
    model_id = str(payload.get("model_id", "llama-3.1-8b")).strip()
    if model_id == "custom":
        custom = payload.get("custom_model") or {}
        num_heads = int(custom.get("num_attention_heads", 32))
        model = ModelConfig(
            id="custom",
            name=str(custom.get("name", "Custom Transformer"))[:64],
            family="Custom",
            hidden_size=int(custom.get("hidden_size", 4096)),
            num_hidden_layers=int(custom.get("num_hidden_layers", 32)),
            num_attention_heads=num_heads,
            num_key_value_heads=int(custom.get("num_key_value_heads", num_heads)),
            intermediate_size=int(custom.get("intermediate_size", 14336)),
            vocab_size=int(custom.get("vocab_size", 128256)),
            tie_word_embeddings=bool(custom.get("tie_word_embeddings", False)),
            qkv_bias=bool(custom.get("qkv_bias", False)),
        )
    else:
        model = get_model(model_id)

    kv_prec = payload.get("kv_precision") or None
    return VRAMRequest(
        model=model,
        precision=str(payload.get("precision", "int4")),  # type: ignore[arg-type]
        mode=str(payload.get("mode", "inference")),  # type: ignore[arg-type]
        batch_size=int(payload.get("batch_size", 1)),
        seq_len=int(payload.get("seq_len", 2048)),
        kv_precision=kv_prec,  # type: ignore[arg-type]
        lora_rank=int(payload.get("lora_rank", 16)),
        lora_targets=str(payload.get("lora_targets", "all_linear")),  # type: ignore[arg-type]
        optimizer=str(payload.get("optimizer", "adamw_fp32")),  # type: ignore[arg-type]
        gradient_checkpointing=bool(payload.get("gradient_checkpointing", False)),
        flash_attention=bool(payload.get("flash_attention", True)),
        cuda_overhead_gb=float(payload.get("cuda_overhead_gb", 0.85)),
    )


def get_presets_payload() -> Dict[str, Any]:
    """Return built-in model and GPU catalogs with exact parameter counts."""
    models = []
    for m in MODEL_CATALOG.values():
        entry = m.to_dict()
        entry["total_params"] = count_parameters(m).total_params
        models.append(entry)
    return {
        "models": models,
        "gpus": [g.to_dict() for g in GPU_CATALOG.values()],
    }


class VRAMHandler(BaseHTTPRequestHandler):
    """HTTP handler serving static assets and JSON calculation endpoints."""

    server_version = "vram-calc/0.1"

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: int, body: Dict[str, Any]) -> None:
        raw = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _serve_file(self, rel_path: str) -> None:
        safe_path = (STATIC_DIR / rel_path.lstrip("/")).resolve()
        if not safe_path.is_file() or STATIC_DIR.resolve() not in safe_path.parents:
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")
            return
        content_type = CONTENT_TYPES.get(safe_path.suffix, "application/octet-stream")
        data = safe_path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/" or path == "/index.html":
            self._serve_file("index.html")
            return
        if path in ("/styles.css", "/app.js"):
            self._serve_file(path)
            return
        if path == "/api/presets":
            self._send_json(HTTPStatus.OK, get_presets_payload())
            return
        if path == "/api/health":
            self._send_json(HTTPStatus.OK, {"status": "ok"})
            return
        self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    def do_POST(self) -> None:
        path = self.path.split("?", 1)[0]
        if path != "/api/calculate":
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 65536:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid request payload size"})
                return
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode("utf-8"))
            req = parse_request_payload(payload)
            result = calculate_vram(req)
            self._send_json(HTTPStatus.OK, result.to_dict())
        except (KeyError, ValueError, TypeError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})


def create_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer instance."""
    return ThreadingHTTPServer((host, port), VRAMHandler)


def run_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = True,
    max_requests: Optional[int] = None,
) -> None:
    """Start the vram-calc web server."""
    server = create_server(host=host, port=port)
    url = f"http://{host}:{server.server_port}/"
    print(f"vram-calc web UI running at {url} (Ctrl+C to stop)")
    if open_browser:
        webbrowser.open(url)
    try:
        if max_requests is not None:
            for _ in range(max_requests):
                server.handle_request()
        else:
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
