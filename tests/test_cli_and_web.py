"""Tests for the CLI and zero-dependency HTTP server / JSON API."""

from contextlib import redirect_stdout
import io
import json
import unittest

from vram_calc.cli import main as cli_main
from vram_calc.web.server import VRAMHandler, get_presets_payload, parse_request_payload


class CLITests(unittest.TestCase):
    def test_cli_check_json(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(
                [
                    "check",
                    "--model",
                    "qwen-2.5-7b",
                    "--precision",
                    "int4",
                    "--mode",
                    "qlora",
                    "--batch-size",
                    "2",
                    "--seq-len",
                    "2048",
                    "--grad-checkpoint",
                    "--json",
                ]
            )
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["model_name"], "Qwen2.5-7B")
        self.assertEqual(data["mode"], "qlora")
        self.assertGreater(data["components_gib"]["total"], 5.0)
        self.assertTrue(any(v["gpu_id"] == "t4-16gb" for v in data["gpu_verdicts"]))

    def test_cli_custom_model(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(
                [
                    "check",
                    "--model",
                    "custom",
                    "--custom-name",
                    "MiniModel",
                    "--hidden-size",
                    "512",
                    "--num-layers",
                    "8",
                    "--num-heads",
                    "8",
                    "--num-kv-heads",
                    "2",
                    "--intermediate-size",
                    "1536",
                    "--vocab-size",
                    "32000",
                    "--tie-embeddings",
                    "--json",
                ]
            )
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["model_name"], "MiniModel")
        self.assertGreater(data["total_params"], 10_000_000)

    def test_cli_matrix_models_gpus(self) -> None:
        for argv in (
            ["models"],
            ["gpus"],
            ["matrix", "--model", "mistral-7b-v0.3", "--seq-len", "2048"],
        ):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(argv)
            self.assertEqual(rc, 0)
            self.assertTrue(len(buf.getvalue().strip()) > 20)


class _FakeSocket:
    """In-memory socket stand-in so HTTP handler tests run without TCP port binding."""

    def __init__(self, raw_request: bytes) -> None:
        self._rfile = io.BytesIO(raw_request)
        self._wfile = io.BytesIO()

    def makefile(self, mode: str, *args: object, **kwargs: object) -> io.BytesIO:
        return self._rfile if "r" in mode else self._wfile

    def sendall(self, data: bytes) -> None:
        self._wfile.write(data)

    def raw_response(self) -> bytes:
        return self._wfile.getvalue()


def _dispatch_http(method: str, path: str, body: bytes = b"") -> tuple:
    headers = f"{method} {path} HTTP/1.1\r\nHost: localhost\r\n"
    if body:
        headers += f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n"
    headers += "\r\n"
    sock = _FakeSocket(headers.encode("utf-8") + body)
    VRAMHandler(sock, ("127.0.0.1", 0), None)  # type: ignore[arg-type]
    raw = sock.raw_response()
    head, payload = raw.split(b"\r\n\r\n", 1)
    status_line = head.decode("utf-8").splitlines()[0]
    status_code = int(status_line.split()[1])
    return status_code, payload


class WebServerTests(unittest.TestCase):
    def test_static_pages_and_presets(self) -> None:
        for path in ("/", "/styles.css", "/app.js"):
            status, body = _dispatch_http("GET", path)
            self.assertEqual(status, 200)
            self.assertGreater(len(body), 100)

        status, raw = _dispatch_http("GET", "/api/presets")
        self.assertEqual(status, 200)
        payload = json.loads(raw.decode("utf-8"))
        self.assertEqual(len(payload["models"]), len(get_presets_payload()["models"]))
        self.assertGreaterEqual(len(payload["models"]), 10)
        self.assertGreaterEqual(len(payload["gpus"]), 7)

    def test_calculate_endpoint_and_error_handling(self) -> None:
        req_body = json.dumps(
            {
                "model_id": "llama-3.1-8b",
                "precision": "int4",
                "mode": "inference",
                "batch_size": 1,
                "seq_len": 4096,
            }
        ).encode("utf-8")
        status, raw = _dispatch_http("POST", "/api/calculate", req_body)
        self.assertEqual(status, 200)
        res = json.loads(raw.decode("utf-8"))
        self.assertEqual(res["model_name"], "Llama-3.1-8B")
        self.assertGreater(res["components_bytes"]["kv_cache"], 0)

        bad_body = json.dumps({"model_id": "nonexistent-model"}).encode("utf-8")
        bad_status, _ = _dispatch_http("POST", "/api/calculate", bad_body)
        self.assertEqual(bad_status, 400)

        parsed = parse_request_payload({"model_id": "qwen-2.5-7b", "mode": "qlora", "precision": "int4"})
        self.assertEqual(parsed.model.name, "Qwen2.5-7B")


if __name__ == "__main__":
    unittest.main()
