from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any


class StubState:
    def __init__(self) -> None:
        self.mode = "ok"
        self.calls = 0
        self.last_headers: dict[str, str] = {}
        self.last_body: dict[str, Any] | None = None
        self.models = ["llama-local"]
        self.response_payload: dict[str, Any] | None = None
        self.response_content: str | None = None
        self.reject_json_schema = False
        self.bodies: list[dict[str, Any]] = []


def start_stub(state: StubState) -> tuple[HTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A003
            return

        def _send(self, code: int, payload: dict[str, Any] | None = None):
            body = json.dumps(payload or {}).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            state.calls += 1
            if self.path.endswith("/models") or self.path.endswith("/api/tags"):
                if self.path.endswith("/api/tags"):
                    self._send(200, {"models": [{"name": m} for m in state.models]})
                else:
                    self._send(200, {"data": [{"id": m} for m in state.models]})
                return
            self._send(404, {"error": "not found"})

        def do_POST(self):  # noqa: N802
            state.calls += 1
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b"{}"
            state.last_headers = {k: v for k, v in self.headers.items()}
            try:
                state.last_body = json.loads(raw.decode("utf-8"))
            except json.JSONDecodeError:
                state.last_body = None
            if state.last_body is not None:
                state.bodies.append(state.last_body)
            if state.reject_json_schema and (state.last_body or {}).get("response_format", {}).get("type") == "json_schema":
                self._send(400, {"error": {"message": "json_schema response_format is not supported", "type": "invalid_request_error"}})
                return
            if state.mode == "429":
                self._send(429, {"error": "rate"})
                return
            if state.mode == "400":
                self._send(
                    400,
                    {
                        "error": {
                            "message": "request (16460 tokens) exceeds the available context size (16384 tokens)",
                            "type": "invalid_request_error",
                        }
                    },
                )
                return
            if state.mode == "401":
                self._send(401, {"error": "auth"})
                return
            if state.mode == "timeout":
                import time

                time.sleep(2)
                self._send(200, {"ok": True})
                return
            if state.mode == "redirect_external":
                self.send_response(302)
                self.send_header("Location", "https://example.com/v1/chat/completions")
                self.end_headers()
                return
            if state.response_content is not None:
                self._send(
                    200,
                    {
                        "id": "stub-1",
                        "model": state.models[0],
                        "choices": [{"message": {"content": state.response_content}, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
                    },
                )
                return
            content = state.response_payload or {
                "schema_version": "5.1-reg.1",
                "agent_id": "A01",
                "run_id": "r",
                "task_id": "t",
                "status": "BLOCKED",
                "output": None,
                "limitations": ["stub"],
                "required_actions": ["stub"],
            }
            self._send(
                200,
                {
                    "id": "stub-1",
                    "model": state.models[0],
                    "choices": [{"message": {"content": json.dumps(content, ensure_ascii=False)}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
                },
            )

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    return server, f"http://{host}:{port}/v1"
