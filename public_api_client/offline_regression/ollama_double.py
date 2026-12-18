"""OpenAI-compatible Ollama double for the offline Bob regression (task-15, ADR D14/D15/D23).

Pattern: a tiny ThreadingHTTPServer on the loopback that answers
``/v1/chat/completions`` (plain and streamed) and records only a sanitised
summary of each request: path, model, whether tools were offered, whether the
request carried a key header and which kind of prompt it was. Prompt text is
never stored, so test output cannot leak payloads.
"""

from __future__ import annotations

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PROBE_MARK = "Reply with exactly the single word OK"
CLASSIFY_MARK = "Pick the book entries"


class OllamaDouble:
    """Start/stop wrapper; ``mode`` selects the behaviour of the next requests."""

    def __init__(self, port: int = 11434, host: str = "127.0.0.1"):
        self.mode = "ok"  # ok | not_ok | outage | redirect
        self.redirect_to = ""
        self.requests: list[dict] = []
        self._lock = threading.Lock()
        double = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args):  # keep stderr free of request lines
                return

            def do_GET(self):  # noqa: N802
                double._record(self.path, None, self.headers)
                self._json(404, {"error": "not found"})

            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                try:
                    body = json.loads(self.rfile.read(length) or b"{}")
                except ValueError:
                    body = {}
                double._record(self.path, body, self.headers)
                if double.mode == "outage":
                    self.close_connection = True
                    self.connection.close()
                    return
                if double.mode == "redirect":
                    self.send_response(307)
                    self.send_header("Location", double.redirect_to)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if not self.path.rstrip("/").endswith("/chat/completions"):
                    self._json(404, {"error": "not found"})
                    return
                text = double._answer(body)
                if body.get("stream"):
                    self._stream(body, text)
                else:
                    self._json(200, double._completion(body, text))

            def _json(self, status, payload):
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _stream(self, body, text):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                base = {
                    "id": "chatcmpl-double",
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": body.get("model", ""),
                }
                chunks = [
                    {**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None}]},
                    {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                ]
                for chunk in chunks:
                    self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
                self.wfile.write(b"data: [DONE]\n\n")
                self.close_connection = True

        self.server = ThreadingHTTPServer((host, port), Handler)
        self.server.daemon_threads = True
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def start(self) -> "OllamaDouble":
        self._thread.start()
        return self

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def completions(self) -> list[dict]:
        """Requests that would reach a model (metadata lookups are not model traffic)."""
        return [r for r in self.requests if r["path"].endswith("/chat/completions")]

    def reset(self) -> None:
        with self._lock:
            self.requests.clear()
        self.mode, self.redirect_to = "ok", ""

    @staticmethod
    def _user_text(body: dict) -> str:
        for message in reversed(body.get("messages") or []):
            if message.get("role") == "user":
                content = message.get("content")
                return content if isinstance(content, str) else json.dumps(content)
        return ""

    def _kind(self, body: dict) -> str:
        text = self._user_text(body)
        if PROBE_MARK in text:
            return "probe"
        if CLASSIFY_MARK in text:
            return "classify"
        return "other"

    def _record(self, path, body, headers) -> None:
        entry = {
            "path": path,
            "model": (body or {}).get("model"),
            "tools": bool((body or {}).get("tools")),
            # Only the class of the key is kept: the fixed placeholder or something else.
            "key": {"Bearer no-key-required": "placeholder", None: "none"}.get(
                headers.get("Authorization"), "other"
            ),
            "kind": self._kind(body) if body else "none",
        }
        with self._lock:
            self.requests.append(entry)

    def _answer(self, body: dict) -> str:
        kind = self._kind(body)
        if kind == "probe":
            return "NOT OK" if self.mode == "not_ok" else "OK"
        if kind == "classify":
            # Deliberately the LAST offered id: proves the id came from the double.
            # Only listing lines ("id: section - excerpt"), not "Entries:" or "Question:".
            ids = re.findall(r"^(\S+): [^\n]* - ", self._user_text(body), re.MULTILINE)
            return ids[-1] if ids else "NONE"
        return "NONE"

    @staticmethod
    def _completion(body: dict, text: str) -> dict:
        return {
            "id": "chatcmpl-double",
            "object": "chat.completion",
            "created": 0,
            "model": body.get("model", ""),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
