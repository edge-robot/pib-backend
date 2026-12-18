"""Local pib API stand-in for the production-node graph proof (task-16, finding 1).

Listens on 127.0.0.1:5000, the only API route ADR D14 lets Bob's turn use, and
records every request in order in <dir>/api.jsonl (``seq``, method, path,
body). It plays the Flask API plus the model behind it: ``/build-assistant/turn``
answers with a fixed local reply, so no model, key or network is involved.

Chat ids select the scenario (everything else is 404):

  chat-bob          owner is Bob; writes and the build turn work
  chat-noowner      owner lookup answers 404 (missing owner)
  chat-lookupfail   owner lookup answers 500 (lookup failure)
  chat-conflict     owner says eva-1, the chat record says eva-2 (conflict)
"""

import json
import sys
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

BOB = "b0bb0000-0000-4000-8000-00000000b0bb"
REPLY = "Measure twice, cut once."
LOCK = threading.Lock()
STATE = {"seq": 0}
LOG = None  # type: Path | None


def record(method: str, path: str, body) -> None:
    with LOCK:
        STATE["seq"] += 1
        with open(LOG, "a") as fh:
            fh.write(json.dumps({"seq": STATE["seq"], "method": method,
                                 "path": path, "body": body}) + "\n")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_args):  # keep the test output quiet
        pass

    def _send(self, status: int, doc=None) -> None:
        raw = json.dumps(doc if doc is not None else {}).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _body(self):
        length = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(length) or b"null") if length else None

    def do_GET(self):  # noqa: N802
        record("GET", self.path, None)
        parts = self.path.strip("/").split("/")
        if parts[:2] == ["voice-assistant", "chat"] and len(parts) == 4 and parts[3] == "owner":
            chat = parts[2]
            if chat == "chat-bob":
                return self._send(200, {"personalityId": BOB})
            if chat == "chat-conflict":
                return self._send(200, {"personalityId": "eva-1"})
            if chat == "chat-lookupfail":
                return self._send(500, {"error": "boom"})
            return self._send(404, {"error": "unknown"})
        if parts[:2] == ["voice-assistant", "chat"] and len(parts) == 3:
            if parts[2] == "chat-conflict":
                return self._send(200, {"chatId": "chat-conflict", "topic": "t",
                                        "personalityId": "eva-2"})
            return self._send(404)
        if parts[:2] == ["voice-assistant", "personality"] and len(parts) == 3:
            return self._send(200, {"personalityId": parts[2], "name": "Eva", "gender": "Female",
                                    "pauseThreshold": 0.8, "messageHistory": 10,
                                    "providerRef": "default"})
        if parts == ["provider", "default"]:
            return self._send(200, {"id": 1, "apiName": "x", "visualName": "x",
                                    "hasImageSupport": False})
        if parts[:2] == ["voice-assistant", "chat"] and parts[-1] == "messages":
            return self._send(200, {"messages": []})
        return self._send(404)

    def do_POST(self):  # noqa: N802
        body = self._body()
        record("POST", self.path, body)
        parts = self.path.strip("/").split("/")
        if parts[:2] == ["voice-assistant", "chat"] and parts[-1] == "messages":
            return self._send(200, {"messageId": f"m-{uuid.uuid4().hex[:8]}",
                                    "timestamp": "2026-01-01 00:00:00",
                                    "isUser": bool(body.get("isUser")),
                                    "content": body.get("content", "")})
        if parts == ["build-assistant", "turn"]:
            return self._send(200, {"reply": REPLY})
        return self._send(404)

    do_PUT = do_POST  # noqa: N815
    do_DELETE = do_GET  # noqa: N815


class Server(ThreadingHTTPServer):
    allow_reuse_address = True


def main() -> None:
    global LOG
    directory = Path(sys.argv[1])
    LOG = directory / "api.jsonl"
    server = Server(("127.0.0.1", 5000), Handler)
    (directory / "api_ready").touch()
    server.serve_forever()


if __name__ == "__main__":
    main()
