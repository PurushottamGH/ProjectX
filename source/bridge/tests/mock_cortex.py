"""Loopback mock Cortex: an OpenAI-compatible recorder that keeps raw bytes.

Every request body is stored verbatim so a privacy test can prove that no
secret ever crossed the wire.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

DEFAULT_REPLY = {
    "reply": "I can help with that.",
    "proposed_action": None,
    "needs_clarification": False,
}


class _Server(HTTPServer):
    allow_reuse_address = False

    def __init__(self, handler):
        self.raw_bodies: list[str] = []
        self.paths: list[str] = []
        self.headers: list[dict] = []
        self.reply = dict(DEFAULT_REPLY)
        self.status = 200
        self.reply_as_text: str | None = None
        self.reply_factory = None
        super().__init__(("127.0.0.1", 0), handler)

    def get_request(self):
        connection, address = super().get_request()
        connection.settimeout(10)
        return connection, address


class _Handler(BaseHTTPRequestHandler):
    server_version = "MockCortex"
    sys_version = ""

    def log_message(self, *args):
        pass

    def _send(self, code, value):
        data = json.dumps(value).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
        self.close_connection = True

    def do_GET(self):
        self.server.paths.append("GET " + self.path)
        if self.path.rstrip("/") in ("/v1/models", "/models"):
            self._send(200, {"data": [{"id": "mock-model"}]})
            return
        self._send(404, {"error": "not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0") or 0)
        raw = self.rfile.read(length) if length else b""
        self.server.paths.append("POST " + self.path)
        self.server.raw_bodies.append(raw.decode("utf-8", "replace"))
        self.server.headers.append(dict(self.headers))

        if self.server.status != 200:
            self._send(self.server.status, {"error": "mock failure"})
            return

        if self.server.reply_as_text is not None:
            content = self.server.reply_as_text
        elif self.server.reply_factory is not None:
            prompt = raw.decode("utf-8", "replace")
            content = json.dumps(self.server.reply_factory(prompt))
        else:
            content = json.dumps(self.server.reply)

        if "generateContent" in self.path:
            self._send(
                200,
                {
                    "candidates": [
                        {"content": {"parts": [{"text": content}]}}
                    ]
                },
            )
            return
        self._send(
            200,
            {
                "id": "mock-1",
                "object": "chat.completion",
                "model": "mock-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
            },
        )


class MockCortex:
    """Context manager around a loopback OpenAI-compatible endpoint."""

    def __init__(self):
        self._server = _Server(_Handler)
        self._thread = threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.002}
        )

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._server.shutdown()
        self._thread.join(5)
        self._server.server_close()
        return False

    @property
    def url(self):
        return "http://127.0.0.1:%d" % self._server.server_address[1]

    @property
    def raw_bodies(self):
        return list(self._server.raw_bodies)

    @property
    def paths(self):
        return list(self._server.paths)

    def set_reply(self, reply: dict):
        self._server.reply = dict(reply)
        self._server.reply_as_text = None

    def set_raw_content(self, text: str):
        self._server.reply_as_text = text

    def set_reply_factory(self, factory):
        """Let a test build the reply from the prompt it actually received."""
        self._server.reply_factory = factory

    def fail_with(self, status: int):
        self._server.status = status

    def reset(self):
        self._server.raw_bodies.clear()
        self._server.paths.clear()
        self._server.headers.clear()
        self._server.reply = dict(DEFAULT_REPLY)
        self._server.status = 200
        self._server.reply_as_text = None
        self._server.reply_factory = None
