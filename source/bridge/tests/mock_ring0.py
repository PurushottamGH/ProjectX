"""Strict local mock of the XAIP_CORE v24.0.1 loopback Command Deck.

It enforces the exact wire contract measured in Sprint 1 so that a client
which is sloppy about headers cannot pass the suite by accident.
"""

from __future__ import annotations

import json
import re
import secrets
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

CAPABILITY_RE = re.compile(r'name="xaip-capability" content="([a-f0-9]{64})"')

HTML = (
    "<!doctype html><html><head>"
    '<meta name="xaip-capability" content="__CAPABILITY__">'
    "</head><body>mock deck</body></html>"
)


class _Server(HTTPServer):
    allow_reuse_address = False

    def __init__(self, handler):
        self.capability = secrets.token_hex(32)
        self.violations: list[str] = []
        self.requests: list[dict] = []
        self.busy_once = False
        self.collide_once = False
        self.protection_once = False
        self.teach_rejected = False
        self.status_calls = 0
        super().__init__(("127.0.0.1", 0), handler)

    def get_request(self):
        connection, address = super().get_request()
        connection.settimeout(5)
        return connection, address


class _Handler(BaseHTTPRequestHandler):
    server_version = "MockXAIP"
    sys_version = ""

    def log_message(self, *args):
        pass

    # -- helpers ---------------------------------------------------------
    def _violation(self, message, code=403):
        self.server.violations.append(message)
        self._send(code, {"status": "invalid_request", "message": message})

    def _send(self, code, value):
        data = json.dumps(value).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
        self.close_connection = True

    def _check_common(self):
        port = self.server.server_address[1]
        hosts = self.headers.get_all("Host", [])
        if len(hosts) != 1 or hosts[0] not in {
            "127.0.0.1:%d" % port,
            "localhost:%d" % port,
        }:
            self._violation("bad Host header: %r" % (hosts,))
            return False
        if self.headers.get_all("Transfer-Encoding"):
            self._violation("Transfer-Encoding is forbidden")
            return False
        return True

    def _check_token(self):
        tokens = self.headers.get_all("X-XAIP-Token", [])
        if len(tokens) != 1 or tokens[0] != self.server.capability:
            self._violation("bad X-XAIP-Token")
            return False
        return True

    def _body(self):
        types = self.headers.get_all("Content-Type", [])
        if len(types) != 1 or types[0] != "application/json":
            self._violation("Content-Type must be exactly application/json", 415)
            return None
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1 or not lengths[0].isdigit():
            self._violation("single Content-Length required")
            return None
        raw = self.rfile.read(int(lengths[0]))
        try:
            body = json.loads(raw.decode("utf-8"))
        except ValueError:
            self._violation("malformed JSON")
            return None
        if not isinstance(body, dict):
            self._violation("body must be an object")
            return None
        return body

    # -- routes ----------------------------------------------------------
    def do_GET(self):
        if not self._check_common():
            return
        if self.path == "/":
            data = HTML.replace("__CAPABILITY__", self.server.capability).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            self.close_connection = True
            return
        if not self._check_token():
            return
        self.server.requests.append({"method": "GET", "path": self.path})
        if self.path == "/api/status":
            self.server.status_calls += 1
            self._send(
                200,
                {
                    "schema": "xaip-brain-status-v1",
                    "success": True,
                    "status": "ok",
                    "cycle": 3,
                    "version": "24.0.1",
                    "memory_counts": {
                        "concepts": 1,
                        "schemas": 2,
                        "tools": 3,
                        "phrases": 4,
                        "facts": 5,
                        "relations": 6,
                    },
                    "authentication": {
                        "checkpoint": True,
                        "dossier": True,
                        "workspace_binding": True,
                        "algorithm": "HMAC-SHA256",
                    },
                    "runtime_dependencies": [],
                },
            )
            return
        if self.path == "/api/memory":
            self._send(
                200,
                {
                    "CONCEPT|": [],
                    "SCHEMA|": [],
                    "TOOL|": [],
                    "PHRASE|": [],
                    "FACT|": [],
                    "RELATION|": [],
                    "status": "ok",
                },
            )
            return
        self._send(404, {"status": "not_found"})

    def do_POST(self):
        if not self._check_common():
            return
        if not self._check_token():
            return
        body = self._body()
        if body is None:
            return
        self.server.requests.append(
            {"method": "POST", "path": self.path, "body": body}
        )
        if self.path == "/api/projectx":
            self._projectx(body)
            return
        if self.path == "/api/undo":
            tx_id = body.get("tx_id")
            if not isinstance(tx_id, str) or not tx_id.strip():
                self._send(
                    400,
                    {
                        "status": "invalid_request",
                        "message": "tx_id must contain between 1 and 4096 characters",
                    },
                )
                return
            self._send(
                200,
                {
                    "status": "undone",
                    "success": True,
                    "tx_id": tx_id,
                },
            )
            return
        if self.path == "/api/ask":
            if body.get("mode") == "teach_phrase" and self.server.teach_rejected:
                self._send(
                    200,
                    {
                        "accepted": 0,
                        "rejected": 1,
                        "candidates_tried": 1,
                        "results": [
                            {
                                "kind": "phrase",
                                "reason": (
                                    "canonical utterance is not a deterministic XAIP command"
                                ),
                            }
                        ],
                    },
                )
                return
            self._send(
                200,
                {
                    "status": "ok",
                    "answer": "Sample text says alpha bravo charlie.",
                    "evidence": ["docs/sample.txt#sha256:deadbeef"],
                },
            )
            return
        if self.path == "/api/companion":
            self._send(200, {"status": "ok", "response": "Companion ready."})
            return
        self._send(404, {"status": "not_found"})

    def _projectx(self, body):
        if self.server.busy_once:
            self.server.busy_once = False
            self._send(
                409,
                {
                    "status": "mission_busy",
                    "message": "A mission owns the disk and memory transaction",
                },
            )
            return
        text = body.get("text", "")
        mode = body.get("mode", "execute")
        if mode == "plan":
            self._send(
                200,
                {
                    "schema": "projectx-task-result-v1",
                    "status": "planned",
                    "success": True,
                    "task_id": "task-plan-1",
                    "tx_id": None,
                    "request_text": text,
                    "plan": {"actions": [], "summary": {"action_count": 0}},
                },
            )
            return
        if self.server.protection_once:
            self.server.protection_once = False
            self._send(
                200,
                {
                    "schema": "projectx-task-result-v1",
                    "status": "blocked",
                    "success": False,
                    "task_id": "task-protect-1",
                    "tx_id": None,
                    "request_text": text,
                    "clarification": (
                        "The virtual workspace violates a required safety constraint."
                    ),
                    "counterfactual": {
                        "safe": False,
                        "status": "blocked",
                        "violations": [
                            {
                                "kind": "protection_violation",
                                "source": "sample.txt",
                                "destination": "VoiceCopies/sample.txt",
                                "reason": "authenticated audit, referenced file or preserved project role",
                            }
                        ],
                    },
                    "result": [],
                },
            )
            return
        if self.server.collide_once:
            self.server.collide_once = False
            self._send(
                200,
                {
                    "schema": "projectx-task-result-v1",
                    "status": "clarification_required",
                    "success": False,
                    "task_id": "task-collide-1",
                    "tx_id": None,
                    "request_text": text,
                    "clarification": (
                        "VoiceCopies/sample.txt already exists. "
                        "Which destination or conflict rule should be used?"
                    ),
                    "result": [],
                },
            )
            return
        kind = "copy" if text.lower().startswith(("copy", "duplicate", "throw", "back")) else "move"
        # Ring 0 reports the file it actually moved. Echo whichever concrete
        # filename the request names; only fall back to the fixture default.
        named = re.search(r"\b([\w.-]+\.(?:txt|md|py|json|csv|log|pdf|docx?))\b", text,
                          re.IGNORECASE)
        source = named.group(1) if named else "sample.txt"
        folder = "VoiceCopies"
        lowered = text.lower()
        for marker in (" into ", " to ", " in ", " inside "):
            if marker in lowered:
                folder = text[lowered.index(marker) + len(marker):].strip().strip("./\\")
                break
        destination = f"{folder}/{source}"
        self._send(
            200,
            {
                "schema": "projectx-task-result-v1",
                "status": "completed",
                "success": True,
                "task_id": "task-exec-1",
                "tx_id": "tx-exec-1",
                "request_text": text,
                # Measured v24.0.1 shape: task entry wraps `changes`.
                "result": [
                    {
                        "status": "files_committed",
                        "tx_id": "tx-exec-1",
                        "before_score": 0.0,
                        "after_score": 0.25,
                        "changes": [
                            {
                                "kind": kind,
                                "source": source,
                                "destination": destination,
                                "sha256": "0" * 64,
                                "size": 69,
                            }
                        ],
                        "files": {},
                        "verification": {"constraints_compliant": True},
                    }
                ],
            },
        )


class MockRing0:
    """Context manager around a strict in-process mock Command Deck."""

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
    def violations(self):
        return list(self._server.violations)

    @property
    def requests(self):
        return list(self._server.requests)

    def set_busy_once(self):
        self._server.busy_once = True

    def set_collide_once(self):
        self._server.collide_once = True

    def set_protection_violation_once(self):
        self._server.protection_once = True

    def set_teach_rejected(self):
        self._server.teach_rejected = True

    def rotate_capability(self):
        self._server.capability = secrets.token_hex(32)

    def reset(self):
        self._server.capability = secrets.token_hex(32)
        self._server.violations.clear()
        self._server.requests.clear()
        self._server.busy_once = False
        self._server.collide_once = False
        self._server.protection_once = False
        self._server.teach_rejected = False
        self._server.status_calls = 0


def seed_workspace(root: Path) -> Path:
    """Create the small, safe workspace used by the trace suite."""
    root = Path(root)
    (root / "VoiceCopies").mkdir(parents=True, exist_ok=True)
    (root / "backup").mkdir(parents=True, exist_ok=True)
    (root / "sample.txt").write_text(
        "ProjectX voice sample. Alpha bravo charlie.\n", encoding="utf-8"
    )
    (root / "notes.md").write_text("owner notes\n", encoding="utf-8")
    return root
