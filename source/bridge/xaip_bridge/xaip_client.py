"""Strict loopback client for the XAIP_CORE v24.0.1 Command Deck.

Wire contract measured from ``xaip/cognition/brain_server.py``:
  * capability bootstrap from ``GET /`` (meta ``xaip-capability``), 64 hex chars
  * ``X-XAIP-Token`` on every ``/api/*`` call
  * ``Host: 127.0.0.1:<port>``
  * ``Content-Type: application/json`` exactly, no charset parameter
  * one ``Content-Length``, never ``Transfer-Encoding``
"""

from __future__ import annotations

import json
import re
import time
from http.client import HTTPConnection
from urllib.parse import urlsplit

CAPABILITY_RE = re.compile(r'name="xaip-capability" content="([a-f0-9]{64})"')


class XAIPError(RuntimeError):
    def __init__(self, message, *, status=None, code=None, body=None):
        super().__init__(message)
        self.status = status
        self.code = code
        self.body = body or {}


class XAIPClient:
    def __init__(
        self,
        base_url="http://127.0.0.1:8765",
        *,
        timeout=30.0,
        retry_attempts=8,
        retry_delay=0.15,
    ):
        parts = urlsplit(base_url)
        if parts.scheme != "http":
            raise ValueError("Ring 0 only speaks plain http on loopback")
        self.host = parts.hostname or "127.0.0.1"
        if self.host not in {"127.0.0.1", "localhost"}:
            raise ValueError("Ring 0 client refuses non-loopback hosts")
        self.port = parts.port or 8765
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.retry_attempts = retry_attempts
        self.retry_delay = retry_delay
        self.capability: str | None = None

    # -- lifecycle -------------------------------------------------------
    def __enter__(self):
        if self.capability is None:
            self.bootstrap()
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def close(self):
        self.capability = None

    # -- transport -------------------------------------------------------
    def _connection(self):
        return HTTPConnection(self.host, self.port, timeout=self.timeout)

    def _decode(self, raw: bytes):
        if not raw:
            return {}
        try:
            return json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeError):
            return {"status": "invalid_response", "message": "non-JSON reply"}

    def bootstrap(self) -> str:
        """Read the ephemeral capability from the Command Deck HTML."""
        connection = self._connection()
        try:
            connection.request("GET", "/")
            response = connection.getresponse()
            body = response.read().decode("utf-8", "replace")
            code = response.status
        finally:
            connection.close()
        match = CAPABILITY_RE.search(body)
        if code != 200 or match is None:
            raise XAIPError(
                "Command Deck capability bootstrap failed",
                status="bootstrap_failed",
                code=code,
            )
        self.capability = match.group(1)
        return self.capability

    def _request(
        self,
        method: str,
        path: str,
        body: dict | None = None,
        *,
        auth: bool = True,
        allow_refresh: bool = True,
        attempt: int = 0,
    ) -> dict:
        if auth and self.capability is None:
            self.bootstrap()

        headers: dict[str, str] = {}
        payload = None
        if body is not None:
            payload = json.dumps(body, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if auth and self.capability:
            headers["X-XAIP-Token"] = self.capability

        connection = self._connection()
        try:
            connection.request(method, path, body=payload, headers=headers)
            response = connection.getresponse()
            raw = response.read()
            code = response.status
        finally:
            connection.close()

        data = self._decode(raw)

        if code == 403 and auth and allow_refresh:
            self.bootstrap()
            return self._request(
                method, path, body, auth=auth, allow_refresh=False, attempt=attempt
            )
        if (
            code == 409
            and data.get("status") == "mission_busy"
            and attempt < self.retry_attempts
        ):
            time.sleep(min(2.0, self.retry_delay * (2**attempt)))
            return self._request(
                method, path, body, auth=auth, allow_refresh=allow_refresh, attempt=attempt + 1
            )
        if code >= 400:
            raise XAIPError(
                data.get("message") or f"Ring 0 returned HTTP {code}",
                status=data.get("status"),
                code=code,
                body=data,
            )
        return data

    def _get(self, path: str) -> dict:
        return self._request("GET", path)

    def _post(self, path: str, body: dict) -> dict:
        return self._request("POST", path, body)

    # -- read-only -------------------------------------------------------
    def status(self) -> dict:
        return self._get("/api/status")

    def memory(self) -> dict:
        return self._get("/api/memory")

    def ask(self, text: str, mode: str = "query_knowledge", **extra) -> dict:
        return self._post("/api/ask", {"text": text, "mode": mode, **extra})

    def teach_phrase(self, text: str, canonical_command: str) -> dict:
        return self.ask(text, mode="teach_phrase", canonical_command=canonical_command)

    # -- tasks -----------------------------------------------------------
    def projectx(self, text: str, root_dir: str, mode: str = "execute", **extra) -> dict:
        return self._post(
            "/api/projectx",
            {"text": text, "root_dir": str(root_dir), "mode": mode, **extra},
        )

    def projectx_plan(self, text: str, root_dir: str, **extra) -> dict:
        return self.projectx(text, root_dir, mode="plan", **extra)

    def projectx_execute(self, text: str, root_dir: str, **extra) -> dict:
        return self.projectx(text, root_dir, mode="execute", **extra)

    def undo(self, tx_id: str, reason: str = "") -> dict:
        return self._post("/api/undo", {"tx_id": tx_id, "reason": reason})

    def companion(self, action: str, **kwargs) -> dict:
        return self._post("/api/companion", {"action": action, **kwargs})
