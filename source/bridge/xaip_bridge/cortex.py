"""Path C dual-backend Cortex: masked frontier burst, local GTX 1070 fallback.

The Cortex is a *language* engine, never an authority. It sees only masked
context, it returns strict JSON, and anything it proposes is rehydrated and
pushed back through ``blast_gate.py`` before Ring 0 ever hears about it.

Backends, in selection order:

1. OpenAI-compatible (Fireworks, DeepSeek, OpenAI, OpenRouter, ollama/llama-server)
2. Native Gemini REST
3. Deterministic offline fallback that tells the truth

Standard library only: ``urllib.request`` with a hard timeout.
"""

from __future__ import annotations

import json
import os
import socket
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from xaip_bridge.fuzzy_router import ConversationState
from xaip_bridge.symbolic_masker import (
    DEFAULT_TIER,
    MaskedPayload,
    SymbolicMasker,
)

DEFAULT_TIMEOUT = 12.0
HISTORY_TURNS = 8
DEFAULT_GEMINI_MODEL = "gemini-2.0-flash"

LOCAL_CANDIDATES = ("http://127.0.0.1:11434/v1", "http://127.0.0.1:8080/v1")

OFFLINE_MESSAGE = (
    "I'm offline right now with no local model running, so I can still run all "
    "your workspace actions locally - set an API key or start Ollama if you want "
    "open conversation."
)
TRANSPORT_FAILURE = (
    "I couldn't reach the language model just now, but your workspace actions "
    "still work locally. Want me to try again?"
)

SYSTEM_PROMPT = """You are ProjectX, a warm, concise local companion living on the owner's Windows machine.

Rules you must follow:
- Reply in 1-3 spoken sentences. Never dump JSON, tables or code unless explicitly asked.
- You see de-identified placeholders like <FILE_01>, <DIR_01>, <USER_01>. Use them verbatim when you refer to something.
- You cannot act yourself. You may *propose* one action and the safety gate decides.
- If you are unsure what the owner means, set needs_clarification true and ask one short question.
- Never invent file contents, paths, or results you were not given.

Respond with exactly this JSON shape and nothing else:
{"reply": "<what you say aloud>", "proposed_action": {"intent": "<copy|move|rename|inspect|list|undo|chat>", "target_symbol": "<FILE_01|null>", "dest_symbol": "<DIR_01|null>", "canonical_command": "<canonical workspace command or null>"} or null, "needs_clarification": <true|false>}"""

ACTION_KEYS = {"intent", "target_symbol", "dest_symbol", "canonical_command"}


@dataclass
class CortexReply:
    reply: str
    proposed_action: dict | None = None
    needs_clarification: bool = False
    backend: str = "offline"
    latency_ms: float = 0.0
    payload: MaskedPayload | None = None
    raw: str = ""


def _strip_fences(text: str) -> str:
    value = (text or "").strip()
    if value.startswith("```"):
        value = value.split("\n", 1)[1] if "\n" in value else value
        if value.rstrip().endswith("```"):
            value = value.rstrip()[:-3]
    return value.strip()


def parse_reply(text: str) -> dict:
    """Parse the Cortex JSON contract, degrading to plain prose on failure."""
    cleaned = _strip_fences(text)
    candidate = cleaned
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        candidate = cleaned[start : end + 1]

    parsed: Any = None
    try:
        parsed = json.loads(candidate)
    except (ValueError, TypeError):
        parsed = None

    if not isinstance(parsed, dict):
        fallback = cleaned or "I'm here."
        return {"reply": fallback, "proposed_action": None, "needs_clarification": False}

    reply = parsed.get("reply")
    if not isinstance(reply, str) or not reply.strip():
        reply = cleaned

    action = parsed.get("proposed_action")
    if isinstance(action, dict):
        action = {key: action.get(key) for key in ACTION_KEYS if key in action}
        if not isinstance(action.get("intent"), str) or not action["intent"].strip():
            action = None
    else:
        action = None

    return {
        "reply": reply.strip(),
        "proposed_action": action,
        "needs_clarification": bool(parsed.get("needs_clarification", False)),
    }


def _port_open(host: str, port: int, timeout: float = 0.15) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def detect_local_server() -> str | None:
    """Find an already-running local OpenAI-compatible server, if any."""
    for url in LOCAL_CANDIDATES:
        host = "127.0.0.1"
        port = int(url.split(":")[2].split("/")[0])
        if _port_open(host, port):
            return url
    return None


class CortexClient:
    """Implements Ring 1's ``CortexAdapter`` protocol plus a structured path."""

    def __init__(
        self,
        masker: SymbolicMasker,
        url: str | None = None,
        key: str | None = None,
        model: str | None = None,
        provider: str | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        history_turns: int = HISTORY_TURNS,
        context: dict | None = None,
    ):
        self.masker = masker
        self.url = url if url is not None else os.environ.get("XAIP_CORTEX_URL") or None
        self.key = key if key is not None else os.environ.get("XAIP_CORTEX_KEY") or None
        self.model = model if model is not None else os.environ.get("XAIP_CORTEX_MODEL") or None
        self.provider = (provider or os.environ.get("XAIP_CORTEX_PROVIDER") or "auto").lower()
        self.timeout = min(float(timeout), DEFAULT_TIMEOUT)
        self.history_turns = max(0, int(history_turns))
        self.history: list[tuple[str, str]] = []
        self.context = context or {}
        self._local_detect = True
        self._backend: str | None = None

    # -- protocol --------------------------------------------------------
    def respond(self, text: str, state: ConversationState | None = None) -> str:
        return self.converse(text, state).reply

    # -- configuration ---------------------------------------------------
    def disable_local_detect(self) -> None:
        self._local_detect = False

    def reset_history(self) -> None:
        self.history = []

    @property
    def backend_name(self) -> str:
        return self._backend or self._resolve()[0]

    def _resolve(self) -> tuple[str, str | None, str | None]:
        """Return ``(backend, url, model)``."""
        provider = self.provider
        if provider == "offline":
            return "offline", None, None
        if provider == "gemini":
            return "gemini", self.url, self.model or DEFAULT_GEMINI_MODEL
        if provider in {"openai", "openai_compatible"}:
            return "openai", self.url, self.model or "gpt-4o-mini"

        # auto
        if self.url and self.key:
            return "openai", self.url, self.model or "gpt-4o-mini"
        if os.environ.get("GEMINI_API_KEY"):
            return "gemini", self.url, self.model or DEFAULT_GEMINI_MODEL
        if self.url:
            return "openai", self.url, self.model or "gpt-4o-mini"
        if self._local_detect:
            local = detect_local_server()
            if local:
                return "openai", local, self.model or "llama3"
        return "offline", None, None

    # -- prompting -------------------------------------------------------
    def _history_messages(self) -> list[dict]:
        messages: list[dict] = []
        for user_text, assistant_text in self.history[-self.history_turns :]:
            messages.append({"role": "user", "content": user_text})
            messages.append({"role": "assistant", "content": assistant_text})
        return messages

    def _compose(
        self,
        text: str,
        snippet: str | None,
        snippet_path: str | None,
    ) -> MaskedPayload:
        blocks: list[str] = []
        if self.context:
            root = str(getattr(self.masker, "root", "")).rstrip("\\/").lower()
            rendered: list[str] = []
            for key, value in sorted(self.context.items()):
                if not value:
                    continue
                # The workspace root is structural, not a referent: keep it out
                # of the symbol alphabet so the Cortex cannot confuse it with a
                # folder the owner actually named.
                if root and str(value).rstrip("\\/").lower() == root:
                    value = "<workspace>"
                rendered.append(f"{key}={value}")
            if rendered:
                blocks.append(" ".join(rendered))
        blocks.append(text)
        assembled = "\n".join(blocks)
        return self.masker.mask_text(
            assembled, snippet=snippet, snippet_path=snippet_path
        )

    # -- transport -------------------------------------------------------
    def _post(self, url: str, payload: dict, headers: dict) -> str:
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(url, data=body, method="POST")
        for key, value in headers.items():
            request.add_header(key, value)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return response.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as error:
            # Surface the provider's own explanation instead of a bare status.
            detail = ""
            try:
                detail = error.read().decode("utf-8", "replace")[:400]
            except Exception:  # noqa: BLE001
                pass
            raise RuntimeError(f"HTTP {error.code}: {detail}".strip()) from error

    def _extract_openai(self, raw: str) -> str:
        try:
            data = json.loads(raw)
            return data["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError):
            return raw

    def _extract_gemini(self, raw: str) -> str:
        try:
            data = json.loads(raw)
            parts = data["candidates"][0]["content"]["parts"]
            return "".join(part.get("text", "") for part in parts)
        except (ValueError, KeyError, IndexError, TypeError):
            return raw

    def _openai_url(self, base: str) -> str:
        cleaned = base.rstrip("/")
        if cleaned.endswith("/chat/completions"):
            return cleaned
        return cleaned + "/chat/completions"

    def _gemini_url(self, base: str | None, model: str) -> str:
        if base and "generateContent" in base:
            return base
        root = (base or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
        return f"{root}/models/{model}:generateContent"

    # -- main ------------------------------------------------------------
    def converse(
        self,
        text: str,
        state: ConversationState | None = None,
        *,
        snippet: str | None = None,
        snippet_path: str | None = None,
    ) -> CortexReply:
        started = time.perf_counter()
        payload = self._compose(text, snippet, snippet_path)
        backend, url, model = self._resolve()
        self._backend = backend

        if backend == "offline":
            return CortexReply(
                reply=OFFLINE_MESSAGE,
                proposed_action=None,
                needs_clarification=False,
                backend="offline",
                latency_ms=round((time.perf_counter() - started) * 1000, 2),
                payload=payload,
            )

        # Resolve the concrete target *before* any socket opens, so the air-gap
        # guard inspects the host that would really be contacted. A Gemini
        # client has no custom URL and that is not the same thing as offline.
        if backend == "gemini":
            key = self.key or os.environ.get("GEMINI_API_KEY") or ""
            if not key:
                return CortexReply(
                    reply=OFFLINE_MESSAGE,
                    proposed_action=None,
                    needs_clarification=False,
                    backend="offline",
                    latency_ms=round((time.perf_counter() - started) * 1000, 2),
                    payload=payload,
                )
            target = self._gemini_url(url, model or DEFAULT_GEMINI_MODEL)
        else:
            if not url:
                return CortexReply(
                    reply=OFFLINE_MESSAGE,
                    proposed_action=None,
                    needs_clarification=False,
                    backend="offline",
                    latency_ms=round((time.perf_counter() - started) * 1000, 2),
                    payload=payload,
                )
            key = self.key
            target = self._openai_url(url)

        self.masker.guard_url(target)

        prompt = payload.for_cortex()
        try:
            if backend == "gemini":
                separator = "&" if "?" in target else "?"
                body = {
                    "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                    "contents": self._gemini_messages(prompt),
                    "generationConfig": {"temperature": 0.3, "maxOutputTokens": 500},
                }
                raw = self._post(
                    f"{target}{separator}key={key}",
                    body,
                    {"Content-Type": "application/json"},
                )
                content = self._extract_gemini(raw)
            else:
                headers = {"Content-Type": "application/json"}
                if key:
                    headers["Authorization"] = f"Bearer {key}"
                body = {
                    "model": model,
                    "messages": [{"role": "system", "content": SYSTEM_PROMPT}]
                    + self._history_messages()
                    + [{"role": "user", "content": prompt}],
                    "temperature": 0.3,
                    "max_tokens": 500,
                }
                raw = self._post(target, body, headers)
                content = self._extract_openai(raw)
        except Exception as error:  # noqa: BLE001 - transport must never crash the loop
            return CortexReply(
                reply=TRANSPORT_FAILURE,
                proposed_action=None,
                needs_clarification=False,
                backend=backend,
                latency_ms=round((time.perf_counter() - started) * 1000, 2),
                payload=payload,
                raw=str(error),
            )

        parsed = parse_reply(content)
        self._remember(prompt, parsed["reply"])
        return CortexReply(
            reply=parsed["reply"],
            proposed_action=parsed["proposed_action"],
            needs_clarification=parsed["needs_clarification"],
            backend=backend,
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
            payload=payload,
            raw=content,
        )

    def _gemini_messages(self, prompt: str) -> list[dict]:
        contents: list[dict] = []
        for user_text, assistant_text in self.history[-self.history_turns :]:
            contents.append({"role": "user", "parts": [{"text": user_text}]})
            contents.append({"role": "model", "parts": [{"text": assistant_text}]})
        contents.append({"role": "user", "parts": [{"text": prompt}]})
        return contents

    def _remember(self, user_text: str, assistant_text: str) -> None:
        if self.history_turns <= 0:
            return
        self.history.append((user_text, assistant_text))
        if len(self.history) > self.history_turns:
            self.history = self.history[-self.history_turns :]
