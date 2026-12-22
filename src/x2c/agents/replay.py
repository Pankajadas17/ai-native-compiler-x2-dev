"""Replay cache for the agents' model calls (G94).

Why: a real model costs money and answers a little differently each time, so the same agent run cannot be repeated or
compared. This saves every HTTP answer from the model provider (OpenRouter or Groq) on disk, keyed by the exact request
(method + address + body: the model, the prompt, the tools and the settings). The same request later gets the saved
answer: no network call, no cost, the identical result.

Switched on by an environment variable, off by default (nothing changes unless you set it):
    BM_LLM_REPLAY=record   call the provider and save every answer
    BM_LLM_REPLAY=replay   use saved answers only; a request with no saved answer stops with a clear error (never calls)
    BM_LLM_REPLAY=auto     use a saved answer when there is one, else call the provider and save the answer
    BM_LLM_REPLAY_DIR      where the answers live (default reports/llm_replay); one JSON file per request

The API key is never saved: only the request's address and body make the key, and only the answer is stored.
"""
import base64
import hashlib
import json
import os
from pathlib import Path

import httpx

MODES = ("record", "replay", "auto")
DEFAULT_DIR = "reports/llm_replay"


class ReplayMissing(RuntimeError):
    """BM_LLM_REPLAY=replay and this request has no saved answer."""


def mode():
    m = os.environ.get("BM_LLM_REPLAY", "").strip().lower()
    if m and m not in MODES:
        raise ValueError(f"BM_LLM_REPLAY={m!r}: use one of {', '.join(MODES)} (or leave it empty)")
    return m or None


def folder():
    return Path(os.environ.get("BM_LLM_REPLAY_DIR") or DEFAULT_DIR)


def request_key(request: httpx.Request) -> str:
    body = request.content or b""
    try:                                  # the same JSON in a different key order is the same request
        body = json.dumps(json.loads(body), sort_keys=True, separators=(",", ":")).encode()
    except ValueError:
        pass
    h = hashlib.sha256()
    for part in (request.method.encode(), str(request.url).encode(), body):
        h.update(part)
        h.update(b"\0")
    return h.hexdigest()


def _path(key):
    return folder() / f"{key}.json"


_KEEP_HEADERS = ("content-type",)


def _load(request):
    p = _path(request_key(request))
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    return httpx.Response(d["status"], headers=d.get("headers", {}), content=base64.b64decode(d["body"]), request=request)


def _save(request, response, content):
    p = _path(request_key(request))
    p.parent.mkdir(parents=True, exist_ok=True)
    rec = {"status": response.status_code,
           "headers": {k: v for k, v in response.headers.items() if k.lower() in _KEEP_HEADERS},
           "body": base64.b64encode(content).decode(), "method": request.method,
           "url": str(request.url.copy_with(query=None))}
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1))
    tmp.replace(p)


def _missing(request):
    return ReplayMissing(f"BM_LLM_REPLAY=replay: no saved answer for this request ({request.method} {request.url.path}, "
                         f"key {request_key(request)[:12]}) in {folder()}. Run once with BM_LLM_REPLAY=record (or auto).")


class ReplayTransport(httpx.BaseTransport):
    """For sync clients (Groq)."""
    def __init__(self, inner=None, the_mode=None):
        self.inner, self.mode = inner or httpx.HTTPTransport(), the_mode or mode()

    def handle_request(self, request):
        if self.mode in ("replay", "auto"):
            hit = _load(request)
            if hit is not None:
                return hit
            if self.mode == "replay":
                raise _missing(request)
        r = self.inner.handle_request(request)
        content = r.read()
        if r.status_code < 400:                          # only real answers; an error must be retried, never replayed
            _save(request, r, content)
        return httpx.Response(r.status_code, headers=r.headers, content=content, request=request)

    def close(self):
        self.inner.close()


class AsyncReplayTransport(httpx.AsyncBaseTransport):
    """For async clients (OpenRouter through the agents SDK)."""
    def __init__(self, inner=None, the_mode=None):
        self.inner, self.mode = inner or httpx.AsyncHTTPTransport(), the_mode or mode()

    async def handle_async_request(self, request):
        if self.mode in ("replay", "auto"):
            hit = _load(request)
            if hit is not None:
                return hit
            if self.mode == "replay":
                raise _missing(request)
        r = await self.inner.handle_async_request(request)
        content = await r.aread()
        if r.status_code < 400:
            _save(request, r, content)
        return httpx.Response(r.status_code, headers=r.headers, content=content, request=request)

    async def aclose(self):
        await self.inner.aclose()


def sync_http_client(timeout=None):
    """An httpx.Client with the replay cache, or None when BM_LLM_REPLAY is not set (the SDK's own client is used)."""
    if not mode():
        return None
    return httpx.Client(transport=ReplayTransport(), timeout=timeout)


def async_http_client(timeout=None):
    if not mode():
        return None
    return httpx.AsyncClient(transport=AsyncReplayTransport(), timeout=timeout)
