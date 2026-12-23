"""Merged modules: llm_client, harness."""
import asyncio
import json
import logging
import os
import re
import sys
import time
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path


# ====================================================================================================
# llm_client: The small fallback side of the agents (the main path is OpenAI's Agents SDK, x2c.agents.harness).
# ====================================================================================================

SYSTEM_PROMPT = """You are the verification agent for a compiler-to-hardware flow (BM Labs X2 / FABulous project).
Your tools run deterministic checks of a hardware behavioral model against an independent Python reference.
Rules:
1. Call run_suite first. If tests fail, call get_failures and use the diagnoses to explain likely causes.
2. Never state a number, pass/fail result or cause that did not come from a tool result.
3. Pass/fail is decided by the tools, never by you.
4. The evidence level is Python behavioral simulation. Never claim RTL, bitstream or silicon was verified.
5. Call run_suite with its DEFAULT arguments first (no arguments). Never reduce test coverage (do not lower n_random).
6. If run_suite shows no failures, also call run_workloads (conv layers tiled onto the PE array) and run_model_workloads (real BMsemi model layers).
7. When run_suite shows no failures, call coverage_gaps, then run_generated_tests with specs that target the missing
   classes (small, varied; never include expected values, the oracle computes them).
8. Then call list_workloads and run_benchmark to check real BMsemi workloads (read-only source). Report the findings it returns.
9. Finish with a short plain-text summary: what ran, counts, failure categories, suggested next check."""


@dataclass
class Action:
    kind: str                                  # "tool_calls" | "final"
    calls: list = field(default_factory=list)  # [(tool_name, args_dict), ...]
    text: str = ""


class MockLLM:
    """Rule-based stand-in for an LLM (NOT a real model). Lets us test the whole loop with no API key."""
    def start(self, goal, tool_schemas, system_prompt=None):
        self.last = None
        return Action("tool_calls", calls=[("run_suite", {})])

    def send_tool_results(self, results):
        name, res = results[0]
        if name == "run_suite" and res.get("failed"):
            return Action("tool_calls", calls=[("get_failures", {"report_path": res["report_path"]})])
        if name == "get_failures":
            cats = sorted({f["diagnosis"]["category"] for f in res.get("failures", [])})
            return Action("final", text=f"[mock] {res['failed_count']} of {res['total']} tests failed. "
                                        f"Diagnosed categories: {cats}. Suggest inspecting the X2 adapter/interface.")
        return Action("final", text="[mock] Suite finished with no failures reported by the tools.")


NON_CHAT_PATTERNS = ("whisper", "orpheus", "tts", "playai", "guard", "embed", "transcribe", "image", "lyria", "robotics",
                     "computer-use", "live", "translate", "native-audio", "compound")
MAX_CANDIDATES = 3          # primary + at most 2 fallbacks: a long chain only hides problems and burns time


def filter_chat_models(models):
    """Split model names into (usable, dropped): speech / image / embedding / safety models cannot run a tool-calling chat."""
    kept, dropped = [], []
    for m in models:
        (dropped if any(p in m.lower() for p in NON_CHAT_PATTERNS) else kept).append(m)
    return kept, dropped


def key_missing(name, mock=True):
    """The one message for a missing API key (Ubuntu: the keys live in ~/.config/x2c/keys.env, never in the project)."""
    return (f"{name} is not set in this terminal. Load it with:  . ~/.config/x2c/keys.env   (or: export {name}=your-key)"
            + (", or use --llm mock" if mock else ""))


class LLMUnavailable(RuntimeError):
    """The LLM provider could not be reached or kept failing (overload, rate limit, outage)."""


RETRYABLE = {429, 500, 502, 503, 504}
REQUEST_TIMEOUT_S = float(os.environ.get("BM_LLM_TIMEOUT_S", "45"))      # one HTTP request
CONVERSATION_BUDGET_S = float(os.environ.get("BM_LLM_BUDGET_S", "120"))  # all LLM calls of one agent run

_TRANSIENT_NAMES = {"APIConnectionError", "APITimeoutError", "ConnectError", "ReadTimeout", "ConnectTimeout"}


def _is_retryable(e):
    code = getattr(e, "status_code", None) or getattr(e, "code", None)
    return code in RETRYABLE or type(e).__name__ in _TRANSIENT_NAMES or is_content_filtered(code, str(e))


_UNSUITABLE_MSGS = ("does not support chat completions", "requires terms acceptance", "not supported with this model")


def _is_model_unsuitable(e):
    """A 400 that says THIS model cannot do the job (audio model, terms not accepted, no tool calling)."""
    return getattr(e, "status_code", None) == 400 and any(m in str(e).lower() for m in _UNSUITABLE_MSGS)


_FILTER_MSGS = ("content filter", "content_filter", "moderation", "flagged")


def is_content_filtered(status, message=""):
    """The provider's content filter refused this one request (seen: OpenRouter 403 "Request blocked by content filter:
    Content filter redaction would produce invalid tool call arguments"). Not a key problem: the next request may pass."""
    return status in (400, 403) and any(m in (message or "").lower() for m in _FILTER_MSGS)


def filter_details(e):
    """Who refused and why, from OpenRouter's error body: error.metadata has provider_name (the company hosting the model
    that refused), reasons and flagged_input (at most 100 characters) for a moderation refusal. {} when absent."""
    body = getattr(e, "body", None)
    err = body.get("error", body) if isinstance(body, dict) else None
    meta = err.get("metadata") if isinstance(err, dict) else None
    if not isinstance(meta, dict):
        return {}
    out = {k: meta[k] for k in ("provider_name", "reasons", "flagged_input", "provider_code") if meta.get(k) not in (None, "", [])}
    if isinstance(out.get("flagged_input"), str):
        out["flagged_input"] = out["flagged_input"][:100]
    return out


def refusal_text(e, details=None):
    """Everything OpenRouter said about a refusal, in one line: its message, the host, the reasons and the flagged text
    when it sent them, and says so plainly when it sent none of them (then nobody on our side can know more)."""
    details = details if details is not None else filter_details(e)
    body = getattr(e, "body", None)
    err = body.get("error", body) if isinstance(body, dict) else None
    msg = (err.get("message") if isinstance(err, dict) else None) or str(e)
    parts = [f'OpenRouter: "{str(msg)[:200]}"']
    if details.get("provider_name"):
        parts.append(f"host {details['provider_name']}")
    if details.get("reasons"):
        parts.append("reasons " + "; ".join(map(str, details["reasons"]))[:200])
    if details.get("flagged_input"):
        parts.append(f'flagged text "{details["flagged_input"]}"')
    if not details:
        parts.append("no host, reason or flagged text was given")
    return ", ".join(parts)


def ignored_providers():
    """Hosts OpenRouter must not send our requests to: BM_LLM_IGNORE_PROVIDERS (comma separated provider names, e.g. a
    host whose content filter refused us before), plus the ones this process learned from a refusal."""
    env = {p.strip() for p in os.environ.get("BM_LLM_IGNORE_PROVIDERS", "").split(",") if p.strip()}
    return sorted(env | _LEARNED_IGNORE)


_LEARNED_IGNORE = set()
_PINNED = {}                      # model -> the one host to try now (host rotation after an unnamed refusal)
MAX_HOSTS_TRIED = int(os.environ.get("BM_LLM_MAX_HOSTS", "4"))


def provider_routing(model=None):
    """OpenRouter's provider-routing field for the request body ({} when nothing is set).
    https://openrouter.ai/docs/guides/routing/provider-selection: provider.ignore = hosts to skip; provider.only = the
    hosts allowed; allow_fallbacks false = no other host. A pinned host is used during host rotation."""
    skip = ignored_providers()
    pin = _PINNED.get(model)
    if pin:
        return {"provider": {"only": [pin], "allow_fallbacks": False, **({"ignore": skip} if skip else {})}}
    return {"provider": {"ignore": skip}} if skip else {}


def model_hosts(model, base_url=None, fetch=None):
    """The hosts OpenRouter can send this model to: GET /models/{author}/{slug}/endpoints (no model call, no cost).
    Each host's routing slug: its tag (e.g. "deepinfra/fp8"), else its provider name. [] when the list cannot be read."""
    if "/" not in (model or ""):
        return []
    url = f"{(base_url or OPENROUTER_URL).rstrip('/')}/models/{model}/endpoints"
    try:
        if fetch is None:
            import urllib.request
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {os.environ.get('OPENROUTER_API_KEY', '')}"})
            with urllib.request.urlopen(req, timeout=15) as r:
                data = json.loads(r.read().decode("utf-8"))
        else:
            data = fetch(url)
        eps = ((data or {}).get("data") or {}).get("endpoints") or []
        out = []
        for e in eps:
            slug = e.get("tag") or e.get("provider_name")
            if slug and slug not in out:
                out.append(slug)
        return out
    except Exception:  # noqa: BLE001  (rotation is a best effort; without the list the next model or the code answers)
        return []


def is_provider_error(e):
    """An HTTP error from the LLM provider (has a numeric status), excluding auth problems (401/403), which must be fixed by a
    human. A content-filter refusal (403) is the provider's, not an auth problem."""
    code = getattr(e, "status_code", None)
    return isinstance(code, int) and (code not in (401, 403) or is_content_filtered(code, str(e)))


def _is_model_missing(e):
    return (getattr(e, "status_code", None) or getattr(e, "code", None)) == 404


def print_progress(msg):
    """Default progress sink: without this, retries look like a hang (one bug can take minutes of silent waiting)."""
    print(f"\n    [llm] {msg}", flush=True)


def _brief(e):
    """One-line error summary for progress output. A 429 says WHICH limit was hit and how much was used."""
    code = getattr(e, "status_code", None) or getattr(e, "code", None) or type(e).__name__
    text = " ".join(str(e).split())
    if code == 429:
        import re
        kind = re.search(r"\((TPM|TPD|RPM|RPD)\)", text)
        nums = re.search(r"Limit\s+(\d+),\s*Used\s+(\d+),\s*Requested\s+(\d+)", text)
        hint = _retry_hint_seconds(e)
        if kind or nums:
            return (f"429 rate limit {kind.group(1) if kind else '?'}"
                    + (f" (limit {nums.group(1)}, used {nums.group(2)}, requested {nums.group(3)})" if nums else "")
                    + (f", provider says wait {hint:g}s" if hint is not None else ""))
    return f"{code}: " + text[:100]


MAX_WAIT_S = float(os.environ.get("BM_LLM_MAX_WAIT_S", "45"))   # a rate-limit wait longer than this is not worth sitting through


def _retry_hint_seconds(e):
    """How long the provider says to wait ("try again in 2.16s", "9m12.5s", "1h2m", "250ms", or a Retry-After header), else None."""
    import re
    m = re.search(r"try again in\s+((?:\d+(?:\.\d+)?(?:ms|h|m|s))+)", str(e), re.I)
    if m:
        scale = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}
        return sum(float(v) * scale[u.lower()] for v, u in re.findall(r"(\d+(?:\.\d+)?)(ms|h|m|s)", m.group(1), re.I))
    headers = getattr(getattr(e, "response", None), "headers", None)
    try:
        return float(headers.get("retry-after")) if headers is not None and headers.get("retry-after") else None
    except (TypeError, ValueError):
        return None


def _is_quota_exhausted(e):
    """A 429 that will not clear soon (a daily limit, or a wait far longer than we are willing to sit through):
    retrying only burns time, so the caller should skip this model at once."""
    if getattr(e, "status_code", None) != 429:
        return False
    hint = _retry_hint_seconds(e)
    return "per day" in str(e).lower() or "(TPD)" in str(e) or (hint is not None and hint > MAX_WAIT_S)


def _retry_delay(e, n):
    """Seconds to wait before retry n+1. Normally 2/4/8s backoff. A 429 (rate limit) usually says how long to wait,
    and waiting exactly that long beats guessing. Capped at 30s."""
    backoff = 2 ** (n + 1)
    if getattr(e, "status_code", None) != 429:
        return backoff
    hint = _retry_hint_seconds(e)
    if hint is None:
        return backoff
    return min(30.0, max(1.0, hint + 0.5))


def call_with_fallback(models, attempt, retries, sleep, known_good=None, deadline=None, clock=time.monotonic, notify=None):
    """Provider-neutral resilience: for each model, retry transient errors with 2s/4s/8s backoff, then move to
    the next model. Auth / bad-request errors are NOT retried (they raise immediately).
    A 404 means two different things: a model that has NEVER answered in this session is probably retired or
    unavailable to this account (skip to the next model at once); a model that HAS answered before is much more
    likely hitting a transient routing/capacity problem (retry with backoff first).
    notify(text) is told about every skip, retry and give-up, so waiting is visible.
    attempt(model) -> response. Returns (model_used, response)."""
    known_good = known_good if known_good is not None else set()
    say = notify or (lambda text: None)
    last = None
    for model in models:
        for n in range(retries + 1):
            if deadline is not None and clock() >= deadline:
                raise LLMUnavailable(f"time budget exceeded while calling {list(models)}; last error: {str(last)[:300]}")
            try:
                resp = attempt(model)
                known_good.add(model)
                return model, resp
            except Exception as e:  # noqa: BLE001 - classified below
                if not (_is_retryable(e) or _is_model_missing(e) or _is_model_unsuitable(e)):
                    raise
                last = e
                if _is_quota_exhausted(e):
                    say(f"{model}: skipped, {_brief(e)} - not worth waiting for")
                    break
                if _is_model_unsuitable(e) or (_is_model_missing(e) and model not in known_good):
                    say(f"{model}: skipped ({_brief(e)})")
                    break                                   # unusable here (retired / audio model / terms not accepted)
                if n < retries:
                    delay = _retry_delay(e, n)
                    if deadline is not None and clock() + delay >= deadline:
                        raise LLMUnavailable(f"time budget exceeded while calling {list(models)}; last error: {str(last)[:300]}") from e
                    say(f"{model}: {_brief(e)}; retry {n + 1}/{retries} in {delay:g}s")
                    sleep(delay)
                else:
                    say(f"{model}: giving up after {retries + 1} attempts ({_brief(e)})")
    raise LLMUnavailable(f"LLM unavailable after retries and fallbacks ({list(models)}): {str(last)[:400]}")


class TokenPacer:
    """Keeps the tokens sent to ONE model under its tokens-per-minute (TPM) limit by waiting BEFORE a request,
    instead of sending it, being refused with a 429 and retrying. (Analogy: a rate limiter in front of an API.)
    wait(estimate) blocks until `estimate` tokens fit in the last `window` seconds; record(n) adds what was used."""
    def __init__(self, limit, clock=time.monotonic, sleep=time.sleep, window=60.0):
        self.limit, self.clock, self._sleep, self.window, self.events = limit, clock, sleep, window, []

    def _used(self):
        now = self.clock()
        self.events = [(t, n) for t, n in self.events if now - t < self.window]
        return now, sum(n for _, n in self.events)

    def wait(self, estimate, notify=None):
        waited = 0.0
        while self.limit > 0:
            now, used = self._used()
            if used + estimate <= self.limit or not self.events:
                break
            need, acc, delay = used + estimate - self.limit, 0, 1.0
            for t, n in self.events:                              # oldest first: when will enough tokens expire?
                acc += n
                if acc >= need:
                    delay = t + self.window - now
                    break
            delay = min(max(delay, 0.5), 30.0)
            if notify and waited == 0:
                notify(f"pacing: waiting ~{delay:.0f}s to stay under the {self.limit} tokens/min limit (avoids a 429)")
            self._sleep(delay)
            waited += delay
            if waited > 120:                                      # never stall forever on a bad estimate
                break
        return waited

    def record(self, tokens):
        self.events.append((self.clock(), int(tokens)))


_PACERS = {}      # one pacer per model, shared by every GroqLLM in this process (the evaluation makes one per bug)


def _pacer_for(model, clock=None, sleep=None):
    limit = int(os.environ.get("BM_GROQ_TPM", "0"))           # tokens/min to stay under; 0 = off (the default: pacing measured SLOWER than retrying)
    if model not in _PACERS or _PACERS[model].limit != limit:
        _PACERS[model] = TokenPacer(limit, clock or time.monotonic, sleep or time.sleep)
    return _PACERS[model]


def _compact(obj):
    """Drop null values (the LLM learns nothing from `"error": null`); every token sent counts against the TPM limit."""
    if isinstance(obj, dict):
        return {k: _compact(v) for k, v in obj.items() if v is not None}
    if isinstance(obj, list):
        return [_compact(v) for v in obj]
    return obj


class GroqLLM:
    """Groq (OpenAI-compatible chat completions + tool calling). Reads GROQ_API_KEY from the environment."""
    def __init__(self, model=None, client=None, fallback_models=None, retries=3, sleep=time.sleep):
        if client is None:
            from groq import Groq
            # SDK defaults are a 60 s read timeout AND 2 hidden retries per call; we control retries ourselves
            from x2c.agents import replay                  # G94: BM_LLM_REPLAY saves/replays answers; off = as before
            hc = replay.sync_http_client(timeout=REQUEST_TIMEOUT_S)
            client = Groq(timeout=REQUEST_TIMEOUT_S, max_retries=0, **({"http_client": hc} if hc else {}))
        self.client = client
        self.time_budget_s, self.clock = CONVERSATION_BUDGET_S, time.monotonic
        self._deadline = None
        self.model = model or os.environ.get("BM_GROQ_MODEL", "openai/gpt-oss-120b")
        env_fb = os.environ.get("BM_GROQ_FALLBACKS", "openai/gpt-oss-20b")
        fb = fallback_models if fallback_models is not None else [m.strip() for m in env_fb.split(",") if m.strip()]
        kept, dropped = filter_chat_models([self.model] + list(fb))
        if self.model in dropped:
            raise ValueError(f"'{self.model}' is not a chat / tool-calling model (speech, image, embedding or safety model). "
                             f"Check BM_GROQ_MODEL and --model.")
        self.notes = []
        if dropped:
            self.notes.append(f"ignored non-chat fallback models: {dropped}")
        if len(kept) > MAX_CANDIDATES:
            self.notes.append(f"fallback chain capped at {MAX_CANDIDATES - 1}; ignored: {kept[MAX_CANDIDATES:]}")
        self.fallbacks = kept[1:MAX_CANDIDATES]
        self.retries, self._sleep = retries, sleep
        self.notify = print_progress
        self.model_used = self.model
        self._no_reasoning = set()   # models that rejected the reasoning_effort setting
        self._good = set()           # models that have answered at least once in this session
        self.recoveries = 0          # answers rescued from a rejected pseudo tool call (see _recover_answer)

    def _create(self, model, messages, **kw):
        """The ONE place a Groq chat request is made: paces to the TPM limit, lowers gpt-oss reasoning effort
        (hidden reasoning tokens dominate the cost of a simple classification), and records the real token usage."""
        import json
        pacer = _pacer_for(model, self.clock, self._sleep)
        est = int((len(json.dumps(messages)) + len(json.dumps(kw.get("tools") or []))) / 3) + 400
        pacer.wait(est, self.notify)
        effort = os.environ.get("BM_GROQ_REASONING", "low").strip().lower()
        extra = {}
        if effort not in ("", "off", "none") and "gpt-oss" in model and model not in self._no_reasoning:
            extra = {"extra_body": {"reasoning_effort": effort}}
        try:
            resp = self.client.chat.completions.create(model=model, messages=messages, timeout=self._timeout(), **kw, **extra)
        except Exception as e:  # noqa: BLE001
            if extra and getattr(e, "status_code", None) == 400 and "reasoning" in str(e).lower():
                self._no_reasoning.add(model)               # this model/SDK does not take it: never send it again
                resp = self.client.chat.completions.create(model=model, messages=messages, timeout=self._timeout(), **kw)
            else:
                raise
        usage = getattr(resp, "usage", None)
        used = getattr(usage, "total_tokens", None)
        if isinstance(used, (int, float)) and used > 0:     # only REAL usage reported by the provider is counted
            pacer.record(used)
        return resp

    def _timeout(self):
        """Seconds for the next HTTP request: never lets one request run past the conversation budget."""
        if self._deadline is None:
            return REQUEST_TIMEOUT_S
        return max(1.0, min(REQUEST_TIMEOUT_S, self._deadline - self.clock()))

    def _answer_without_tools(self):
        """Last resort for 'Tool choice is none, but model called a tool': ask once more with tools omitted entirely."""
        msgs = self._messages + [{"role": "user", "content":
                                  "Give your final answer now as plain JSON text. Do not call any tool."}]
        _, resp = call_with_fallback([self.model] + self.fallbacks,
                                     lambda m: self._create(m, msgs),
                                     self.retries, self._sleep, self._good, self._deadline, self.clock, self.notify)
        return resp.choices[0].message.content or ""

    def describe(self):
        return (f"model={self.model} fallbacks={self.fallbacks} request_timeout={REQUEST_TIMEOUT_S:.0f}s "
                f"budget={self.time_budget_s:.0f}s" + (f" NOTES: {'; '.join(self.notes)}" if self.notes else ""))

    def _recover_answer(self, e):
        """Some models (e.g. gpt-oss) deliver their FINAL answer as a call to a tool that does not exist
        (typically 'json'); Groq rejects it with 400 tool_use_failed but returns the text in failed_generation.
        If that text is a call to an UNDECLARED tool, its arguments ARE the model's answer: return them as text.
        This is safe because every final answer is validated by code afterwards. Anything else: not recoverable."""
        import json
        import re
        if getattr(e, "status_code", None) != 400:
            return None
        body = getattr(e, "body", None)
        body = body if isinstance(body, dict) else {}
        err = body.get("error", body) if isinstance(body.get("error", body), dict) else {}
        if err.get("code") != "tool_use_failed" and "tool_use_failed" not in str(e) and "tool choice is none" not in str(e).lower():
            return None
        fg = err.get("failed_generation")
        if fg is None:
            m = re.search(r"failed_generation'?:\s*'(\{.*\})'", str(e), re.S)
            fg = m.group(1) if m else None
        try:
            call = json.loads(fg)
            name, args = call["name"], call["arguments"]
        except (TypeError, ValueError, KeyError):
            return None
        declared = {t["function"]["name"] for t in self._tools}
        if name in declared:
            return None                                   # a real tool call that was malformed: do not guess
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                return args or None
        return json.dumps(args) if isinstance(args, dict) else None

    def start(self, goal, tool_schemas, system_prompt=None):
        self._deadline = self.clock() + self.time_budget_s
        self._tools = [{"type": "function",
                        "function": {"name": t["name"], "description": t["description"],
                                     "parameters": t["input_schema"]}} for t in tool_schemas]
        self._messages = [{"role": "system", "content": system_prompt or SYSTEM_PROMPT},
                          {"role": "user", "content": goal}]
        return self._step()

    supports_force_final = True

    def send_text(self, text):
        """The end-of-turn check's reply (harness.plain_loop): one more user message, then the model continues."""
        self._messages.append({"role": "user", "content": text})
        return self._step()

    def send_tool_results(self, results, force_final=False):
        import json
        for call_id, (name, result) in zip(self._pending_ids, results):
            self._messages.append({"role": "tool", "tool_call_id": call_id, "content": json.dumps(_compact(result), separators=(",", ":"))})
        return self._step(force_final)

    def _step(self, force_final=False):
        import json
        choice = "none" if force_final else "auto"       # "none" = the model may not call tools this turn
        try:
            self.model_used, resp = call_with_fallback(
                [self.model] + self.fallbacks,
                lambda m: self._create(m, self._messages, tools=self._tools, tool_choice=choice),
                self.retries, self._sleep, self._good, self._deadline, self.clock, self.notify)
        except Exception as e:  # noqa: BLE001
            text = self._recover_answer(e)
            if text is None and "tool choice is none" in str(e).lower():
                text = self._answer_without_tools()          # forced-final turn, but the model tried a tool anyway
            if text is None:
                raise
            self.recoveries += 1
            self._messages.append({"role": "assistant", "content": text})
            return Action("final", text=text)
        msg = resp.choices[0].message
        tool_calls = getattr(msg, "tool_calls", None) or []
        if not tool_calls:
            self._messages.append({"role": "assistant", "content": msg.content or ""})
            return Action("final", text=msg.content or "")
        self._messages.append({"role": "assistant", "content": msg.content or "",
                               "tool_calls": [{"id": tc.id, "type": "function",
                                               "function": {"name": tc.function.name,
                                                            "arguments": tc.function.arguments or "{}"}}
                                              for tc in tool_calls]})
        self._pending_ids, calls = [], []
        for tc in tool_calls:
            self._pending_ids.append(tc.id)
            try:
                args = json.loads(tc.function.arguments or "{}")
                if not isinstance(args, dict):
                    raise ValueError
            except ValueError:
                args = {"_invalid_arguments": str(tc.function.arguments)}   # call_tool will reject it safely
            calls.append((tc.function.name, args))
        return Action("tool_calls", calls=calls)


class MockDebugLLM:
    """Rule-based stand-in for the debug LLM (NOT a real model): runs diagnose_report, answers with the top candidate."""
    def start(self, goal, tool_schemas, system_prompt=None):
        import re
        self.path = re.search(r"report_path=(\S+)", goal).group(1)
        return Action("tool_calls", calls=[("diagnose_report", {"report_path": self.path})])

    def send_tool_results(self, results):
        import json
        name, res = results[0]
        cands = res.get("rule_based_candidates") or []
        cause = cands[0] if cands else "unknown"
        return Action("final", text=json.dumps({
            "cause_id": cause, "confidence": "medium" if cands else "low",
            "explanation": f"[mock] top rule-based candidate from the diagnosis: {cause}",
            "proposed_fix": "see knowledge-base fix for this cause", "next_check": "rerun the failing test after the fix"}))


class MockMappingLLM:
    """Rule-based stand-in for the mapping LLM (NOT a real model): reads the graph, proposes the first allowed target per node."""
    def start(self, goal, tool_schemas, system_prompt=None):
        return Action("tool_calls", calls=[("describe_graph", {})])

    def send_tool_results(self, results, force_final=False):
        name, res = results[0]
        if name == "describe_graph":
            targets = {n["name"]: n["allowed_targets"][0] for n in res["nodes"]}
            return Action("tool_calls", calls=[("propose_assignment", {"targets": targets, "rationale": "[mock] first allowed target"})])
        return Action("final", text="[mock] proposed the first allowed target for every node")


class MockPlannerLLM:
    """Rule-based stand-in for the test-planning LLM (NOT a real model): coverage_gaps, then the baseline plan."""
    def start(self, goal, tool_schemas, system_prompt=None):
        return Action("tool_calls", calls=[("coverage_gaps", {})])

    def send_tool_results(self, results, force_final=False):
        from x2c.verification.agent_tools import baseline_plan
        if results[0][0] == "coverage_gaps":
            return Action("tool_calls", calls=[("run_generated_tests", {"specs": baseline_plan()})])
        return Action("final", text="[mock] generated the baseline plan covering the listed gaps")


# ====================================================================================================
# harness: The agents' harness: OpenAI's Agents SDK (the agent loop for GPT models), wrapped in ONE function. The models are
# ====================================================================================================

OPENROUTER_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "qwen/qwen3-coder"
DEFAULT_FALLBACKS = ()
# Each agent's model when no model is named (--model / llm_model input) and BM_LLM_MODEL is not set. From the A1-A4
# benchmark (benchmarks/, run 15, 2026-12-22, version 4: the pipeline's own tasks and settings, 3 models, the 2 repeats
# all three completed; rule in benchmarks/README.md): A1 qwen3-coder 92% / gpt-oss-120b 83% / nemotron 83% (a tie
# within qwen's spread) -> gpt-oss-120b, cheapest; A2 gpt-oss-120b and nemotron 100%, qwen 94% -> gpt-oss-120b, 3x
# cheaper; A3 all 96% -> gpt-oss-120b, cheapest; A4 qwen3-coder and nemotron 100%, gpt-oss-120b 98% -> qwen3-coder,
# cheaper. gpt-oss-120b also completed all 3 repeats with no error.
# Since 2026-12-23 the project owner's choice: nemotron writes the Verilog (A2; as good as gpt-oss-120b in run 15, about
# 3x the price), gpt-oss-120b does the rest (A4: 98 % in run 15, qwen3-coder 100 %). The other model is each one's
# fallback. Override one agent with BM_LLM_MODEL_A1 .. _A4.
AGENT_MODELS = {"A1": "openai/gpt-oss-120b", "A2": "nvidia/nemotron-3-ultra-550b-a55b",
                "A3": "openai/gpt-oss-120b", "A4": "openai/gpt-oss-120b"}
AGENT_FALLBACKS = {"A1": ("qwen/qwen3-coder",), "A2": ("openai/gpt-oss-120b",), "A3": ("qwen/qwen3-coder",),
                   "A4": ("qwen/qwen3-coder",)}
MODEL_MAX_TOKENS = {"nvidia/nemotron-3-ultra-550b-a55b": 16000}   # it reasons first: 8000 ran out before any answer
TEMPERATURE = 0          # the most repeatable answers; the model benchmark measures the agents with the same setting
DEFAULT_MAX_USD = 1.00
DEFAULT_MAX_TOKENS = 8000
PRICES = {"qwen/qwen3-coder": (0.30, 1.00), "openai/gpt-oss-120b": (0.09, 0.36),
          "nvidia/nemotron-3-ultra-550b-a55b": (0.50, 2.20), "openai/gpt-5.6-luna": (0.20, 1.20), "openai/gpt-5.6-terra": (2.00, 12.00),     # US$ per 1M tokens in / out
          "openai/gpt-5.6-sol": (5.00, 30.00)}  # used only when OpenRouter's own price list cannot be read
UNKNOWN_PRICE = (5.00, 30.00)                # a model with no known price is costed high, so the cap still protects
_SKIP = {}                                   # model -> why it is skipped for the rest of this run (not available)
_LIVE_PRICES = {}                            # model -> (in, out) US$ per 1M tokens, read from OpenRouter once per run


def reset_skipped():
    """Forget the skipped models, the hosts learned from refusals, and the price list read from OpenRouter (tests; a new run)."""
    _LEARNED_IGNORE.clear()
    _SKIP.clear()
    _LIVE_PRICES.clear()


def price_of(model):
    """(in, out) US$ per 1M tokens: OpenRouter's current price list, else PRICES, else None."""
    return _LIVE_PRICES.get(model) or PRICES.get(model) or PRICES.get(f"openai/{model}")


def estimate_usd(model, input_tokens, output_tokens):
    """Cost estimate from price_of(model); a model with no known price is costed at UNKNOWN_PRICE (on the high side)."""
    price = price_of(model) or UNKNOWN_PRICE
    return (input_tokens * price[0] + output_tokens * price[1]) / 1e6


async def _load_prices(client, model, log):
    """Read this model's price from OpenRouter's model list (no model call, no cost), once per run."""
    if model in _LIVE_PRICES:
        return
    try:
        page = await client.models.list()
        for m in page.data:
            pricing = getattr(m, "pricing", None) or (m.model_extra or {}).get("pricing") or {}
            if pricing.get("prompt") is not None and pricing.get("completion") is not None:
                _LIVE_PRICES[m.id] = (float(pricing["prompt"]) * 1e6, float(pricing["completion"]) * 1e6)
    except Exception as e:  # noqa: BLE001  (the price list is a convenience: PRICES or UNKNOWN_PRICE still apply)
        log("prices_unavailable", error=f"{type(e).__name__}: {str(e)[:200]}")
    if model not in _LIVE_PRICES:
        log("price_unknown", model=model, assumed=price_of(model) or UNKNOWN_PRICE)


def classify(status, code="", message=""):
    """filtered | auth | billing | quota | missing | busy | other, from the HTTP status, the error code and message.
    filtered (the provider's content filter refused one request) retries the same model once, then tries the next one.
    auth and other are raised; billing (402: no credit left; 403: the key's spending limit) ends the run on OpenRouter;
    quota and busy try the next model; missing skips it."""
    if is_content_filtered(status, message):
        return "filtered"
    if status == 403 and "limit" in (message or "").lower():
        return "billing"
    if status in (401, 403):
        return "auth"
    if code == "insufficient_quota" or status == 402:
        return "billing"
    if status == 429:
        return "quota"
    if status == 404 or code == "model_not_found":
        return "missing"
    if status is None or status >= 500:              # None: no answer at all (connection, timeout)
        return "busy"
    return "other"


WHY = {"filtered": "request blocked by the provider's content filter", "billing": "OpenRouter credit used up (or the key's spending limit)", "quota": "rate limit (429)", "missing": "not available (404)",
       "busy": "busy or not reachable"}


class HarnessUnavailable(RuntimeError):
    """The SDK is not installed in this environment."""


class BudgetReached(RuntimeError):
    """The task reached its spending cap (BM_LLM_MAX_USD)."""


@dataclass
class OpenRouter:
    """Which model(s) to use (OpenRouter names, e.g. qwen/qwen3-coder). base_url: an offline stand-in for OpenRouter
    (tests only; no key needed)."""
    model: str | None = None
    fallbacks: tuple = ()
    base_url: str | None = None
    api_retries: int = 2
    max_usd: float | None = None
    max_tokens: int | None = None
    groq_fallback: bool = True          # last resort when no model is left: Groq through plain_loop
    extra: dict = field(default_factory=dict)
    agent: str | None = None            # "A1".."A4": picks AGENT_MODELS[agent] when no model is named

    def models(self):
        first = (self.model or os.environ.get(f"BM_LLM_MODEL_{self.agent}" if self.agent else "")
                 or os.environ.get("BM_LLM_MODEL") or AGENT_MODELS.get(self.agent) or DEFAULT_MODEL)
        env_fb = tuple(m.strip() for m in os.environ.get("BM_LLM_FALLBACKS", "").split(",") if m.strip())
        rest = self.fallbacks or env_fb or AGENT_FALLBACKS.get(self.agent) or DEFAULT_FALLBACKS
        return [first] + [m for m in rest if m != first]

    def budget(self):
        return float(self.max_usd if self.max_usd is not None else os.environ.get("BM_LLM_MAX_USD", DEFAULT_MAX_USD))

    def output_limit(self, model=None):
        return int(self.max_tokens or os.environ.get("BM_LLM_MAX_TOKENS") or MODEL_MAX_TOKENS.get(model, DEFAULT_MAX_TOKENS))

    def describe(self):
        return {"harness": "openai-agents via OpenRouter", **({"agent": self.agent} if self.agent else {}), "models": self.models(), "max_usd_per_task": self.budget(),
                "max_output_tokens": self.output_limit(self.models()[0]), **({"base_url": self.base_url} if self.base_url else {})}


def agent_models():
    """agent -> the first model it will use when no model is named (BM_LLM_MODEL_A1.. and BM_LLM_MODEL apply)."""
    return {a: OpenRouter(agent=a).models()[0] for a in AGENT_MODELS}


def _sdk():
    try:
        import agents
        from openai import AsyncOpenAI
    except ImportError as e:
        raise HarnessUnavailable("the agent harness is not installed: uv sync --extra agents") from e
    agents.set_tracing_disabled(True)
    return agents, AsyncOpenAI


def converse(spec, system, task, schemas, call, end_check=None, *, max_model_calls=12, max_continues=2, log=None,
             on_tool=None):
    """Run one agent task. end_check(text, tools_used) -> None (accept) or a reason (send the agent back).
    Returns {text, stopped, steps, tools_used, continues, llm_error, model, tokens, cost_usd}. stopped: finished |
    step_limit_reached | budget_reached | llm_unavailable. Raises on a missing/wrong key and on programming errors."""
    sdk, AsyncOpenAI = _sdk()
    log = log or (lambda kind, **data: None)
    from x2c.agents import replay
    if not spec.base_url and not os.environ.get("OPENROUTER_API_KEY") and replay.mode() != "replay":   # replay: no key needed
        raise RuntimeError("OPENROUTER_API_KEY is not set in this terminal (see docs/guide.md#8-the-agents-with-a-real-model-paid)")
    errors, tokens = [], {"input": 0, "output": 0}
    cost = 0.0
    candidates = spec.models()
    queue = list(candidates)
    filtered_retry = set()
    hosts_left = {}               # model -> hosts still to try after unnamed refusals
    _PINNED.clear()
    while queue:
        model = queue.pop(0)
        if model in _SKIP:
            errors.append(f"{model}: {_SKIP[model]} (skipped)")
            continue
        if cost >= spec.budget():                 # G95: the cap is for the whole task, fallback models included
            log("budget_reached", detail=f"spent ${cost:.3f} of ${spec.budget():.2f} before trying {model}")
            return {"text": "", "stopped": "budget_reached", "steps": 0, "tools_used": [], "continues": 0,
                    "llm_error": None, "model": None, "tokens": tokens, "cost_usd": round(cost, 6)}
        state = {"tools_used": [], "continues": 0, "tokens": {"input": 0, "output": 0}, "cost": 0.0, "spent_before": cost}
        try:
            with _quiet_sdk(log):
                text, stopped = asyncio.run(_one_run(sdk, AsyncOpenAI, spec, model, system, task, schemas, call, end_check,
                                                     state, max_model_calls, max_continues, log, on_tool))
        except Exception as e:  # noqa: BLE001  (classified: a wrong key or a bug is raised, never hidden behind a fallback)
            status, code = getattr(e, "status_code", None), (getattr(e, "code", None) or "")
            if status is None and not _is_connection_error(e):
                raise
            why = classify(status, code, str(e))
            _add(tokens, state["tokens"])
            cost += state["cost"]
            if why in ("auth", "other"):
                raise
            details = filter_details(e) if why == "filtered" else {}
            log("model_unavailable", model=model, why=why, error=f"{type(e).__name__}: {str(e)[:300]}", **details)
            host = details.get("provider_name")
            reason = refusal_text(e, details) if why == "filtered" else ""
            errors.append(f"{model}: {WHY[why]}" + (f" ({reason})" if reason else ""))
            if host:
                _LEARNED_IGNORE.add(host)                         # this host refused: OpenRouter skips it from now on
                print(f"(host {host} refused: skipping it for the rest of this run; to always skip it, set "
                      f"BM_LLM_IGNORE_PROVIDERS={','.join(ignored_providers())})", end=" ", file=sys.stderr, flush=True)
            if why == "billing":
                print(f"({WHY[why]}: see openrouter.ai/credits and the key's limit on openrouter.ai/keys)", end=" ",
                      file=sys.stderr, flush=True)
                break                                             # every model draws on the same credit
            if why == "missing":
                _SKIP[model] = WHY[why]
            if why == "filtered" and host and model not in filtered_retry:
                filtered_retry.add(model)
                queue.insert(0, model)                            # the named host is skipped from now on
                print(f"({model}: {WHY[why]}: {reason}; retrying without host {host})", end=" ", file=sys.stderr, flush=True)
                continue
            if why == "filtered" and not host:
                # OpenRouter did not say which host refused: try the model's hosts one at a time, each on its own
                if model not in hosts_left:
                    skip = set(ignored_providers())
                    hosts_left[model] = [hh for hh in model_hosts(model, spec.base_url) if hh not in skip][:MAX_HOSTS_TRIED]
                    log("host_rotation", model=model, hosts=hosts_left[model])
                if _PINNED.get(model):
                    log("host_refused", model=model, host=_PINNED[model])
                if hosts_left[model]:
                    _PINNED[model] = hosts_left[model].pop(0)
                    queue.insert(0, model)
                    print(f"({model}: {WHY[why]}: {reason}; trying host {_PINNED[model]} on its own)", end=" ",
                          file=sys.stderr, flush=True)
                    continue
                tried = _PINNED.pop(model, None)
                if not tried and model not in filtered_retry:      # no host list: one plain retry (a new answer)
                    filtered_retry.add(model)
                    queue.insert(0, model)
                    print(f"({model}: {WHY[why]}: {reason}; no host list from OpenRouter, retrying once)", end=" ",
                          file=sys.stderr, flush=True)
                    continue
                errors[-1] += ("; every host tried refused" if tried else
                               "; OpenRouter's host list could not be read, so no other host was tried")
            rest = [m for m in queue if m not in _SKIP]
            print(f"({model}: {WHY[why]}{': ' + reason if reason else ''}{'; trying ' + rest[0] if rest else '; no model left'})",
                  end=" ", file=sys.stderr, flush=True)
            continue
        _add(tokens, state["tokens"])
        cost += state["cost"]
        if _PINNED.get(model):
            log("host_answered", model=model, host=_PINNED[model])
            print(f"(host {_PINNED[model]} answered; to use it first next time: BM_LLM_IGNORE_PROVIDERS for the others)",
                  end=" ", file=sys.stderr, flush=True)
        _PINNED.pop(model, None)
        return {"text": text, "stopped": stopped, "steps": len(state["tools_used"]), "tools_used": state["tools_used"],
                "continues": state["continues"], "llm_error": None, "model": model, "tokens": tokens,
                "cost_usd": round(cost, 6)}
    return {"text": "", "stopped": "llm_unavailable", "steps": 0, "tools_used": [], "continues": 0,
            "llm_error": "no model available: " + " | ".join(errors), "model": None, "tokens": tokens,
            "cost_usd": round(cost, 6)}


def _add(total, part):
    for k in total:
        total[k] += part[k]


def _is_connection_error(e):
    return type(e).__name__ in ("APIConnectionError", "APITimeoutError", "ModelTimeoutError")


_BARE_DEC = re.compile(r"(?<![\w'.])(-?)(\d{7,})(?![\w.])")
_VERILOG_DEC = re.compile(r"'([sS]?)[dD]_?(\d[\d_]{6,})")


def _hex_text(s):
    """Numbers of 7+ decimal digits in a text, as hex: 32'sd2147483647 -> 32'sh7FFFFFFF, -2147483648 -> -0x80000000."""
    s = _VERILOG_DEC.sub(lambda m: f"'{m[1]}h{int(m[2].replace('_', '')):X}", s)
    return _BARE_DEC.sub(lambda m: f"{m[1]}0x{int(m[2]):X}", s)


def _hex_value(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, int):
        return (f"-0x{-v:X}" if v < 0 else f"0x{v:X}") if abs(v) >= 1_000_000 else v
    if isinstance(v, str):
        return _hex_text(v)
    if isinstance(v, dict):
        return {k: _hex_value(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_hex_value(x) for x in v]
    return v


def hex_tool_arguments(arguments):
    """A tool call's JSON arguments with every 7+-digit decimal number written in hex (still valid JSON)."""
    try:
        return json.dumps(_hex_value(json.loads(arguments)))
    except (TypeError, ValueError):
        return _hex_text(arguments or "")


def scrub_history(items):
    """The conversation as it goes back to the model, with long decimal numbers in the model's own earlier tool calls
    rewritten in hex. Why: runs #36 and #37 showed OpenRouter's host blocks the NEXT request (403 "Content filter
    redaction would produce invalid tool call arguments") whenever an earlier tool call in the history holds a number
    like 2147483647 (it looks like a phone or card number); blanking it out would break that call's JSON, so the host
    refuses the whole request. Same values, so the model loses nothing; our tools already rejected such calls."""
    out = []
    for it in items:
        if isinstance(it, dict) and it.get("type") == "function_call" and isinstance(it.get("arguments"), str):
            fixed = hex_tool_arguments(it["arguments"])
            if fixed != it["arguments"]:
                it = {**it, "arguments": fixed}
        out.append(it)
    return out


def _scrub_filter(data):
    md = data.model_data
    return type(md)(input=scrub_history(list(md.input)), instructions=md.instructions)


def _clean_names(sdk, log):
    """The chat-completions model, with tool names cut at '<|': gpt-oss sometimes leaks its chat-format tag into a tool
    name ('describe_schedule<|channel|>commentary'), and the SDK then stops the whole run (benchmark run 7). The call
    itself is unchanged; each fix is logged."""
    class Clean(sdk.OpenAIChatCompletionsModel):
        async def get_response(self, *a, **kw):
            r = await super().get_response(*a, **kw)
            for it in r.output:
                name = getattr(it, "name", None)
                if getattr(it, "type", None) == "function_call" and isinstance(name, str) and "<|" in name:
                    it.name = name.split("<|", 1)[0]
                    log("tool_name_cleaned", was=name, now=it.name)
            return r
    return Clean


async def _one_run(sdk, AsyncOpenAI, spec, model, system, task, schemas, call, end_check, state, max_model_calls,
                   max_continues, log, on_tool):
    from x2c.agents import replay                          # G94: BM_LLM_REPLAY saves/replays answers; off = as before
    hc = replay.async_http_client()
    client = AsyncOpenAI(base_url=spec.base_url or OPENROUTER_URL, api_key=os.environ.get("OPENROUTER_API_KEY") or "test",
                         max_retries=spec.api_retries, **({"http_client": hc} if hc else {}))
    agent = sdk.Agent(name="x2c", instructions=system, tools=[_sdk_tool(sdk, s, call, state, log, on_tool) for s in schemas],
                      model=_clean_names(sdk, log)(model, openai_client=client),      # OpenRouter: chat completions
                      model_settings=sdk.ModelSettings(max_tokens=spec.output_limit(model), temperature=TEMPERATURE,
                                                       **({"extra_body": provider_routing(model)} if provider_routing(model) else {})),
                      **spec.extra)
    budget, calls = spec.budget(), [0]

    class Meter(sdk.RunHooks):
        """After every model call: count the tokens, estimate the cost, stop the task at the spending cap."""
        async def on_llm_end(self, context, agent_, response):
            calls[0] += 1
            usage = getattr(response, "usage", None)
            state["tokens"]["input"] += int(getattr(usage, "input_tokens", 0) or 0)
            state["tokens"]["output"] += int(getattr(usage, "output_tokens", 0) or 0)
            state["cost"] = estimate_usd(model, state["tokens"]["input"], state["tokens"]["output"])
            total = state.get("spent_before", 0.0) + state["cost"]         # G95: earlier models' cost counts too
            if total > budget:
                raise BudgetReached(f"estimated ${total:.3f} for this task > cap ${budget:.2f} (BM_LLM_MAX_USD)")

    log("start", model=model, tools=[s["name"] for s in schemas], max_usd=budget)
    try:
        return await _turns(sdk, agent, task, end_check, state, max_model_calls, max_continues, calls, Meter, log,
                            client, model)
    finally:
        await client.close()        # inside the loop: an unclosed client is closed after the loop ends, and fails noisily


async def _turns(sdk, agent, task, end_check, state, max_model_calls, max_continues, calls, Meter, log, client, model):
    await _load_prices(client, model, log)
    items = task
    while True:
        try:
            result = await sdk.Runner.run(agent, items, max_turns=max(1, max_model_calls - calls[0]), hooks=Meter(),
                                          run_config=sdk.RunConfig(call_model_input_filter=_scrub_filter))
        except sdk.MaxTurnsExceeded:
            return "", "step_limit_reached"
        except BudgetReached as e:
            log("budget_reached", detail=str(e))
            return "", "budget_reached"
        reply = str(result.final_output or "")
        reason = None
        if end_check is not None and state["continues"] < max_continues:
            reason = end_check(reply, list(state["tools_used"]))
        log("end_of_turn", continuation=state["continues"], accepted=reason is None, reason=reason)
        if not reason:
            return reply, "finished"
        if calls[0] >= max_model_calls:
            return reply, "step_limit_reached"
        state["continues"] += 1
        items = result.to_input_list() + [{"role": "user", "content": reason}]


def _sdk_tool(sdk, schema, call, state, log, on_tool):
    """One of our tools for the SDK: the JSON schema goes to the model as it is; call(name, args) runs it and checks
    the arguments exactly as for Groq and the stand-ins. Each call is recorded (the end-of-turn checks use the names)."""
    name = schema["name"]
    params = dict(schema.get("input_schema") or {})
    params.setdefault("type", "object")
    params.setdefault("properties", {})

    async def invoke(ctx, args_json):
        try:
            args = json.loads(args_json or "{}")
        except ValueError as e:
            return json.dumps({"error": f"the arguments are not valid JSON: {e}"})
        state["tools_used"].append(name)
        t0 = time.time()
        res = call(name, args if isinstance(args, dict) else {"_invalid_arguments": args})
        if on_tool:
            on_tool(len(state["tools_used"]), name, args, res)
        log("tool", tool=name, seconds=round(time.time() - t0, 2))
        return res if isinstance(res, str) else json.dumps(res, default=str)
    return sdk.FunctionTool(name=name, description=schema.get("description", name), params_json_schema=params,
                            on_invoke_tool=invoke, strict_json_schema=False)


class _quiet_sdk:
    """The SDK logs every failed request as an ERROR with a traceback. Keep those in the agent's log, not on the screen."""
    def __init__(self, log):
        self.log, self.logger, self.level = log, logging.getLogger("openai.agents"), None

    def __enter__(self):
        self.level = self.logger.level
        self.logger.setLevel(logging.CRITICAL)

    def __exit__(self, *exc):
        self.logger.setLevel(self.level)


def plain_loop(llm, task, schemas, call, *, system=None, end_check=None, max_steps=6, max_continues=2, force_final=True,
               on_tool=None, catch_llm_errors=True):
    """The small loop for objects with start / send_tool_results: the no-model stand-ins the pipeline uses, Groq, and
    test doubles. The same end-of-turn check is applied when the object can take a reply (send_text, e.g. Groq); the
    stand-ins cannot and behave exactly as before. Returns the same fields as converse."""
    from x2c.agents.llm import LLMUnavailable, is_provider_error
    used, steps, continues, step = [], 0, 0, 0
    text, stopped, llm_error = "", "finished", None
    try:
        action = llm.start(task, schemas) if system is None else llm.start(task, schemas, system_prompt=system)
        while True:
            if action.kind == "final":
                reason = None
                if end_check is not None and callable(getattr(llm, "send_text", None)) and continues < max_continues:
                    reason = end_check(action.text or "", list(used))
                if reason:
                    continues += 1
                    action = llm.send_text(reason)
                    continue
                text = action.text
                break
            step += 1
            if step > max_steps:
                stopped = "step_limit_reached"
                break
            results = []
            for name, args in action.calls:
                res = call(name, args)
                steps += 1
                used.append(name)
                if on_tool:
                    on_tool(step, name, args, res)
                results.append((name, res))
            if step == max_steps and force_final and getattr(llm, "supports_force_final", False):
                action = llm.send_tool_results(results, force_final=True)     # the last tool round: answer now
            else:
                action = llm.send_tool_results(results)
    except LLMUnavailable as e:
        if not catch_llm_errors:
            raise
        llm_error, stopped = str(e)[:400], "llm_unavailable"
    except Exception as e:  # noqa: BLE001
        if not catch_llm_errors or not is_provider_error(e):     # programming errors and auth problems must still raise
            raise
        llm_error, stopped = f"{type(e).__name__}: {str(e)[:350]}", "llm_error"
    return {"text": text, "stopped": stopped, "steps": steps, "tools_used": used, "continues": continues,
            "llm_error": llm_error, "model": getattr(llm, "model_used", None), "cost_usd": None}


def run(llm, system, task, *, tools, end_check=None, max_steps=6, max_continues=2, max_model_calls=None, log=None,
        catch_llm_errors=True):
    """One agent task, whatever the model. tools = dict(schemas, call, system (for plain_loop; None = the model's
    default), force_final, on_tool). The same tools and end-of-turn check are used on every path. With a full log
    (jsonl_logger(path, full=True)) the whole conversation is written, for a real model and a free stand-in alike: what the agent was told, every tool call with
    what the code answered, every reply the code sent back (and why), and the final answer."""
    if not getattr(log, "full", False):
        return _run(llm, system, task, tools=tools, end_check=end_check, max_steps=max_steps, max_continues=max_continues,
                    max_model_calls=max_model_calls, log=log, catch_llm_errors=catch_llm_errors)
    real = isinstance(llm, (OpenRouter, GroqLLM))
    log("asked", who="AI model" if real else f"free stand-in {type(llm).__name__} (fixed rules, no AI model)",
        instructions=system, task=task, tools=[t["name"] for t in tools["schemas"]])

    def call(name, args):
        res = tools["call"](name, args)
        log("tool_call", tool=name, args=args, code_answered=res)
        return res

    def check(text, used):
        reason = end_check(text, used)
        if reason:
            log("sent_back", reply=text, why=reason)
        return reason
    try:
        out = _run(llm, system, task, tools={**tools, "call": call}, end_check=check if end_check else None,
                   max_steps=max_steps, max_continues=max_continues, max_model_calls=max_model_calls, log=log,
                   catch_llm_errors=catch_llm_errors)
    except Exception as e:
        log("crashed", error=f"{type(e).__name__}: {str(e)[:400]}")
        raise
    log("answer", text=out["text"], stopped=out["stopped"], model=out.get("model"), cost_usd=out.get("cost_usd"),
        llm_error=out.get("llm_error"))
    return out


def _run(llm, system, task, *, tools, end_check, max_steps, max_continues, max_model_calls, log, catch_llm_errors):
    loop_args = dict(system=tools.get("system", system), end_check=end_check, max_steps=max_steps, max_continues=max_continues,
                     force_final=tools.get("force_final", True), on_tool=tools.get("on_tool"))
    if not isinstance(llm, OpenRouter):
        return plain_loop(llm, task, tools["schemas"], tools["call"], catch_llm_errors=catch_llm_errors, **loop_args)
    out = converse(llm, system, task, tools["schemas"], tools["call"], end_check,
                   max_model_calls=max_model_calls or 2 * max_steps + 4, max_continues=max_continues, log=log,
                   on_tool=tools.get("on_tool"))
    if out["stopped"] != "llm_unavailable" or not llm.groq_fallback or not os.environ.get("GROQ_API_KEY"):
        return out
    try:
        groq = GroqLLM()
    except Exception as e:  # noqa: BLE001  (groq not installed or misconfigured: report it, the agent's code still decides)
        out["llm_error"] += f" | groq fallback not available: {type(e).__name__}: {str(e)[:120]}"
        return out
    print("(trying Groq)", end=" ", file=sys.stderr, flush=True)
    (log or (lambda *a, **k: None))("groq_fallback", reason=out["llm_error"][:300])
    g = plain_loop(groq, task, tools["schemas"], tools["call"], catch_llm_errors=True, **loop_args)
    g["model"] = f"groq:{g['model']}"
    g["cost_usd"] = out["cost_usd"]
    if g["llm_error"]:
        g["llm_error"] = f"{out['llm_error']} | groq: {g['llm_error']}"
    return g


_BARE_HEX = re.compile(r'("(?:[^"\\]|\\.)*")|(-?0[xX][0-9a-fA-F_]+)')


def parse_json_object(text):
    """The first {...} object in a reply, or None. A bare hex number (0x7FFF, not valid JSON) is read as the string
    "0x7FFF", which every tool here accepts: in benchmark run 7 all three models wrote test inputs that way and their
    whole answer was thrown away."""
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    for body in (m.group(0), _BARE_HEX.sub(lambda g: g.group(1) or f'"{g.group(2)}"', m.group(0))):
        try:
            v = json.loads(body)
        except ValueError:
            continue
        return v if isinstance(v, dict) else None
    return None


def check_json_answer(text, tools_used, *, first_tool, keys, field_name, allowed):
    """A ready-made end-of-turn check for agents that must answer with ONE JSON object: the agent looked at the
    evidence first (first_tool), the reply is a JSON object with all keys, and answer[field_name] is in allowed.
    Returns the reason to send the agent back, or None."""
    if first_tool and first_tool not in tools_used:
        return f"Call {first_tool} first and base your answer on what it returns."
    parsed = parse_json_object(text)
    if parsed is None:
        return "Your final answer must be ONLY one JSON object with keys " + ", ".join(keys) + ", written as your reply text (no tool call)."
    missing = [k for k in keys if k not in parsed]
    if missing:
        return f"Your JSON answer is missing: {', '.join(missing)}. Reply again with the complete JSON object."
    if allowed is not None and parsed.get(field_name) not in allowed:
        return (f"{field_name} '{parsed.get(field_name)}' is not allowed. Choose one from the list in your instructions"
                + (", or 'unknown' if the evidence does not clearly support one." if "unknown" in allowed else "."))
    return None


def jsonl_logger(path, full=False):
    """A log(kind, **data) function that appends one JSON line per event to path. full: run() also writes the whole
    conversation (what was asked, every tool answer, the final answer), for stand-ins too; x2c flow uses it."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("", encoding="utf-8")

    def log(kind, **data):
        with p.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"t": time.strftime("%H:%M:%S"), "kind": kind, **data}, default=str) + "\n")
    log.full = full
    return log
