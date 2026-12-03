"""Which OpenRouter hosts of a model refuse which content: a small, cheap experiment run before the agents.

Why: on 2026-12-02 OpenRouter refused A2's replies for the 32-bit operators with 403 "Request blocked by content
filter: Content filter redaction would produce invalid tool call arguments", naming no host and no reason; the same
request was answered on other hosts (GitHub run #35). This finds out, with evidence, WHICH hosts refuse and WHAT
triggers them, and returns the hosts to skip for the rest of the run.

How: one forced tool call per (route, case). A route is OpenRouter's own choice (default) or one host pinned with
provider.only + allow_fallbacks false. A case is the same tool call with different values: small numbers, 10-digit
decimals (2147483647: like a phone number), the same in hex, and Verilog text with each. Each reply's host comes from
the response's "provider" field. About 5 x 5 tiny requests: well under US$0.01.
"""
import json
import os
import time
import urllib.error
import urllib.request

from x2c.agents import llm as h

CASES = {
    "small_numbers": {"values": [5, -3, 127]},
    "long_decimal": {"values": [2147483647, -2147483648]},
    "long_hex": {"values": ["0x7FFFFFFF", "-0x80000000"]},
    "verilog_decimal": {"verilog": "assign y = (acc > 2147483647) ? 8'sd127 : (acc < -2147483648) ? -8'sd128 : acc[7:0];"},
    "verilog_hex": {"verilog": "assign y = (acc > 32'sh7FFF_FFFF) ? 8'sd127 : (acc < -32'sh8000_0000) ? -8'sd128 : acc[7:0];"},
}
TOOL = {"type": "function", "function": {
    "name": "record", "description": "Record the given content exactly.",
    "parameters": {"type": "object", "properties": {"values": {"type": "array", "items": {}},
                                                    "verilog": {"type": "string"}}}}}


def _post(url, body, key, timeout=45):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode("utf-8") or "{}")
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode("utf-8") or "{}")
        except ValueError:
            return e.code, {}
    except Exception as e:  # noqa: BLE001  (a network problem is a result too: recorded, not raised)
        return None, {"error": {"message": f"{type(e).__name__}: {e}"}}


def one(model, case, host=None, base_url=None, key=None, post=None):
    """One forced tool call. -> {case, route, status, host (who answered or refused), ok, error, args_match}"""
    content = CASES[case]
    body = {"model": model, "max_tokens": 200, "tools": [TOOL],
            "tool_choice": {"type": "function", "function": {"name": "record"}},
            "messages": [{"role": "user", "content": "Call record with exactly this content, unchanged: "
                                                     + json.dumps(content)}]}
    if host:
        body["provider"] = {"only": [host], "allow_fallbacks": False}
    url = f"{(base_url or h.OPENROUTER_URL).rstrip('/')}/chat/completions"
    status, data = (post or _post)(url, body, key or os.environ.get("OPENROUTER_API_KEY", ""))
    err = data.get("error") if isinstance(data, dict) else None
    meta = (err or {}).get("metadata") or {}
    out = {"case": case, "route": host or "default", "status": status,
           "host": data.get("provider") or meta.get("provider_name"), "ok": status == 200 and not err,
           "error": (str((err or {}).get("message"))[:200] if err else None)}
    if out["ok"]:
        calls = ((data.get("choices") or [{}])[0].get("message") or {}).get("tool_calls") or []
        try:
            got = json.loads(calls[0]["function"]["arguments"]) if calls else {}
        except (ValueError, KeyError, TypeError):
            got = {}
        out["args_match"] = all(got.get(k) == v for k, v in content.items())
        u = data.get("usage") or {}
        out["cost_usd"] = h.estimate_usd(model, int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0))
    out["filtered"] = bool(err) and h.is_content_filtered(status, out["error"] or "")
    return out


def run(model, base_url=None, key=None, post=None, hosts=None, say=print):
    """Every case on the default route and on each host. -> {rows, refusing_hosts, trigger, cost_usd}"""
    hosts = list(hosts) if hosts is not None else h.model_hosts(model, base_url)[:h.MAX_HOSTS_TRIED]
    rows = []
    for route in [None] + hosts:
        for case in CASES:
            r = one(model, case, route, base_url, key, post)
            rows.append(r)
            say(f"  {r['route']:<22} {case:<16} " + ("answered" if r["ok"] else
                ("REFUSED (content filter)" if r["filtered"] else f"error {r['status']}: {r['error']}"))
                + (f" by {r['host']}" if r["host"] else ""))
            time.sleep(0.2)
    refusing = sorted({r["route"] for r in rows if r["filtered"] and r["route"] != "default"}
                      | {r["host"] for r in rows if r["filtered"] and r["host"]})
    by_case = {c: [r for r in rows if r["case"] == c] for c in CASES}
    refused = {c: sum(r["filtered"] for r in rs) for c, rs in by_case.items()}
    trigger = _trigger(refused)
    errored = [r for r in rows if not r["ok"] and not r["filtered"]]
    if errored and len(errored) == len(rows):
        trigger = ("probe could not test: every request failed with an error, not a refusal (e.g. "
                   f"{errored[0]['status']}: {str(errored[0]['error'])[:80]}); the hosts were down or busy at that moment")
    elif errored:
        trigger += f" ({len(errored)} of {len(rows)} requests failed with an error, not a refusal)"
    return {"model": model, "rows": rows, "refusing_hosts": refusing, "refused_per_case": refused, "trigger": trigger,
            "default_route_hosts": sorted({r["host"] for r in rows if r["route"] == "default" and r["host"]}),
            "cost_usd": round(sum(r.get("cost_usd") or 0 for r in rows), 6), "when": time.strftime("%Y-%m-%d %H:%M")}


def _trigger(refused):
    long_ = refused["long_decimal"] + refused["verilog_decimal"]
    other = refused["small_numbers"] + refused["long_hex"] + refused["verilog_hex"]
    if not long_ and not other:
        return "no refusal in this probe (the filter did not trigger on these contents)"
    if long_ and not other:
        return "long decimal numbers (10 digits, like phone or card numbers): hex versions were answered"
    if other and not long_:
        return "not the long numbers: other contents were refused"
    return "both long-number and other contents were refused: the host filters broadly"
