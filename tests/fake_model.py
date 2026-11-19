"""An offline stand-in for the OpenAI API for the agent harness tests: a tiny Responses API (/v1/responses) server in a
thread. OpenAI's Agents SDK talks to it exactly as it talks to OpenAI (same loop, tools and end-of-turn check), so the
tests check the real wiring without a key, a network or any cost. A script decides each reply from the conversation:

    def script(messages, request):            # -> ("tool", name, args) | ("text", content) | ("http", status, body)
        ...
    with FakeModel(script) as fm:
        run = harness.converse(harness.GPT(model="m", base_url=fm.url), ...)
        fm.requests      # what the harness sent (Responses API format)

The script sees the conversation in a simple chat form (role user / assistant with tool_calls / tool).
Every reply reports 100 input and 20 output tokens.
"""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def chat_messages(request):
    """The request's input items as a simple chat list (assistant tool_calls, tool results, user / assistant text)."""
    items = request.get("input")
    items = [{"role": "user", "content": items}] if isinstance(items, str) else (items or [])
    out, open_calls = [], False
    for it in items:
        if it.get("type") == "function_call":
            call = {"id": it.get("call_id"), "type": "function",
                    "function": {"name": it.get("name"), "arguments": it.get("arguments") or "{}"}}
            if open_calls:
                out[-1]["tool_calls"].append(call)
            else:
                out.append({"role": "assistant", "content": None, "tool_calls": [call]})
            open_calls = True
            continue
        open_calls = False
        if it.get("type") == "function_call_output":
            output = it.get("output")
            out.append({"role": "tool", "tool_call_id": it.get("call_id"),
                        "content": output if isinstance(output, str) else json.dumps(output)})
        elif it.get("role") in ("user", "assistant"):
            c = it.get("content")
            text = c if isinstance(c, str) else "".join(b.get("text", "") for b in (c or []) if isinstance(b, dict))
            out.append({"role": it["role"], "content": text})
    return out


def calls_so_far(messages):
    """Names of the tool calls the model has made so far."""
    return [tc["function"]["name"] for m in messages if m.get("role") == "assistant" for tc in (m.get("tool_calls") or [])]


def texts_so_far(messages):
    """The model's plain-text replies so far."""
    return [m.get("content") for m in messages if m.get("role") == "assistant" and not m.get("tool_calls") and m.get("content")]


class FakeModel:
    def __init__(self, script):
        self.script, self.requests = script, []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0) or 0)
                req = json.loads(self.rfile.read(n) or b"{}") if n else {}
                outer.requests.append(req)
                reply = outer.script(chat_messages(req), req)
                if reply[0] == "http":
                    self._send(reply[1], reply[2])
                    return
                k = len(outer.requests)
                if reply[0] == "tool":
                    item = {"type": "function_call", "id": f"fc_{k}", "call_id": f"call_{k}", "name": reply[1],
                            "arguments": json.dumps(reply[2]), "status": "completed"}
                else:
                    item = {"type": "message", "id": f"msg_{k}", "role": "assistant", "status": "completed",
                            "content": [{"type": "output_text", "text": reply[1], "annotations": []}]}
                self._send(200, {"id": f"resp_{k}", "object": "response", "created_at": int(time.time()),
                                 "model": req.get("model"), "output": [item], "parallel_tool_calls": False,
                                 "tool_choice": "auto", "tools": [], "status": "completed",
                                 "usage": {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120,
                                           "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                                           "output_tokens_details": {"reasoning_tokens": 0}}})

            def _send(self, status, body):
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def __enter__(self):
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()

    def tools_offered(self):
        """Tool names the harness showed the model (union over all requests)."""
        return sorted({t.get("name", "") for r in self.requests for t in r.get("tools", [])})

    def all_chat(self):
        """Every request's messages in the simple chat form the scripts see, one flat list."""
        return [m for r in self.requests for m in chat_messages(r)]
