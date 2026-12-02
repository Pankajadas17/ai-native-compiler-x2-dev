"""Test helpers: the recorded fixtures (tests/fixtures.zip, unpacked once), a stand-in for OpenRouter (FakeModel),
small IR graphs for the X2 schedule tests, and where BMsemi's YOLO26n file is."""
import os
import hashlib
import json
import shutil
import tempfile
import threading
import time
import zipfile
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from x2c.compiler.ir import IRGraph, IRNode, TensorType as T


def _unpack_fixtures():
    """The recorded sample files (IR, logs, bitstreams, reports) live in tests/fixtures.zip. They are unpacked once per
    archive version into the system temp folder, so the repository folder holds only the zip."""
    here = Path(__file__).resolve().parent
    archive = here / "fixtures.zip"
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()[:12]
    out = Path(tempfile.gettempdir()) / "x2c_fixtures" / digest
    if not (out / ".unpacked").is_file():
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix=f"{digest}.", dir=out.parent))
        with zipfile.ZipFile(archive) as z:
            z.extractall(tmp)
        (tmp / ".unpacked").write_text(digest)
        try:
            tmp.rename(out)
        except OSError:                      # another process got there first
            shutil.rmtree(tmp, ignore_errors=True)
    old = here / "fixtures"                  # earlier versions unpacked into tests/fixtures/: clear that copy once
    if old.is_dir() and ((old / ".unpacked").is_file() or (old / "x2_pack").is_dir()):
        shutil.rmtree(old, ignore_errors=True)
    return out


FIXTURES = _unpack_fixtures()


def yolo_full_int8_file():
    """BMsemi's yolo26n_full_integer_quant.tflite (in the BMsemi_Model clone, or X2C_TFLITE_FULL), or None."""
    for p in (os.environ.get("X2C_TFLITE_FULL"),
              Path(__file__).resolve().parents[1] / "BMsemi_Model/projects/3_example_models/Yolo26_INT8_mac/yolo26n_full_integer_quant.tflite"):
        if p and Path(p).is_file():
            return Path(p)
    return None


# ====================================================================================================
# FakeModel: An offline stand-in for OpenRouter for the agent harness tests: a tiny OpenAI-compatible /chat/completions server in
# ====================================================================================================
def calls_so_far(messages):
    """Names of the tool calls the model has made so far."""
    return [tc["function"]["name"] for m in messages if m.get("role") == "assistant" for tc in (m.get("tool_calls") or [])]


def texts_so_far(messages):
    """The model's plain-text replies so far."""
    return [m.get("content") for m in messages if m.get("role") == "assistant" and not m.get("tool_calls") and m.get("content")]


class FakeModel:
    def __init__(self, script, prices=None, hosts=None):
        """prices: {model: (in, out) US$ per 1M tokens} served on /models like OpenRouter's price list.
        hosts: {model: [host, ...]} served on /models/{model}/endpoints like OpenRouter's host list."""
        self.script, self.requests, self.prices, self.hosts = script, [], prices or {}, hosts or {}
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path.endswith("/endpoints"):
                    model = self.path.split("/models/", 1)[1].rsplit("/endpoints", 1)[0]
                    self._send(200, {"data": {"id": model, "endpoints": [{"provider_name": h.split("/")[0].title(), "tag": h}
                                                                         for h in outer.hosts.get(model, [])]}})
                    return
                self._send(200, {"object": "list", "data": [{"id": "fake", "object": "model"}] + [
                    {"id": m, "object": "model", "pricing": {"prompt": str(p[0] / 1e6), "completion": str(p[1] / 1e6)}}
                    for m, p in outer.prices.items()]})

            def do_POST(self):
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                outer.requests.append(req)
                reply = outer.script(req.get("messages", []), req)
                if reply[0] == "http":
                    self._send(reply[1], reply[2])
                    return
                if reply[0] == "tool":
                    msg = {"role": "assistant", "content": None, "tool_calls": [
                        {"id": f"call_{len(outer.requests)}", "type": "function",
                         "function": {"name": reply[1], "arguments": json.dumps(reply[2])}}]}
                    finish = "tool_calls"
                else:
                    msg, finish = {"role": "assistant", "content": reply[1]}, "stop"
                usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
                if req.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    delta = dict(msg)
                    if "tool_calls" in delta:
                        delta["tool_calls"] = [dict(delta["tool_calls"][0], index=0)]
                    for c in ({"choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
                              {"choices": [{"index": 0, "delta": {}, "finish_reason": finish}], "usage": usage}):
                        c.update({"id": "x", "object": "chat.completion.chunk", "created": int(time.time()), "model": req.get("model")})
                        self.wfile.write(f"data: {json.dumps(c)}\n\n".encode())
                    self.wfile.write(b"data: [DONE]\n\n")
                else:
                    self._send(200, {"id": "x", "object": "chat.completion", "created": int(time.time()), "model": req.get("model"),
                                     "choices": [{"index": 0, "message": msg, "finish_reason": finish}], "usage": usage})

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
        return sorted({t.get("function", {}).get("name") for r in self.requests for t in r.get("tools", [])})

    def all_chat(self):
        """Every request's messages, one flat list."""
        return [m for r in self.requests for m in r.get("messages", [])]


# ====================================================================================================
# graphs: Small IR graphs for the X2 schedule tests in tests/test_x2.py (shapes like tiny MobileNetV2 blocks; built with compiler.ir).
# ====================================================================================================
def conv(name, inp, op, K, C, R, Y, groups=1):
    return IRNode(name, op, [inp], T((1, K, Y, Y)), {"K": K, "C": C, "R": R, "S": R, "Y": Y, "X": Y, "groups": groups,
                                                      "stride": 1, "padding": R // 2})

def mini():
    n = [IRNode("x", "input", [], T((1, 3, 16, 16))),
         conv("c0", "x", "conv2d", 16, 3, 3, 16), IRNode("a0", "shape_preserving", ["c0"], T((1, 16, 16, 16))),
         conv("dw1", "a0", "depthwise_conv2d", 16, 16, 3, 16, groups=16), IRNode("a1", "shape_preserving", ["dw1"], T((1, 16, 16, 16))),
         conv("pw1", "a1", "pointwise_conv2d", 16, 16, 1, 16), IRNode("add1", "add", ["pw1", "a0"], T((1, 16, 16, 16))),
         conv("pw2", "add1", "pointwise_conv2d", 32, 16, 1, 16), IRNode("pool", "pool", ["pw2"], T((1, 32, 1, 1))),
         IRNode("flat", "flatten", ["pool"], T((1, 32))),
         IRNode("fc", "linear", ["flat"], T((1, 10)), {"K": 10, "C": 32, "R": 1, "S": 1, "Y": 1, "X": 1, "groups": 1}),
         IRNode("y", "output", ["fc"], T((1, 10)))]
    return IRGraph("mini", n)


def with_small_layer():
    """mini() plus a 1-tile first conv (K=4, 3x3 on 3 channels: 27 rows x 16 cells), like the real features_0_0."""
    g = mini()
    n = g.nodes
    n[1] = conv("c0", "x", "conv2d", 4, 3, 3, 16)
    n[2] = IRNode("a0", "shape_preserving", ["c0"], T((1, 4, 16, 16)))
    n[3] = conv("dw1", "a0", "depthwise_conv2d", 4, 4, 3, 16, groups=4)
    n[4] = IRNode("a1", "shape_preserving", ["dw1"], T((1, 4, 16, 16)))
    n[5] = conv("pw1", "a1", "pointwise_conv2d", 4, 4, 1, 16)
    n[6] = IRNode("add1", "add", ["pw1", "a0"], T((1, 4, 16, 16)))
    n[7] = conv("pw2", "add1", "pointwise_conv2d", 32, 4, 1, 16)
    return g
