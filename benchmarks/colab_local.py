"""Run ONE local model in Google Colab (T4) on the same A1-A4 tasks. llama.cpp serves it on 127.0.0.1 only.

    python benchmarks/colab_local.py --model codev-r1-7b --drive /content/drive/MyDrive/x2c_bench
Run the same command again to resume. If the model cannot run, <drive>/<model>/blocked.json says why.
"""
import argparse, json, os, subprocess, sys, threading, time, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WORK = Path("/content/bench_models")
LLAMA = Path("/content/llama.cpp")


def sh(*cmd, **kw):
    print("$", " ".join(map(str, cmd)), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def gpu():
    """(name, total GB, free GB, used GB) from nvidia-smi."""
    q = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free,memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, check=True).stdout.splitlines()[0].split(",")
    return q[0].strip(), *(int(x) / 1024 for x in q[1:])


def build_llama(ref):
    if not (LLAMA / "build/bin/llama-server").exists():
        if not LLAMA.exists():
            sh("git", "clone", "https://github.com/ggml-org/llama.cpp", LLAMA)
        if ref:
            sh("git", "-C", LLAMA, "checkout", ref)
        sh("cmake", "-S", LLAMA, "-B", LLAMA / "build", "-DGGML_CUDA=ON", "-DCMAKE_BUILD_TYPE=Release")
        sh("cmake", "--build", LLAMA / "build", "-j", "--target", "llama-server", "llama-quantize")
    return subprocess.run(["git", "-C", str(LLAMA), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def prepare(key, repo, g):
    """Return (GGUF path, Hugging Face revision). 7-8B models are converted from the official weights."""
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    token = os.environ.get("HF_TOKEN")
    WORK.mkdir(parents=True, exist_ok=True)
    source = repo if g["convert"] else g["repo"]
    revision = HfApi(token=token).model_info(source).sha
    if not g["convert"]:
        files = [f for f in HfApi(token=token).list_repo_files(source, revision=revision)
                 if f.endswith(".gguf") and g["quant"] in f]
        if len(files) != 1:
            raise RuntimeError(f"expected one {g['quant']} file in {source}, found {files}")
        return Path(hf_hub_download(source, files[0], revision=revision, token=token)), revision
    final = WORK / f"{key}-{g['quant']}.gguf"
    if not final.exists():
        weights = snapshot_download(source, revision=revision, token=token, local_dir=WORK / key,
                                    allow_patterns=["*.safetensors", "*.json", "*.txt", "*.model", "*.jinja"])
        venv = Path("/content/convert_env")
        if not venv.exists():
            sh(sys.executable, "-m", "pip", "install", "-q", "uv")
            sh("uv", "venv", venv)
            sh("uv", "pip", "install", "--python", venv / "bin/python", "-r",
               LLAMA / "requirements/requirements-convert_hf_to_gguf.txt", "--index-strategy", "unsafe-best-match")
        full = WORK / f"{key}-f16.gguf"
        sh(venv / "bin/python", LLAMA / "convert_hf_to_gguf.py", weights, "--outtype", "f16", "--outfile", full)
        sh(LLAMA / "build/bin/llama-quantize", full, final, g["quant"])
        full.unlink()
    return final, revision


def serve(path, ctx, log):
    p = subprocess.Popen([str(LLAMA / "build/bin/llama-server"), "-m", str(path), "-c", str(ctx), "-ngl", "99", "--jinja",
                          "--seed", "42", "--parallel", "1", "--host", "127.0.0.1", "--port", "8080"],
                         stdout=log, stderr=subprocess.STDOUT)
    for _ in range(600):
        if p.poll() is not None:
            raise RuntimeError("llama-server stopped while loading (see server.log)")
        try:
            urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=2)
            return p
        except OSError:
            time.sleep(2)
    p.kill()
    raise RuntimeError("llama-server did not become ready in 20 minutes")


def smoke():
    """One real generation: a model is not called operational before this works."""
    body = json.dumps({"model": "x", "temperature": 0, "max_tokens": 64,
                       "messages": [{"role": "user", "content": "Write the Verilog keyword that starts a module."}]}).encode()
    req = urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as f:
        r = json.load(f)
    if not r.get("usage", {}).get("completion_tokens"):
        raise RuntimeError("the server answered without generating tokens")


def main():
    cfg = {k: v for k, v in json.loads((HERE / "models.json").read_text()).items()
           if not k.startswith("_") and v["group"] == "local"}
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(cfg))
    ap.add_argument("--drive", required=True, help="folder for results (on Google Drive, so a run can resume)")
    ap.add_argument("--ctx", type=int, default=0, help="context length; default from models.json")
    ap.add_argument("--agents", default="A1,A2,A3,A4")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--llama-ref", default="", help="llama.cpp commit: use the same one for all three models")
    a = ap.parse_args()
    m, g = cfg[a.model], cfg[a.model]["gguf"]
    out = Path(a.drive).resolve() / a.model
    out.mkdir(parents=True, exist_ok=True)
    (out / "blocked.json").unlink(missing_ok=True)
    info, server = {"model": a.model, "ctx": a.ctx or g["ctx"], "quantization": g["quant"], "backend": "llama.cpp"}, None
    try:
        name, total, free, used = gpu()
        info.update(gpu=name, vram_total_gb=round(total, 1), vram_free_before_gb=round(free, 1))
        if free < g["need_vram_gb"]:
            raise RuntimeError(f"needs about {g['need_vram_gb']} GB free GPU memory, only {free:.1f} GB is free")
        info["llama_commit"] = build_llama(a.llama_ref)
        path, info["hf_revision"] = prepare(a.model, m["providers"]["local"]["id"], g)
        t0 = time.time()
        with open(out / "server.log", "a") as log:
            server = serve(path, info["ctx"], log)
        smoke()
        info.update(load_seconds=round(time.time() - t0), vram_loaded_gb=round(gpu()[3], 1))
    except Exception as e:  # noqa: BLE001  (recorded: an unsupported model is a result, never silently replaced)
        why = f"{type(e).__name__}: {str(e)[:300]}"
        (out / "blocked.json").write_text(json.dumps({a.model: why}))
        (out / "local_run.json").write_text(json.dumps({**info, "status": "BLOCKED", "why": why}, indent=1))
        if server:
            server.kill()
        sys.exit(f"BLOCKED: {a.model}: {why}")
    peak, done = [info["vram_loaded_gb"]], threading.Event()

    def watch():
        while not done.wait(5):
            peak[0] = max(peak[0], round(gpu()[3], 1))
    threading.Thread(target=watch, daemon=True).start()
    try:
        env = {**os.environ, "BENCH_ENV": "colab"}
        rc = subprocess.run([sys.executable, str(HERE / "agent_benchmark.py"), "--models", a.model, "--agents", a.agents,
                             "--repeat", str(a.repeat), "--jobs", "1", "--timeout", "900", "--resume", "--out", str(out)],
                            cwd=ROOT, env=env).returncode
    finally:
        done.set()
        server.kill()
        (out / "local_run.json").write_text(json.dumps({**info, "vram_peak_gb": peak[0], "status": "RAN"}, indent=1))
    sys.exit(rc)


if __name__ == "__main__":
    main()
