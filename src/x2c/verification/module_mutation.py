"""
Mutation testing of the project's OWN modules: do the tests catch bugs nobody chose?   x2c eval code-mutants

For a module, every single-change mutant the rules make (verification/pymutation.mutants: + -> -, < -> <=, a constant
+-1, a condition negated, ...) is written into a throwaway COPY of the project (the real files are never touched) and
that module's own test files run against it:
  caught     a test fails (or the run hangs and is stopped)        the tests see this bug
  survived   every test passes                                      a test gap, OR an equivalent mutant (no behaviour
                                                                    change); each survivor must be explained
Explained survivors are listed in tests/mutation_equivalent.json with the reason (e.g. "the bound is never reached"):
they are reported apart and never counted as caught.
ML analogy: the mutants are adversarial perturbations of the code; the test suite is the detector being scored.
Evidence: the project's pytest suites on mutated copies; NOT a proof (a survivor may still be equivalent).
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from x2c import paths
from x2c.verification.pymutation import mutants

ROOT = paths.ROOT
# module key -> (source file, its test files, a pytest -k filter or None)
MODULES = {
    "x2_fast": ("src/x2c/compiler/x2_fast.py", ["tests/test_x2_fast.py"], None),
    "chip_program": ("src/x2c/compiler/chip_program.py", ["tests/test_chip_program.py"], "not rtl"),
    "tflite_exec": ("src/x2c/verification/tflite_exec.py", ["tests/test_tflite_exec.py", "tests/test_tflite_exec_ops.py"], None),
    "tflite_int8": ("src/x2c/verification/tflite_int8.py", ["tests/test_tflite_int8.py"], None),
    "bundle_repair": ("src/x2c/agents/bundle_repair.py", ["tests/test_bundle_repair.py"], None),
    "media": ("src/x2c/media.py", ["tests/test_media.py"], None),
    "epilogue": ("src/x2c/compiler/epilogue.py", ["tests/test_epilogue.py"], None),
}
EQUIVALENT = ROOT / "tests" / "mutation_equivalent.json"
COPY_DIRS = ("src", "tests", "hardware", "specifications")
COPY_FILES = ("pyproject.toml",)


def _copy_project(dst):
    for d in COPY_DIRS:
        if (ROOT / d).is_dir():
            shutil.copytree(ROOT / d, dst / d, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for f in COPY_FILES:
        shutil.copy(ROOT / f, dst / f)
    for link in ("BMsemi_Model", "sky130-reram-fpga"):              # read-only clones: linked, never copied
        if (ROOT / link).exists():
            (dst / link).symlink_to(ROOT / link)


def _pytest(copy, tests, k, timeout):
    # no .pyc files: a mutant the same size as the original, written in the same second, would otherwise run the
    # previous version's cached bytecode (Python checks only size + mtime in seconds) and look like a survivor
    env = dict(os.environ, PYTHONPATH=f"{copy / 'src'}{os.pathsep}{copy}", X2C_ROOT=str(copy), PYTHONDONTWRITEBYTECODE="1")
    cmd = [sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", *tests] + (["-k", k] if k else [])
    t0 = time.time()
    try:
        r = subprocess.run(cmd, cwd=copy, env=env, capture_output=True, text=True, timeout=timeout)
        return r.returncode, time.time() - t0, (r.stdout + r.stderr)[-400:]
    except subprocess.TimeoutExpired:
        return "timeout", time.time() - t0, ""


def key(m):
    """A mutant's name that survives edits elsewhere in the file: rule@column | the line's code (no line number)."""
    rule, at = m["id"].split("@", 1)
    return f"{rule}@{at.split(':', 1)[1]} | {m['code']}"


def equivalent(module):
    """tests/mutation_equivalent.json -> {module: {"lines": {code: why}, "mutants": {key: why}}}.
    "lines": every mutant on a line with exactly this code is explained (progress text, drawing offsets);
    "mutants": one mutant, by key()."""
    try:
        e = json.loads(EQUIVALENT.read_text(encoding="utf-8")).get(module, {})
    except (OSError, ValueError):
        return {"lines": {}, "mutants": {}}
    return {"lines": e.get("lines", {}), "mutants": e.get("mutants", {})}


def why(m, known):
    return known["mutants"].get(key(m)) or known["lines"].get(m["code"])


def run(module, jobs=None, max_mutants=None, say=print):
    src_rel, tests, k = MODULES[module]
    source = (ROOT / src_rel).read_text(encoding="utf-8")
    ms = mutants(source)[:max_mutants] if max_mutants else mutants(source)
    jobs = max(1, jobs or min(8, os.cpu_count() or 1))
    known = equivalent(module)
    with tempfile.TemporaryDirectory(prefix="x2c_mut_") as tmp:
        copies = [Path(tmp) / f"w{i}" for i in range(jobs)]
        for c in copies:
            _copy_project(c)
        rc, base_s, tail = _pytest(copies[0], tests, k, timeout=900)
        if rc != 0:
            raise RuntimeError(f"{module}: the tests do not pass on the UNCHANGED code (rc {rc}):\n{tail}")
        timeout = max(30, 4 * base_s)
        say(f"  {module}: {len(ms)} mutants, tests take {base_s:.1f} s healthy, {jobs} in parallel, stop after {timeout:.0f} s")
        free = list(copies)
        results = []

        def one(m):
            c = free.pop()
            try:
                (c / src_rel).write_text(m["source"], encoding="utf-8")
                r, s, out = _pytest(c, tests, k, timeout)
            finally:
                (c / src_rel).write_text(source, encoding="utf-8")
                free.append(c)
            w = why(m, known)
            status = "caught" if r != 0 else ("explained" if w else "survived")
            return {"id": m["id"], "key": key(m), "rule": m["rule"], "line": m["line"], "code": m["code"],
                    "status": status, "stopped": r == "timeout", **({"why": w} if status == "explained" else {})}
        done = 0
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            for row in pool.map(one, ms):
                results.append(row)
                done += 1
                if done % 25 == 0 or done == len(ms):
                    say(f"    {done}/{len(ms)} ({sum(r['status'] == 'caught' for r in results)} caught)")
    s = summarize(results)
    return {"module": module, "source": src_rel, "tests": tests, **s, "rows": results}


def summarize(rows):
    n = len(rows)
    caught = sum(r["status"] == "caught" for r in rows)
    explained = [r for r in rows if r["status"] == "explained"]
    survived = [r for r in rows if r["status"] == "survived"]
    return {"mutants": n, "caught": caught, "explained": len(explained), "survived": len(survived),
            "score_percent": round(100 * caught / max(1, n - len(explained)), 1),
            "survivors": [{k: r[k] for k in ("id", "key", "line", "code")} for r in survived]}
