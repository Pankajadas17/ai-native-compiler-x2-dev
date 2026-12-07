"""X2 software models ("backends"): who answers "what should the X2 give for this layer?".

x2c needs that answer in two places: to check every compiled X2 layer, and to make the expected results it ships.
Today x2c answers it with its own model of the sky130 chip's X2 (chip/x2.py X2Golden + the 4-bit model). The team's
software X2 in Neuromorphic_X1 (Python CrossbarArray, still being improved) is meant to take that job later. Every
model plugs in behind ONE contract, so swapping the model never changes the compiler, the chip program or the bitstream:

    layer_sums(weights, attrs, patches) -> sums
        weights  INT8, shape (K, C/groups, R, S)            the layer's weights
        attrs    {"K", "C", "R", "S", "groups"}             the layer's shape
        patches  uint8, shape (positions, groups, R*S*C/groups)   the X2 inputs (im2col), 0..255
        sums     int64, shape (positions, K)                exact sum of patch * weight per output channel

Backends:
    reference   NumPy, exact (the definition of the answer)
    x2c         ours: packs the layer for the sky130 chip (32 x 32 blocks) and runs it on our X2 model,
                4-bit cells (hardware_config.json) and 1-bit cells (the chip)
    team        the team's software X2 (Neuromorphic_X1 CrossbarArray). Off until $BM_X1_REPO points at a checkout of
                Neuromorphic_X1 (or $BM_X1_CROSSBAR at its Crossbar_array.py). Used read-only, with every hardware
                effect off (noise, faults, ADC limits), so it must agree exactly; its own geometry (64 x 32 today) is
                read from the class, not assumed.

    x2c backend                    list the backends and check every available one (reports/x2_backends.json)
    x2c backend --backend team     check one
"""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from x2c import paths

X1_ENV_VAR = "BM_X1_REPO"                 # a checkout of BMsemi/Neuromorphic_X1 (read-only)
X1_FILE_ENV_VAR = "BM_X1_CROSSBAR"        # or the Crossbar_array.py file itself (wins)
X1_CROSSBAR_IN_REPO = "Benchmarking/PE/Crossbar_array.py"
REPORT = paths.ROOT / "reports" / "x2_backends.json"
NAMES = ("reference", "x2c", "team")


class BackendUnavailable(RuntimeError):
    pass


def _shape(attrs):
    g = attrs.get("groups", 1)
    return g, (attrs["C"] // g) * attrs["R"] * attrs["S"], attrs["K"] // g


def _inputs(weights, attrs, patches):
    g, taps, outs = _shape(attrs)
    w = np.asarray(weights, dtype=np.int64)
    if w.shape != (attrs["K"], attrs["C"] // g, attrs["R"], attrs["S"]):
        raise ValueError(f"weights shape {w.shape} != (K, C/groups, R, S)")
    if w.min() < -128 or w.max() > 127:
        raise ValueError("weights must be INT8 (-128..127)")
    x = np.asarray(patches, dtype=np.int64)
    if x.ndim != 3 or x.shape[1:] != (g, taps):
        raise ValueError(f"patches shape {x.shape} != (positions, {g}, {taps})")
    if x.size and (x.min() < 0 or x.max() > 255):
        raise ValueError("patches must be uint8 (0..255)")
    return w.reshape(attrs["K"], taps), x, g, taps, outs


# ---------------------------------------------------------------- reference
class Reference:
    name, kind = "reference", "exact NumPy"

    def layer_sums(self, weights, attrs, patches):
        w, x, g, taps, outs = _inputs(weights, attrs, patches)
        return np.concatenate([x[:, gi] @ w[gi * outs:(gi + 1) * outs].T for gi in range(g)], axis=1)

    def describe(self):
        return {"name": self.name, "kind": self.kind}


# ---------------------------------------------------------------- ours
class X2c:
    """Our model of the sky130 chip's X2: the compiler's own packing + run_layer (X2Golden for 1-bit cells)."""
    name, kind = "x2c", "x2c's model of the sky130 X2 (the chip the compiler targets)"

    def __init__(self, cell_bits=None, hw=None):
        from x2c.compiler.partition import HW_PATH
        self.hw = json.loads(json.dumps(hw)) if hw else json.loads(Path(HW_PATH).read_text(encoding="utf-8"))
        if cell_bits:
            self.hw["x2"]["cell_bits"] = int(cell_bits)

    def layer_sums(self, weights, attrs, patches):
        import x2c.compiler.x2 as xp
        _inputs(weights, attrs, patches)
        pkg = xp.pack_layer("check", attrs, np.asarray(weights, dtype=np.int64), self.hw)
        return xp.run_layer(pkg, np.asarray(patches, dtype=np.int64))[0].astype(np.int64)

    def describe(self):
        x2 = self.hw["x2"]
        return {"name": self.name, "kind": self.kind, "rows": x2["rows"], "cols": x2["cols"], "cell_bits": x2["cell_bits"]}


# ---------------------------------------------------------------- the team's software X2
def team_crossbar_file():
    """Path of the team's Crossbar_array.py from $BM_X1_CROSSBAR or $BM_X1_REPO; None if neither is set."""
    f = os.environ.get(X1_FILE_ENV_VAR)
    if f:
        p = Path(f).expanduser().resolve()
        if not p.is_file():
            raise BackendUnavailable(f"${X1_FILE_ENV_VAR}={f}: file not found")
        return p
    r = os.environ.get(X1_ENV_VAR)
    if not r:
        return None
    p = Path(r).expanduser().resolve() / X1_CROSSBAR_IN_REPO
    if not p.is_file():
        raise BackendUnavailable(f"${X1_ENV_VAR}={r}: {X1_CROSSBAR_IN_REPO} not found (or set ${X1_FILE_ENV_VAR} to the file)")
    return p


def _git_commit(folder):
    try:
        out = subprocess.run(["git", "-C", str(folder), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


class Team:
    """The team's CrossbarArray behind the contract. Only its public API is used: CrossbarArray(), .input_size,
    .output_size, .program_weights(matrix), .compute(uint8 vector (input_size,)). Two styles exist in Neuromorphic_X1:
      signed    program_weights(int (input_size, output_size // 2)); the first output_size // 2 results are signed
                (Benchmarking/PE, Yolo26_INT8_mac, Deep_gate: differential columns, 4-bit banks)
      unsigned  program_weights((input_size, output_size)) of values >= 0; results = x @ W
                (Benchmarking/Neuromorphic_complier): x2c runs the positive and negative weights as two passes
    The style is found by trying both on an empty matrix. Its prints are silenced."""
    name, kind = "team", "the team's software X2 (Neuromorphic_X1 CrossbarArray), effects off"

    def __init__(self, path=None):
        self.path = Path(path) if path else team_crossbar_file()
        if self.path is None:
            raise BackendUnavailable(f"not set: export {X1_ENV_VAR}=<Neuromorphic_X1 checkout> "
                                     f"(or {X1_FILE_ENV_VAR}=<Crossbar_array.py>)")
        spec = importlib.util.spec_from_file_location("x2c_team_crossbar", self.path)
        mod = importlib.util.module_from_spec(spec)
        sys.path.insert(0, str(self.path.parent))          # their file may import its neighbours
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                spec.loader.exec_module(mod)
        except Exception as e:                             # their code, any error: report it, never crash x2c
            raise BackendUnavailable(f"loading {self.path}: {type(e).__name__}: {e}") from e
        finally:
            sys.path.remove(str(self.path.parent))
        if not hasattr(mod, "CrossbarArray"):
            raise BackendUnavailable(f"{self.path}: no CrossbarArray class")
        self.cls = mod.CrossbarArray
        probe = self._new()
        R, O = int(probe.input_size), int(probe.output_size)
        self.style = None
        for style, shape in (("signed", (R, O // 2)), ("unsigned", (R, O))):
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    self._new().program_weights(np.zeros(shape, dtype=np.int64))
                self.style = style
                break
            except Exception:
                continue
        if self.style is None:
            raise BackendUnavailable(f"{self.path}: program_weights takes neither a ({R}, {O // 2}) signed nor a "
                                     f"({R}, {O}) unsigned matrix")
        self.rows, self.cols = R, (O // 2 if self.style == "signed" else O)

    def _new(self):
        with contextlib.redirect_stdout(io.StringIO()):
            return self.cls()

    def layer_sums(self, weights, attrs, patches):
        w, x, g, taps, outs = _inputs(weights, attrs, patches)
        R, C = self.rows, self.cols
        y = np.zeros((x.shape[0], attrs["K"]), dtype=np.int64)
        for gi in range(g):
            wg = w[gi * outs:(gi + 1) * outs].T                         # (taps, outs)
            for r0 in range(0, taps, R):
                nr = min(R, taps - r0)
                for c0 in range(0, outs, C):
                    nc = min(C, outs - c0)
                    tile = np.zeros((R, C), dtype=np.int64)
                    tile[:nr, :nc] = wg[r0:r0 + nr, c0:c0 + nc]
                    passes = [(tile, 1)] if self.style == "signed" else \
                        [(np.maximum(tile, 0), 1), (np.maximum(-tile, 0), -1)]
                    for part, sign in passes:
                        xb = self._new()
                        with contextlib.redirect_stdout(io.StringIO()):
                            xb.program_weights(part)
                            for p in range(x.shape[0]):
                                v = np.zeros(R, dtype=np.int64)
                                v[:nr] = x[p, gi, r0:r0 + nr]
                                out = np.asarray(xb.compute(v), dtype=np.float64)[:nc]
                                y[p, gi * outs + c0:gi * outs + c0 + nc] += sign * np.rint(out).astype(np.int64)
        return y

    def describe(self):
        repo = next((p for p in self.path.parents if (p / ".git").exists()), None)
        return {"name": self.name, "kind": self.kind, "file": str(self.path),
                "sha256": hashlib.sha256(self.path.read_bytes()).hexdigest(),
                "git_commit": _git_commit(repo) if repo else None, "style": self.style, "rows": self.rows, "cols": self.cols}


def get(name, **kw):
    if name == "reference":
        return Reference()
    if name == "x2c":
        return X2c(**kw)
    if name == "team":
        return Team(**kw)
    raise ValueError(f"unknown X2 backend {name!r}; one of {', '.join(NAMES)}")


# ---------------------------------------------------------------- the check every backend must pass
# shapes that exercise the tiling: more taps than rows, more outputs than columns, groups (depthwise), 1x1, FC
CHECK_LAYERS = [
    {"name": "fc 100->10", "K": 10, "C": 100, "R": 1, "S": 1, "groups": 1},
    {"name": "conv3x3 8->40", "K": 40, "C": 8, "R": 3, "S": 3, "groups": 1},
    {"name": "depthwise3x3 6", "K": 6, "C": 6, "R": 3, "S": 3, "groups": 6},
    {"name": "pointwise 70->33", "K": 33, "C": 70, "R": 1, "S": 1, "groups": 1},
]


def check(backend, seed=2026, positions=3, layers=None):
    """Every check layer with random INT8 weights (incl. -128/127) and uint8 inputs (incl. 0/255) vs the reference."""
    rng, ref, rows = np.random.default_rng(seed), Reference(), []
    for L in layers or CHECK_LAYERS:
        g, taps, _ = _shape(L)
        w = rng.integers(-128, 128, size=(L["K"], L["C"] // g, L["R"], L["S"]))
        w.flat[0], w.flat[-1] = -128, 127
        x = rng.integers(0, 256, size=(positions, g, taps))
        x.flat[0], x.flat[-1] = 0, 255
        t0 = time.time()
        try:
            got = backend.layer_sums(w, L, x)
            want = ref.layer_sums(w, L, x)
            diff = int(np.abs(got - want).max())
            rows.append({"layer": L["name"], "exact": diff == 0, "max_abs_diff": diff, "seconds": round(time.time() - t0, 2)})
        except Exception as e:                              # a failing backend is a result, not a crash
            rows.append({"layer": L["name"], "exact": False, "error": f"{type(e).__name__}: {e}"[:300]})
    return rows


def main_backend(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="x2c backend", description="X2 software models behind one contract: list them and "
                                 "check each against exact NumPy (reports/x2_backends.json). The team's model is used "
                                 f"only when ${X1_ENV_VAR} (or ${X1_FILE_ENV_VAR}) is set.")
    ap.add_argument("--backend", choices=("all",) + NAMES, default="all")
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args(argv)
    todo = [("x2c 4-bit", lambda: X2c()), ("x2c 1-bit", lambda: X2c(cell_bits=1)), ("team", lambda: Team())]
    if a.backend == "reference":
        todo = [("reference", Reference)]
    elif a.backend != "all":
        todo = [t for t in todo if t[0].split()[0] == a.backend]
    report, ok = {"date": time.strftime("%Y-%m-%d %H:%M"), "seed": a.seed, "backends": []}, True
    for label, make in todo:
        try:
            b = make()
        except BackendUnavailable as e:
            report["backends"].append({"backend": label, "status": "not available", "why": str(e)})
            print(f"{label:10s} not available: {e}")
            if a.backend == "team":
                ok = False                                  # asked for it by name: missing is a failure
            continue
        rows = check(b, seed=a.seed)
        good = all(r["exact"] for r in rows)
        ok &= good
        report["backends"].append({"backend": label, "status": "exact" if good else "MISMATCH", **b.describe(), "layers": rows})
        print(f"{label:10s} {'exact' if good else 'MISMATCH'}: " + ", ".join(
            f"{r['layer']} {'ok' if r['exact'] else r.get('error') or 'diff ' + str(r['max_abs_diff'])}" for r in rows))
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(f"written: {os.path.relpath(REPORT, paths.ROOT)}")
    return 0 if ok else 1
