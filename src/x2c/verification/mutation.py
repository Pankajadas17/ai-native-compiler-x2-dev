"""Merged modules: mutation, pymutation, module_mutation."""
import ast
import contextlib
import copy
import importlib
import json
import multiprocessing as mp
import numpy as np
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from x2c import paths
from x2c.verification.rtl import BENCH_OPS
from x2c.verification.rtl import check_bench
from x2c.verification.rtl import REFERENCE_BENCH
from x2c.verification.rtl import _yosys
from x2c.verification.rtl import check_rtl
from x2c.verification.rtl import OPS


# ====================================================================================================
# mutation: Mutation testing of the RTL checker (review: "we wrote the bugs"). Nobody picks these bugs: every small change a rule
# ====================================================================================================

EVIDENCE_LEVEL = ("yosys_rtl_evaluation / yosys gate netlist simulation + yosys_sat_equivalence (bounded for clocked "
                  "designs) on the A2 designs (NOT nextpnr, NOT silicon)")
SAT_TIMEOUT_S = 300
SEQ_DEPTH = 10            # clocked designs: the proof covers this many cycles from the reset state (bounded)
_SEQ_ROW = re.compile(r"^\s+(\d+)\s+\\(?:in_)?(\w+)\s+(-?\d+)\s+\S+\s+([01xz]+)\s*$", re.M)
_LIT = re.compile(r"(\d+)'(s?)d(\d+)")


def _plus_minus_one(m):
    width, signed, value = int(m.group(1)), m.group(2), int(m.group(3))
    out = []
    for v in (value - 1, value + 1):
        if 0 <= v < (1 << width):
            out.append((f"{value}->{v}", f"{width}'{signed}d{v}"))
    return out


def _part_select(m):
    hi, lo = int(m.group(1)), int(m.group(2))
    return [(f"[{hi}:{lo}]->[{hi - 1}:{lo}]", f"[{hi - 1}:{lo}]")] if hi - 1 > lo else []


def _bit_select(m):
    n = int(m.group(1))
    return [(f"[{n}]->[{n - 1}]", f"[{n - 1}]")] if n > 0 else []


# (rule name, pattern, replacement: a string, or a function match -> [(detail, replacement)])
RULES = [
    ("add_to_sub", re.compile(r"(?<=\s)\+(?=\s)"), "-"),
    ("sub_to_add", re.compile(r"(?<=\s)-(?=\s)"), "+"),
    ("mul_to_add", re.compile(r"(?<=\s)\*(?=\s)"), "+"),
    ("drop_unary_minus", re.compile(r"(?<=[\s(:?])-(?=\d)"), ""),
    ("gt_to_ge", re.compile(r"(?<![<>=!])>(?![>=])"), ">="),
    ("gt_to_lt", re.compile(r"(?<![<>=!])>(?![>=])"), "<"),
    ("lt_to_le", re.compile(r"(?<![<>=!])<(?![<=])"), "<="),
    ("lt_to_gt", re.compile(r"(?<![<>=!])<(?![<=])"), ">"),
    ("arith_to_logic_shift", re.compile(r">>>"), ">>"),
    ("left_to_right_shift", re.compile(r"<<"), ">>"),
    ("constant_off_by_one", _LIT, _plus_minus_one),
    ("bit_index_minus_one", re.compile(r"\[(\d+)\]"), _bit_select),
    ("part_select_narrower", re.compile(r"\[(\d+):(\d+)\]"), _part_select),
    ("invert_condition", re.compile(r"(?<![\w\]])([A-Za-z_]\w*(?:\[\d+\])?)(?=\s*\?)"), lambda m: [("negated", f"!{m.group(1)}")]),
    ("signed_to_unsigned_cast", re.compile(r"\$signed\("), "$unsigned("),
    ("drop_signed_wire", re.compile(r"(?<=wire )signed "), ""),
    ("or_to_and", re.compile(r"\|\|"), "&&"),
    ("and_to_or", re.compile(r"&&"), "||"),
    ("ne_to_eq", re.compile(r"!="), "=="),
    ("eq_to_ne", re.compile(r"(?<![=!<>])==(?!=)"), "!="),
    ("if_never_taken", re.compile(r"(?<=\bif \()([^()]*(?:\([^()]*\))?[^()]*)(?=\))"), "1'b0"),
]


def split_header(verilog):
    """(module header up to and including the first ');', body). Only the body is mutated: a changed port list is
    an interface change the structure stage rejects anyway, not a behaviour bug."""
    i = verilog.index(");") + 2
    return verilog[:i], verilog[i:]


def mutants(verilog):
    """Every single-change mutant of a design: [{id, rule, detail, line, verilog}], in a fixed order (deterministic)."""
    head, body = split_header(verilog)
    out, seen = [], {verilog}
    for rule, pat, repl in RULES:
        for m in pat.finditer(body):
            options = repl(m) if callable(repl) else [(f"{m.group(0)}->{repl}", repl)]
            for detail, new in options:
                text = head + body[:m.start()] + new + body[m.end():]
                if text in seen:
                    continue
                seen.add(text)
                line_no = verilog[:len(head) + m.start()].count("\n") + 1
                out.append({"id": f"{rule}@{line_no}:{m.start()}" + (f"/{detail}" if callable(repl) else ""),
                            "rule": rule, "detail": detail, "line": text.splitlines()[line_no - 1].strip(),
                            "verilog": text})
    return out


def _clocked(op):
    return op in BENCH_OPS and BENCH_OPS[op]["clocked"]


def _top(op):
    return (BENCH_OPS[op] if op in BENCH_OPS else OPS[op])["top"]


def _inputs(op):
    return (BENCH_OPS[op] if op in BENCH_OPS else OPS[op])["inputs"]


def _sat_equal(op, reference, mutant):
    """Yosys SAT miter: reference == mutant for EVERY input? -> proved | counterexample (input values) | error.
    Clocked designs: both start from all-zero registers and the proof covers SEQ_DEPTH cycles (a bounded proof)."""
    from x2c.verification.rtl import _miter, parse_sat
    top = _top(op)
    prep = ["proc", "flatten", "memory", "opt -fast", "async2sync"] if op in BENCH_OPS else ["proc"]
    with tempfile.TemporaryDirectory() as d:
        Path(d, "gold.v").write_text(reference, encoding="utf-8")
        Path(d, "gate.v").write_text(mutant, encoding="utf-8")
        script = _miter(["read_verilog -sv gold.v", *prep], ["read_verilog -sv gate.v", *prep], (top, "gold"), (top, "gate"))
        if _clocked(op):
            script = script.replace("sat -verify -prove trigger 0", f"sat -verify -seq {SEQ_DEPTH} -prove trigger 0")
        try:
            r = subprocess.run([_yosys(), "-p", script], cwd=d, capture_output=True, text=True, timeout=SAT_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            return {"result": "error", "error": f"SAT timed out after {SAT_TIMEOUT_S}s"}
        text = r.stdout + r.stderr
        res = parse_sat(text)
        if _clocked(op) and res["result"] == "counterexample":
            steps = {}
            for step, name, dec, bits in _SEQ_ROW.findall(text):
                if name in _inputs(op) and name != "clk":
                    steps.setdefault(int(step), {})[name] = int(dec)
            res["values"] = {"cycles": [steps[k] for k in sorted(steps)]}
        return res


def classify(op, reference, mutant_text, prove=True):
    """One mutant -> {class, stage, errors / counterexample}."""
    r = check_bench(op, mutant_text) if op in BENCH_OPS else check_rtl(op, mutant_text)
    if r["status"] == "fail" and r["stage"] in ("screen", "structure"):
        return {"class": "invalid", "stage": r["stage"], "why": (r.get("errors") or [""])[0][:160]}
    if r["status"] == "fail":
        return {"class": "killed", "stage": r["stage"], "why": (r.get("errors") or [""])[0][:160]}
    if not prove:
        return {"class": "unproven", "stage": "pass", "why": "vectors passed; SAT not run (--no-prove)"}
    sat = _sat_equal(op, reference, mutant_text)
    if sat["result"] == "proved":
        why = (f"SAT: equal to the reference for every input sequence, {SEQ_DEPTH} cycles from reset (bounded)"
               if _clocked(op) else "SAT: equal to the reference for every input")
        return {"class": "equivalent", "stage": "pass", "why": why}
    if sat["result"] == "counterexample":
        ins = sat["values"] if _clocked(op) else {k: v for k, v in sat["values"].items() if k in _inputs(op)}
        return {"class": "missed", "stage": "pass", "why": "vectors passed but SAT found a differing input",
                "counterexample": ins, "outputs": {k: v for k, v in sat["values"].items() if "." in k}}
    return {"class": "unproven", "stage": "pass", "why": sat.get("error", "no SAT verdict")}


def score(rows):
    """killed / (killed + missed + unproven); None when no mutant is a real behaviour bug."""
    k = sum(r["class"] == "killed" for r in rows)
    bad = sum(r["class"] in ("missed", "unproven") for r in rows)
    return k / (k + bad) if k + bad else None


def run(ops=None, prove=True, progress=None):
    """Mutation test the reference design of every A2 operator (fabric) and benchmark design (bench).
    Returns {op: [row, ...]}."""
    from x2c.agents.rtl_agent import REFERENCE_VERILOG
    out = {}
    for op in ops or (sorted(OPS) + sorted(BENCH_OPS)):
        ref = REFERENCE_BENCH[op] if op in BENCH_OPS else REFERENCE_VERILOG[op]
        rows = []
        for i, m in enumerate(mutants(ref)):
            res = classify(op, ref, m["verilog"], prove=prove)
            rows.append({k: v for k, v in m.items() if k != "verilog"} | res)
            if progress:
                progress(op, i + 1, rows[-1])
        out[op] = rows
    return out


# ====================================================================================================
# pymutation: Mutation testing of the X2 simulator CODE for A4 (review: "we wrote the bugs"). The 13 bugs in src/x2c/verification/x2_checks.py were
# ====================================================================================================

EVIDENCE_LEVEL__pymutation = "python_behavioral_simulation: mutants of the X2 simulator code (NOT RTL, NOT silicon)"
MIN_TIMEOUT_S = 10          # a mutant is stopped after max(MIN_TIMEOUT_S, TIMEOUT_FACTOR x the healthy run)
TIMEOUT_FACTOR = 4
SPAWN_EXTRA_S = 20          # where processes cannot fork (Windows), each one re-imports everything first

_BIN = {ast.Add: [ast.Sub], ast.Sub: [ast.Add], ast.Mult: [ast.Add, ast.FloorDiv], ast.FloorDiv: [ast.Mult],
        ast.Div: [ast.Mult], ast.Mod: [ast.FloorDiv], ast.LShift: [ast.RShift], ast.RShift: [ast.LShift],
        ast.BitAnd: [ast.BitOr], ast.BitOr: [ast.BitAnd], ast.BitXor: [ast.BitOr], ast.Pow: [ast.Mult]}
_CMP = {ast.Lt: [ast.LtE, ast.Gt], ast.LtE: [ast.Lt], ast.Gt: [ast.GtE, ast.Lt], ast.GtE: [ast.Gt],
        ast.Eq: [ast.NotEq], ast.NotEq: [ast.Eq]}
_BOOL = {ast.And: ast.Or, ast.Or: ast.And}


def _docstring_nodes(tree):
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                out.add(id(first.value))
    return out


def _sites(tree):
    """Every (node, rule, detail, make_replacement) the rules can mutate, inside function bodies only."""
    skip = _docstring_nodes(tree)
    sites = []
    in_func = set()
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for stmt in fn.body:
                for n in ast.walk(stmt):
                    in_func.add(id(n))
    for n in ast.walk(tree):
        if id(n) not in in_func or id(n) in skip:
            continue
        if isinstance(n, ast.BinOp) and type(n.op) in _BIN:
            for new in _BIN[type(n.op)]:
                sites.append((n, f"{type(n.op).__name__}_to_{new.__name__}", "op", new))
        elif isinstance(n, ast.AugAssign) and type(n.op) in _BIN:
            for new in _BIN[type(n.op)][:1]:
                sites.append((n, f"aug_{type(n.op).__name__}_to_{new.__name__}", "op", new))
        elif isinstance(n, ast.Compare) and len(n.ops) == 1 and type(n.ops[0]) in _CMP:
            for new in _CMP[type(n.ops[0])]:
                sites.append((n, f"{type(n.ops[0]).__name__}_to_{new.__name__}", "cmp", new))
        elif isinstance(n, ast.BoolOp):
            sites.append((n, f"{type(n.op).__name__}_to_{_BOOL[type(n.op)].__name__}", "bool", _BOOL[type(n.op)]))
        elif isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.Not, ast.Invert)):
            sites.append((n, f"drop_{type(n.op).__name__}", "unary", None))
        elif isinstance(n, ast.Constant) and type(n.value) is int:
            sites.append((n, "int_plus_1", "int", n.value + 1))
            sites.append((n, "int_minus_1", "int", n.value - 1))
        elif isinstance(n, (ast.If, ast.While)):
            sites.append((n, "negate_condition", "cond", None))
    return sites


def _apply(node, kind, arg):
    """Replacement node for one site (or None to change node in place)."""
    if kind == "op":
        node.op = arg()
    elif kind == "cmp":
        node.ops = [arg()]
    elif kind == "bool":
        node.op = arg()
    elif kind == "unary":
        return node.operand
    elif kind == "int":
        node.value = arg
    elif kind == "cond":
        node.test = ast.UnaryOp(op=ast.Not(), operand=node.test)
    return None


def mutants__pymutation(source):
    """Every single-change mutant of a module's source: [{id, rule, line, code, source}], deterministic order.
    Each mutant changes exactly one site inside a function (docstrings and module-level code are left alone)."""
    tree = ast.parse(source)
    sites = _sites(tree)
    lines = source.splitlines()
    out, seen = [], {ast.unparse(tree)}
    for i, (node, rule, kind, arg) in enumerate(sites):
        t2 = copy.deepcopy(tree)
        target = _sites(t2)[i][0]
        parent_fix = _apply(target, kind, arg)
        if parent_fix is not None:                     # replace the node inside its parent
            for parent in ast.walk(t2):
                for field, value in ast.iter_fields(parent):
                    if value is target:
                        setattr(parent, field, parent_fix)
                    elif isinstance(value, list):
                        for j, v in enumerate(value):
                            if v is target:
                                value[j] = parent_fix
        ast.fix_missing_locations(t2)
        try:
            text = ast.unparse(t2)
        except Exception:                               # an invalid tree: skip it
            continue
        if text in seen:
            continue
        seen.add(text)
        ln = getattr(node, "lineno", 0)
        out.append({"id": f"{rule}@{ln}:{getattr(node, 'col_offset', 0)}", "rule": rule, "line": ln,
                    "code": lines[ln - 1].strip() if 0 < ln <= len(lines) else "", "source": text})
    return out


def load_module(source, like):
    """Execute mutant source as a fresh module that resolves imports like the module `like` (relative imports work).
    Nothing is written to disk and sys.modules is not changed."""
    mod = types.ModuleType(like.__name__)
    mod.__file__ = getattr(like, "__file__", None)
    mod.__package__ = like.__package__
    exec(compile(source, f"<mutant of {like.__name__}>", "exec"), mod.__dict__)
    return mod


@contextlib.contextmanager
def use_simulate(fn):
    """Make the X2 adapter call `fn` instead of the real simulator, for the duration of the block."""
    import x2c.verification.x2_checks as x2_adapter
    real = x2_adapter.simulate
    x2_adapter.simulate = fn
    try:
        yield
    finally:
        x2_adapter.simulate = real


def battery(seed=12345, n=160):
    """Independent labelling cases: all shapes 1..12, full INT8 range, edge values, zeros and identity."""
    rng = np.random.default_rng(seed)
    edges = np.array([-128, -127, -64, -1, 0, 1, 63, 64, 126, 127])
    cases = [(np.eye(4, dtype=int), rng.integers(-128, 128, (4, 4))), (np.zeros((3, 5), int), rng.integers(-128, 128, (5, 2))),
             (np.full((2, 12), -128), np.full((12, 3), -128)), (np.full((2, 12), 127), np.full((12, 3), 127)),
             (np.full((1, 12), -128), np.full((12, 1), 127))]
    while len(cases) < n:
        m, k, nn = (int(x) for x in rng.integers(1, 13, 3))
        kind = len(cases) % 3
        if kind == 0:
            A, B = rng.integers(-128, 128, (m, k)), rng.integers(-128, 128, (k, nn))
        elif kind == 1:
            A, B = rng.choice(edges, (m, k)), rng.choice(edges, (k, nn))
        else:
            A, B = rng.integers(-8, 9, (m, k)), rng.integers(-8, 9, (k, nn))
        cases.append((A, B))
    return cases


def _one(A, B):
    from x2c.verification.x2_checks import x2_matmul_report__x2_adapter as x2_matmul_report
    try:
        return np.asarray(x2_matmul_report(A, B)["output"], dtype=float)
    except Exception as e:                              # a crash is a behaviour change too
        return f"{type(e).__name__}"


def _outputs(cases):
    return [_one(A, B) for A, B in cases]


def _first_difference(cases, healthy_out):
    """Index of the first battery case where the current simulator differs from the healthy one (None: no difference).
    Stops at the first difference, so a real bug costs a few cases, not the whole battery."""
    for j, ((A, B), h) in enumerate(zip(cases, healthy_out)):
        if _differs(h, _one(A, B)):
            return j
    return None


def _differs(a, b):
    if isinstance(a, str) or isinstance(b, str):
        return a != b if isinstance(a, str) and isinstance(b, str) else True
    return a.shape != b.shape or not np.array_equal(a, b)


ENTRY = "BMsemi_Model.bm_models.core.pe:simulate"
COMPUTE = "BMsemi_Model.bm_models.vendor.neuromorphic_x1.neuromorphic_x2"    # where the X2 chip model computes


@contextlib.contextmanager
def _swapped(name, mod):
    """sys.modules[name] = mod for the block, so a module loaded inside it imports the mutant."""
    old = sys.modules.get(name)
    sys.modules[name] = mod
    try:
        yield
    finally:
        if old is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = old


def entry_with(mutant_source, module, entry=ENTRY):
    """The entry function (default pe.simulate) running on a mutant of `module`. When `module` is the entry's own
    module, the mutant is loaded directly. Otherwise the mutant of `module` is loaded, and a FRESH in-memory copy of the
    entry module is executed while sys.modules points at the mutant, so its `from ... import X` picks the mutated code.
    sys.modules and the files are left exactly as they were."""
    entry_mod, function = entry.split(":")
    real_target = importlib.import_module(module)
    mutant = load_module(mutant_source, real_target)
    if module == entry_mod:
        return getattr(mutant, function)
    real_entry = importlib.import_module(entry_mod)
    with _swapped(module, mutant):
        fresh = load_module(Path(real_entry.__file__).read_text(encoding="utf-8"), real_entry)
    return getattr(fresh, function)


def _suites(specs, wd, tag):
    from x2c.verification.x2_checks import run_all
    from x2c.verification.x2_checks import x2_matmul_report__x2_adapter as x2_matmul_report
    import x2c.verification.agent_tools as tools
    fixed = run_all(x2_fn=x2_matmul_report, report_path=str(Path(wd) / f"fixed_{tag}.json"))
    tools.reset_generated()
    gen = tools.run_generated_tests(specs, report_path=str(Path(wd) / f"gen_{tag}.json"), x2_fn=x2_matmul_report)
    return fixed["total"] - fixed["passed"], fixed["total"], len(gen.get("failed", [])), gen.get("total", 0)


def _base_row(m):
    return {k: m[k] for k in ("id", "rule", "line", "code")}


def _check_mutant(job):
    """One mutant: the battery, and both suites if the battery sees a different output. Runs in a child process."""
    m, healthy = job["mutant"], job["healthy"]
    row = _base_row(m)
    try:
        fn = entry_with(m["source"], job["module"], job["entry"])
    except Exception as e:
        row.update(cls="invalid", why=f"{type(e).__name__}: {e}"[:160])
        return row
    cases = job["cases"]
    with use_simulate(fn):
        first = _first_difference(cases, job["healthy_out"])
        if first is None:
            row.update(cls="no_change", why=f"same outputs on all {len(cases)} battery cases")
            return row
        ff, ft, gf, gt = _suites(job["specs"], job["workdir"], job["index"])
    fixed_hit, gen_hit = ff > healthy["fixed_failed"], gf > healthy["gen_failed"]
    cls = ("caught_by_both" if fixed_hit and gen_hit else "caught_by_fixed_only" if fixed_hit
           else "caught_by_generated_only" if gen_hit else "missed_by_both")
    A, B = cases[first]
    row.update(cls=cls, fixed=f"{ff}/{ft} failed", generated=f"{gf}/{gt} failed",
               battery_case=first, example={"A": A.tolist(), "B": B.tolist()})
    return row


def _child(conn, job):
    try:
        row = _check_mutant(job)
    except BaseException as e:                          # the mutant broke the test run itself (or called exit)
        row = _base_row(job["mutant"])
        row.update(cls="caught_by_both", stopped="crash",
                   why=f"the test run crashed: {type(e).__name__}: {e}"[:160])   # a crash fails every test
    conn.send(row)
    conn.close()


def _context():
    return mp.get_context("fork" if "fork" in mp.get_all_start_methods() else "spawn")


def _run_isolated(jobs, n_parallel, timeout_s, progress):
    """Run every job in its own process, at most n_parallel at a time. A process still running after timeout_s is
    killed: a hang is counted as caught (it fails every test). The real code and this process are never changed."""
    ctx = _context()
    todo, running, rows, done = list(enumerate(jobs)), {}, [None] * len(jobs), 0
    while todo or running:
        while todo and len(running) < n_parallel:
            i, job = todo.pop(0)
            recv, send = ctx.Pipe(duplex=False)
            proc = ctx.Process(target=_child, args=(send, job), daemon=True)
            proc.start()
            send.close()
            running[i] = (proc, recv, time.monotonic())
        finished = []
        for i, (proc, recv, t0) in running.items():
            row = None
            if recv.poll():
                try:
                    row = recv.recv()
                except EOFError:
                    row = None
            elif proc.is_alive() and time.monotonic() - t0 <= timeout_s:
                continue
            if row is None:
                row = _base_row(jobs[i]["mutant"])
                if proc.is_alive():
                    row.update(cls="caught_by_both", stopped="hang",
                               why=f"still running after {timeout_s:.0f}s: stopped (a hang fails every test)")
                else:
                    row.update(cls="caught_by_both", stopped="crash",
                               why=f"the process died (exit code {proc.exitcode}): a crash fails every test")
            finished.append((i, row))
        for i, row in finished:
            proc, recv, _ = running.pop(i)
            proc.join(2)
            if proc.is_alive():
                proc.kill()
                proc.join()
            recv.close()
            rows[i] = row
            done += 1
            if progress:
                progress(done, len(jobs), row)
        if not finished:
            time.sleep(0.05)
    return rows


def run__pymutation(specs, module=None, entry=ENTRY, max_mutants=150, progress=None, workdir=None, mutant_list=None,
        jobs=None, timeout_s=None, log=None):
    """Mutation test the simulator code. module = the module whose code is mutated (default: the entry's module);
    entry = "module:function" that the X2 adapter calls (default BMsemi pe.simulate). specs = A4's generated test specs
    (planned once against the healthy code). Each mutant runs in its own process, `jobs` at a time (default: one per
    CPU core), and is stopped after `timeout_s` (default: max(MIN_TIMEOUT_S, TIMEOUT_FACTOR x the healthy run)).
    Returns {"rows": [...], "healthy": {...}, "module": ..., ...}."""
    import tempfile

    entry_mod, function = entry.split(":")
    module = module or entry_mod
    real_mod = importlib.import_module(module)
    source = Path(real_mod.__file__).read_text(encoding="utf-8")
    healthy_fn = getattr(importlib.import_module(entry_mod), function)
    all_m = mutant_list if mutant_list is not None else mutants__pymutation(source)   # mutant_list: for tests
    pick = all_m if not max_mutants or len(all_m) <= max_mutants else \
        [all_m[round(i * (len(all_m) - 1) / (max_mutants - 1))] for i in range(max_mutants)]   # spread evenly
    cases = battery()
    wd = str(workdir or tempfile.mkdtemp(prefix="x2c_pymut_"))

    t0 = time.monotonic()
    with use_simulate(healthy_fn):                          # the baseline is the UNCHANGED code
        healthy_out = _outputs(cases)
        h = _suites(specs, wd, "healthy")
    healthy_s = round(time.monotonic() - t0, 2)
    if any(isinstance(o, str) for o in healthy_out) or h[0] or h[2]:
        raise RuntimeError(f"the unchanged {entry} already fails (battery or suites): fix that first; "
                           f"fixed {h[0]}/{h[1]} failed, generated {h[2]}/{h[3]} failed")
    healthy = {"fixed_failed": h[0], "fixed_total": h[1], "gen_failed": h[2], "gen_total": h[3]}
    if timeout_s is None:
        timeout_s = max(MIN_TIMEOUT_S, TIMEOUT_FACTOR * healthy_s)
        if _context().get_start_method() != "fork":
            timeout_s += SPAWN_EXTRA_S
    n_parallel = max(1, jobs or os.cpu_count() or 1)
    work = [{"mutant": m, "module": module, "entry": entry, "specs": specs, "cases": cases, "healthy_out": healthy_out,
             "healthy": healthy, "workdir": wd, "index": i} for i, m in enumerate(pick)]
    if log:
        log(f"healthy run {healthy_s:.1f}s | {len(work)} mutants, {n_parallel} at a time, "
            f"each stopped after {timeout_s:.0f}s")
    rows = _run_isolated(work, n_parallel, timeout_s, progress)
    return {"rows": rows, "healthy": healthy, "module": module, "entry": entry,
            "mutants_total": len(all_m), "mutants_run": len(pick), "battery_cases": len(cases),
            "healthy_seconds": round(healthy_s, 2), "timeout_seconds": round(timeout_s, 1), "jobs": n_parallel,
            "evidence_level": EVIDENCE_LEVEL__pymutation}


def summarize(rows):
    real = [r for r in rows if r["cls"].startswith(("caught", "missed"))]
    fixed = sum(r["cls"] in ("caught_by_both", "caught_by_fixed_only") for r in real)
    gen = sum(r["cls"] in ("caught_by_both", "caught_by_generated_only") for r in real)
    either = sum(r["cls"] != "missed_by_both" for r in real)
    return {"mutants": len(rows), "invalid": sum(r["cls"] == "invalid" for r in rows),
            "no_change": sum(r["cls"] == "no_change" for r in rows), "real_bugs": len(real),
            "fixed_caught": fixed, "generated_caught": gen, "either_caught": either,
            "only_generated": sum(r["cls"] == "caught_by_generated_only" for r in real),
            "only_fixed": sum(r["cls"] == "caught_by_fixed_only" for r in real),
            "hangs": sum(r.get("stopped") == "hang" for r in rows),
            "crashes": sum(r.get("stopped") == "crash" for r in rows),
            "missed_by_both": [r for r in real if r["cls"] == "missed_by_both"]}


# ====================================================================================================
# module_mutation: Mutation testing of the project's OWN modules: do the tests catch bugs nobody chose?   x2c eval code-mutants
# ====================================================================================================

ROOT = paths.ROOT
# module key -> (source file, its tests, a pytest -k filter or None). A test is "<merged test file>::<section>": the
# tests under that file's "# <section>.py: ..." header (each merged file keeps one header per former test file)
MODULES = {
    "x2_fast": ("src/x2c/compiler/x2.py::x2_fast", ["tests/test_x2.py::test_x2_fast"], None),
    "chip_program": ("src/x2c/compiler/program.py::chip_program", ["tests/test_chip.py::test_chip_program"], "not rtl"),
    "tflite_exec": ("src/x2c/verification/tflite.py::tflite_exec", ["tests/test_tflite.py::test_tflite_exec",
                                                            "tests/test_tflite.py::test_tflite_exec_ops"], None),
    "tflite_int8": ("src/x2c/verification/tflite.py::tflite_int8", ["tests/test_tflite.py::test_tflite_int8"], None),
    "bundle_repair": ("src/x2c/agents/repair.py::bundle_repair", ["tests/test_deploy.py::test_bundle_repair"], None),
    "media": ("src/x2c/media.py", ["tests/test_deploy.py::test_media"], None),
    "epilogue": ("src/x2c/compiler/program.py::epilogue", ["tests/test_tflite.py::test_epilogue"], None),
}


def section_lines(source, section):
    """First and last line of one module's section in a merged source file ("# <section>: ..." under a "# ====" line)."""
    lines = source.split("\n")
    heads = [i + 1 for i, ln in enumerate(lines) if i and lines[i - 1].startswith("# ====") and ln.startswith("# ")]
    for n, h in enumerate(heads):
        if lines[h - 1][2:].split(":")[0].strip() == section:
            end = heads[n + 1] - 2 if n + 1 < len(heads) else len(lines)
            return h, end
    raise KeyError(f"no section {section!r}")


def section_tests(path, section):
    """The test functions and classes under one section header of a merged test file."""
    lines, names, inside = Path(path).read_text().split("\n"), [], False
    for i, ln in enumerate(lines):
        if ln.startswith("# test_") and i and lines[i - 1].startswith("# ===="):
            inside = ln[2:].split(".py")[0] == section
        elif inside:
            m = re.match(r"(?:async\s+)?def (test\w+)|class (Test\w+)", ln)
            if m:
                names.append(m.group(1) or m.group(2))
    return names


def selection(tests, k=None, root=None):
    """Test files and the -k expression that select the given sections (and k)."""
    root = Path(root or ROOT)
    files, names = [], []
    for t in tests:
        f, _, section = t.partition("::")
        files += [f] if f not in files else []
        names += section_tests(root / f, section) if section else []
    expr = " or ".join(names)
    if k:
        expr = f"({expr}) and ({k})" if expr else k
    return files, expr or None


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


def run__module_mutation(module, jobs=None, max_mutants=None, say=print):
    src_rel, tests, k = MODULES[module]
    tests, k = selection(tests, k)
    src_rel, _, section = src_rel.partition("::")
    source = (ROOT / src_rel).read_text(encoding="utf-8")
    lo, hi = section_lines(source, section) if section else (1, source.count("\n") + 1)
    ms = [m for m in mutants__pymutation(source) if lo <= m["line"] <= hi]
    ms = ms[:max_mutants] if max_mutants else ms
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
    s = summarize__module_mutation(results)
    return {"module": module, "source": src_rel, "tests": tests, **s, "rows": results}


def summarize__module_mutation(rows):
    n = len(rows)
    caught = sum(r["status"] == "caught" for r in rows)
    explained = [r for r in rows if r["status"] == "explained"]
    survived = [r for r in rows if r["status"] == "survived"]
    return {"mutants": n, "caught": caught, "explained": len(explained), "survived": len(survived),
            "score_percent": round(100 * caught / max(1, n - len(explained)), 1),
            "survivors": [{k: r[k] for k in ("id", "key", "line", "code")} for r in survived]}
