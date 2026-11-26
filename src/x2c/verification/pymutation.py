"""
Mutation testing of the X2 simulator CODE for A4 (review: "we wrote the bugs"). The 13 bugs in tests/faults.py were
written by us. Here nobody picks the bugs: every small change a rule can make to the Python source of the X2 simulator
(default: BMsemi_Model.bm_models.core.pe, the function `simulate`) is generated automatically, loaded IN MEMORY (the
read-only BMsemi files are never touched), and run through:

  fixed suite      the 25 fixed matmul tests (x2c bmsemi verify)
  generated tests  the specs A4 planned once against the healthy simulator
  battery          an independent set of 160 matrices (all shapes 1..12, full INT8 range, edge values) compared with
                   the UNCHANGED simulator: it decides whether a mutant really changes the outputs (the role Yosys SAT
                   plays for Verilog; a battery is strong evidence, not a proof)

Each mutant ends up in one class:
  invalid         the mutated module does not load
  no_change       the battery finds no different output (an equivalent mutant, or it only changes cycles/energy):
                  left out
  real bug        the battery finds a different output (or a crash). For these: caught by the fixed suite? by the
                  generated tests? MISSED by both? (a real test gap, shown with a battery case where it differs)

ML analogy: robustness testing with perturbations nobody chose: the mutants are the perturbations, the battery is the
ground-truth labeller, the two test suites are the detectors being scored.
Evidence level: Python behavioral simulation (NOT RTL, NOT silicon).
"""
import ast
import contextlib
import copy
import importlib
import multiprocessing as mp
import os
import sys
import time
import types
from pathlib import Path

import numpy as np

EVIDENCE_LEVEL = "python_behavioral_simulation: mutants of the X2 simulator code (NOT RTL, NOT silicon)"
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


def mutants(source):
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
    from x2c.bmsemi import x2_adapter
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
    from x2c.bmsemi.x2_adapter import x2_matmul_report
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
    from x2c.commands.bmsemi_verify import run_all
    from x2c.bmsemi.x2_adapter import x2_matmul_report
    from x2c.verification import tools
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


def run(specs, module=None, entry=ENTRY, max_mutants=150, progress=None, workdir=None, mutant_list=None,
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
    all_m = mutant_list if mutant_list is not None else mutants(source)   # mutant_list: for tests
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
            "evidence_level": EVIDENCE_LEVEL}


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
