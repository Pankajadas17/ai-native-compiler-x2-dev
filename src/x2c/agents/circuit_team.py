"""The circuit design team: A1, A2, A3 and A4 work on ONE eFPGA circuit until it is right and as small as they can make it.

    A1 plans      cells and pins the circuit may use; code checks the plan against the chip's free room
    A2 designs    each designer model writes its own version (agents/rtl_agent; the checker's verdict is its feedback)
    A4 attacks    it looks for inputs that break a version the checker accepted; every input is run, not believed
    code judges   right for every input of the model's own operations + A4's inputs + many random ones; then the real
                  chip build counts cells, RAM, multipliers and speed
    A3 explains   what is wrong or what takes the room, as advice for the next round
    A2 improves   with A3's advice, for a limited number of rounds, cost and time; it stops when a round brings nothing
    code saves    the smallest version that is right (agent_store/a2/<circuit>.v + .json)

Order and decisions are code; agents only propose. An agent that fails or answers nonsense is replaced by a default and
logged, so the loop always ends. Everything is kept: logs/agents/team/<circuit>/ (TEAM.md, every version, every talk).
A2 alone = the first designer's first version: TEAM.md compares it with what the team delivered.
Evidence: RTL simulation (Yosys, Icarus) and a real chip build: table8 alone, matmul8 in its slot of the whole eFPGA design. The
flow then builds the bitstream with the circuit in it (compiler/hardware_files); NOT silicon.
"""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from x2c.verification import gap_circuits as G

CHIP = {"cells": 2160, "pins": 36, "ram": 36, "multipliers": 18}      # classic_fabric_reram, the pinned chip
DESIGN = {"cells": 1521, "ram": 26, "multipliers": 4}                 # x2_engine3 with the slot empty (measured; the circuits here come on top)
FREE = CHIP["cells"] - DESIGN["cells"]
CLOCK_MHZ = 14
ROUNDS, TEAM_USD, MAX_ATTACKS = 2, 1.50, 64
WORTH = 0.03                                                          # a round must save 3 % of the cells to go on


# ---------------------------------------------------------------- code: the judge
def measure(block, verilog, work):
    """What the circuit takes, from a real chip build: {"cells", "ram", "multipliers", "pins", "mhz"} or {"error"}. matmul8 has more pins
    than the chip, so it is built where it will be, in the slot of the whole design; what the design takes without it is taken off,
    and mhz is the whole design's speed."""
    from x2c import paths
    from x2c.chip.fabric import _fmax
    for tool in ("yosys", "nextpnr-generic"):
        if not shutil.which(tool):
            return {"error": f"not measured: {tool} is not on PATH (OSS CAD Suite)"}
    if not (paths.ROOT / "sky130-reram-fpga").is_dir():
        return {"error": "not measured: the chip repository sky130-reram-fpga is not cloned"}
    work = Path(work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    (work / f"{block}.sv").write_text(verilog, encoding="utf-8")
    files, top = [work / f"{block}.sv"], block
    if inside := block == G.MATMUL:
        from x2c.compiler import efpga as F
        files, top = F.sources(files[0], work / "pinned"), F.DESIGN
    try:
        r = subprocess.run([sys.executable, "-m", "x2c", "build", "--name", "size", "--top", top, "--out", str(work), *map(str, files)],
                           cwd=paths.ROOT, capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired:
        return {"error": "the chip build took more than 15 minutes"}
    f = work / "size" / "flow_report.json"
    rep = json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}
    if rep.get("status") != "ok":
        return {"error": f"the chip build failed: {rep.get('failure') or (r.stderr or r.stdout)[-300:]}"}
    u = {k: v["used"] for k, v in rep["utilisation"].items()}
    out = {"cells": u["FABULOUS_LC"], "ram": u.get("RAM_32x4_2R_1W", 0), "multipliers": u.get("MACC_8x8_20", 0), "pins": u["IOBUF"], "mhz": _fmax(work / "size"),
           "measured": "alone"}
    if inside:
        out.update({k: max(0, out[k] - DESIGN[k]) for k in DESIGN}, whole_design_cells=out["cells"], measured="in its slot of the whole design; mhz is the whole design's")
    shutil.rmtree(work / "size", ignore_errors=True)                     # 5 MB of tool files per version; the numbers are kept
    return out


def attack(block, verilog, inputs):
    """Run A4's inputs on the circuit: (cycles run, [mismatches]). inputs: one sequence of clock cycles from power-up, each cycle all
    input ports except clk."""
    spec = G.GAPS[block]
    ports, seq = {k: v for k, v in spec["inputs"].items() if k != "clk"}, []
    for i in inputs:
        if not isinstance(i, dict) or set(i) != set(ports):
            raise ValueError(f"each cycle must give exactly {', '.join(ports)}")
        v = {k: int(i[k], 0) if isinstance(i[k], str) else int(i[k]) for k in i}
        for k, (w, signed) in ports.items():
            lo, hi = (-(1 << w - 1), (1 << w - 1) - 1) if signed else (0, (1 << w) - 1)
            if not lo <= v[k] <= hi:
                raise ValueError(f"{k} must be {lo}..{hi}")
        seq.append(v)
    out = next(iter(spec["outputs"]))
    want, care = (x[out][:, 0] for x in spec["golden"]({k: np.array([[c[k]] for c in seq]) for k in ports}))
    got = G.run_cycles(block, verilog, {k: [c[k] for c in seq] for k in ports})
    return len(seq), [{"cycle": t, "inputs": seq[t], "expected": int(want[t]), "got": int(got[t]) if got[t] < 1 << 40 else "undefined"}
                      for t in range(len(seq)) if care[t] and got[t] != want[t]]


def judge(block, verilog, g, ops, attacks, work):
    """Everything code can say about one version. right = every input of the model's operations, A4's inputs, random ones."""
    from x2c.verification.rtl import check_bench
    rows, _ = G._judge(block, verilog, g, ops)
    wrong = [f"operation {r['op']}: {r.get('why')}" for r in rows if not r["ok"]]
    broke = []
    for a in attacks:
        try:
            broke += attack(block, verilog, a)[1]
        except (ValueError, RuntimeError, KeyError, TypeError) as e:
            broke.append({"error": str(e)[:200]})
    if broke:
        wrong.append(f"A4 found {len(broke)} input(s) with a wrong answer, first: {json.dumps(broke[0])}")
    tried = sum(r.get("inputs_tested", 0) for r in rows) + sum(map(len, attacks))
    for seed in () if wrong else (4321, 4322):                                         # other made-up cycles than A2's checker
        r = check_bench(block, verilog, seed=seed)
        tried += r.get("vectors") or 0
        if r["status"] != "pass":
            wrong.append("other made-up cycles: " + "; ".join(map(str, r.get("errors") or [])) + f", first: {json.dumps((r.get('mismatches') or [None])[0], default=str)}")
            break
    out = {"right": not wrong, "wrong": wrong[:4], "inputs_tried": tried}
    out["size"] = measure(block, verilog, work) if not wrong else {"error": "not measured: the circuit is wrong"}
    return out


def too_slow(size):
    return bool(size.get("mhz")) and size["mhz"] < CLOCK_MHZ


def better(a, b):
    """Is version a better than b? Right first, then measured, then fast enough for the chip's clock, then fewer cells, then faster."""
    key = lambda v: (not v["judge"]["right"], "error" in v["judge"]["size"], too_slow(v["judge"]["size"]), v["judge"]["size"].get("cells", 1 << 30),          # noqa: E731
                     -(v["judge"]["size"].get("mhz") or 0))
    return b is None or key(a) < key(b)


# ---------------------------------------------------------------- the agents' instructions
A1_PROMPT = """You are the planning agent (A1) of a team that designs one small circuit for an FPGA. You set its budget.
Call chip_room first: it gives the circuit's job, the chip's free room and, if there is one, the size of the circuit so far.
Then answer with ONLY a JSON object: {"max_cells": integer, "max_pins": integer, "approach": "two or three sentences for
the designer: which structure needs the fewest logic cells"}. Be ambitious but realistic: the budget must be below the free
room, and below the present size if there is one."""

A4_PROMPT = """You are the test agent (A4) of a team that designs one small circuit. Your job is to BREAK it: find inputs for which its
answer is wrong. Call read_circuit first: it gives the exact behaviour that is wanted and the Verilog. Think about where
THIS Verilog could go wrong: too few bits, signed against unsigned, the largest and smallest values, long sums that need
the high bits, an enable that is off in between, one clock too early or too late, reading while writing. Then call try_inputs with a list of inputs (up to 64 per call, up to 4
calls). Code runs them against the exact answer and shows what broke. When you are done, answer with ONLY a JSON object:
{"broken": true or false, "summary": "one sentence"}. Only what try_inputs shows counts."""

A3_PROMPT = """You are the debug agent (A3) of a team that designs one small circuit. Call read_result first: it gives the wanted behaviour, the
Verilog, and what code measured (wrong answers, or the size and speed from the real chip build). If the circuit is wrong:
say why, from the evidence. If it is right: say which parts take the most logic cells and how the same answers can be had
with fewer (narrower numbers, one shared shifter or adder instead of two, no bits that are always the same). Answer with
ONLY a JSON object: {"cause": "one or two sentences", "advice": ["at most 4 concrete changes for the designer"]}.
The behaviour must stay exactly the same."""

NO_ARGS = {"type": "object", "properties": {}}


def _spec(block):
    from x2c.agents.rtl_agent import describe
    return describe(block)


def _ask(llm, prompt, task, schemas, call, log, need, steps=8):
    """One agent's turn: (JSON answer or {}, facts). Never raises."""
    from x2c.agents import llm as h
    from x2c.agents.rtl_agent import hexify                               # long decimal numbers trip the provider's filter
    try:
        r = h.run(llm, prompt, task, tools=dict(schemas=schemas, call=lambda n, a: hexify(call(n, a))), max_steps=steps, max_model_calls=steps + 4,
                  log=h.jsonl_logger(log, full=True),
                  end_check=lambda text, used: None if need in used and h.parse_json_object(text) is not None
                  else f"Call {need} first, then answer with ONLY the JSON object.")
        return h.parse_json_object(r["text"]) or {}, {"model": r.get("model"), "cost_usd": r.get("cost_usd") or 0, "error": r["llm_error"], "log": Path(log).name}
    except Exception as e:                                               # an agent that is down never stops the team
        return {}, {"model": None, "cost_usd": 0, "error": f"{type(e).__name__}: {str(e)[:200]}", "log": Path(log).name}


def a1_plan(llm, block, before, log):
    """The budget. Code keeps it inside the chip's free room, whatever A1 says."""
    now = (before or {}).get("cells")
    room = {"job": _spec(block)["behaviour"], "free_logic_cells": FREE, "free_pins": CHIP["pins"], "ram_blocks": CHIP["ram"], "multipliers_8x8": CHIP["multipliers"],
            "clock_mhz_needed": CLOCK_MHZ, "size_so_far": before or "no version yet"}
    ans, who = _ask(llm, A1_PROMPT, f"Set the budget for the circuit '{block}'.",
                    [{"name": "chip_room", "description": "The circuit's job, the chip's free room, the size so far.", "input_schema": NO_ARGS}],
                    lambda n, a: room if n == "chip_room" else {"error": f"unknown tool {n}"}, log, "chip_room")
    top = min(FREE, now or FREE)
    cells = ans.get("max_cells")
    ok = isinstance(cells, int) and not isinstance(cells, bool) and 0 < cells <= top
    return {"max_cells": cells if ok else top, "max_pins": CHIP["pins"], "approach": str(ans.get("approach") or "")[:600],
            "by": "A1" if ok else f"code's default (A1 proposed {cells!r})", "agent": who}


def a4_attack(llm, block, verilog, log):
    """A4 tries to break one version. Returns {"inputs": [lists that ran], "broken": [...], ...}."""
    ran, broken = [], []
    shape = f"one sequence of clock cycles from power-up: a list of {{{', '.join(k for k in G.GAPS[block]['inputs'] if k != 'clk')}}}"

    def call(name, args):
        if name == "read_circuit":
            return {"wanted": _spec(block), "verilog": verilog, "inputs_format": shape}
        if name != "try_inputs":
            return {"error": f"unknown tool {name}"}
        rows = (args or {}).get("inputs")
        if len(ran) >= 4:
            return {"error": "4 calls used: give your answer"}
        if not isinstance(rows, list) or not 0 < len(rows) <= MAX_ATTACKS:
            return {"error": f"inputs must be a list of 1 to {MAX_ATTACKS} entries: {shape}"}
        try:
            n, bad = attack(block, verilog, rows)
        except (ValueError, KeyError, TypeError, RuntimeError) as e:
            return {"error": str(e)[:300]}
        ran.append(rows)
        broken.extend(bad)
        return {"tried": n, "wrong_answers": len(bad), "first": bad[:4]}

    ans, who = _ask(llm, A4_PROMPT, f"Break this version of '{block}'.",
                    [{"name": "read_circuit", "description": "The wanted behaviour and the Verilog.", "input_schema": NO_ARGS},
                     {"name": "try_inputs", "description": f"Run inputs on the circuit and compare with the exact answer. inputs: {shape}.",
                      "input_schema": {"type": "object", "properties": {"inputs": {"type": "array", "items": {"type": "object"}}}, "required": ["inputs"]}}],
                    call, log, "try_inputs", steps=10)
    return {"inputs": ran, "tried": sum(map(len, ran)), "broken": broken[:10], "summary": str(ans.get("summary") or "")[:300], "agent": who}


def a3_explain(llm, block, version, plan, log):
    seen = {"wanted": _spec(block), "verilog": version["verilog"], "measured": version["judge"], "budget": plan["max_cells"]}
    ans, who = _ask(llm, A3_PROMPT, f"Explain the result of this version of '{block}'.",
                    [{"name": "read_result", "description": "Wanted behaviour, Verilog, and what code measured.", "input_schema": NO_ARGS}],
                    lambda n, a: seen if n == "read_result" else {"error": f"unknown tool {n}"}, log, "read_result")
    adv = ans.get("advice")
    return {"cause": str(ans.get("cause") or "")[:600], "advice": [str(a)[:400] for a in adv][:4] if isinstance(adv, list) else [], "agent": who}


def a2_design(llm, block, plan, base, advice, log, keep):
    """One designer writes (or improves) the circuit. Returns the version's facts, with "verilog" None when none passed."""
    from x2c.agents.rtl_agent import hexify, run_rtl_agent
    extra = (f"The team's budget: at most {plan['max_cells']} logic cells, as few as possible. Right answers come first. "
             + (f"The planner suggests: {plan['approach']} " if plan["approach"] else ""))
    if base:
        s = base["judge"]["size"]
        extra += (f"\nImprove this version, do not start from nothing. Code measured: {json.dumps(s)}. "
                  + (f"Wrong: {'; '.join(base['judge']['wrong'])}. " if base["judge"]["wrong"] else "Its answers are all right: keep them exactly. ")
                  + (f"The debug agent says: {advice['cause']} Changes it proposes: " + " ".join(f"({i}) {a}" for i, a in enumerate(advice["advice"], 1)) if advice else "")
                  + f"\nThe version:\n{base['verilog']}\n")
    try:
        r = run_rtl_agent(llm, block, out_dir=keep, max_steps=24, log_path=str(log), failed_dir=str(Path(keep) / "refused"), full_log=True, extra_task=hexify(extra))
    except Exception as e:
        return {"verilog": None, "agent": {"model": None, "cost_usd": 0, "error": f"{type(e).__name__}: {str(e)[:200]}", "log": Path(log).name}, "why": "A2 stopped"}
    who = {"model": r["model"], "cost_usd": r["cost_usd"] or 0, "error": r["llm_error"], "log": Path(log).name, "submissions": r["attempts"], "tests": r["draft_tests"]}
    text = Path(r["verilog_path"]).read_text(encoding="utf-8") if r["verified"] else None
    return {"verilog": text, "agent": who, "why": None if text else "refused by the checker: " + ("; ".join(map(str, r["last_errors"])) or r["llm_error"] or "nothing submitted")}


# ---------------------------------------------------------------- the loop
def design(block, g, ops, crew, folder, stored=None, rounds=ROUNDS, max_usd=TEAM_USD, say=lambda s: None):
    """crew = {"A1": make, "A2": [(name, make), ...], "A3": make, "A4": make}; make(usd left) gives an LLM. stored: a circuit to
    improve. Returns the record TEAM.md shows; record["verilog"] is the best right version or None."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    t0, spent, versions, attacks, talk = time.time(), 0.0, [], [], []
    best = None

    def left():
        return max(0.0, max_usd - spent)

    def pay(agent, what, who, seconds):
        nonlocal spent
        spent += who["cost_usd"]
        talk.append({"agent": agent, "did": what, **who, "seconds": round(seconds, 1)})

    def add(name, by, text, rnd):
        nonlocal best
        v = {"name": name, "by": by, "round": rnd, "verilog": text}
        (folder / f"{name}.v").write_text(text, encoding="utf-8")
        same = next((o for o in versions if o["verilog"].strip() == text.strip()), None)
        v["judge"] = same["judge"] if same else judge(block, text, g, ops, attacks, folder / "build")
        v["same_as"] = same["name"] if same else None
        versions.append(v)
        say(f"{name} by {by}: " + ("right" if v["judge"]["right"] else "WRONG") + f", {_size(v['judge']['size'])}")
        return v

    base = add("v0_stored", "an earlier run", stored, 0) if stored else None
    if base and base["judge"]["right"]:
        best = base
    t = time.time()
    plan = a1_plan(crew["A1"](left()), block, base["judge"]["size"] if base and "cells" in base["judge"]["size"] else None, folder / "a1_plan.jsonl")
    pay("A1", f"budget {plan['max_cells']} cells ({plan['by']})", plan["agent"], time.time() - t)
    advice, why_stop = None, f"the round limit ({rounds})"
    last_wrong = base if base and not base["judge"]["right"] else None

    for rnd in range(1, rounds + 1):
        start = best or last_wrong                                       # what this round improves (None: from nothing)
        if start and (advice is None or advice["of"] != start["name"]):
            t = time.time()
            advice = {**a3_explain(crew["A3"](left()), block, start, plan, folder / f"r{rnd}_a3.jsonl"), "of": start["name"]}
            pay("A3", f"explained {start['name']}: {advice['cause'][:160] or 'no answer'}", advice["agent"], time.time() - t)
        before = best
        for k, (label, make) in enumerate(crew["A2"], 1):
            if left() < 0.02:
                break
            t = time.time()
            d = a2_design(make(left()), block, plan, start, advice, folder / f"r{rnd}_a2_{k}.jsonl", folder / f"r{rnd}_a2_{k}")
            pay("A2", f"round {rnd}, {label}: " + ("a version that passed the checker" if d["verilog"] else d["why"][:200]), d["agent"], time.time() - t)
            if not d["verilog"]:
                continue
            v = add(f"v{len(versions) + (0 if stored else 1)}_r{rnd}_a2_{k}", d["agent"]["model"] or label, d["verilog"], rnd)
            if v["judge"]["right"] and not v["same_as"] and left() >= 0.01:
                t = time.time()
                a = a4_attack(crew["A4"](left()), block, v["verilog"], folder / f"r{rnd}_a4_{k}.jsonl")
                pay("A4", f"attacked {v['name']}: {a['tried']} inputs, {len(a['broken'])} broke it", a["agent"], time.time() - t)
                attacks += a["inputs"]                                   # every later version must stand these, too
                v["attack"] = {x: a[x] for x in ("tried", "broken", "summary")}
                if a["broken"]:
                    v["judge"] = {**v["judge"], "right": False, "wrong": [f"A4 found a wrong answer: {json.dumps(a['broken'][0], default=str)}"]}
                    say(f"{v['name']}: A4 broke it")
            if v["judge"]["right"] and better(v, best):
                best = v
            elif not v["judge"]["right"]:
                last_wrong = v
        if best and best is not before and attacks:                      # the best must also stand the attacks found after it
            broke = [b for a in attacks for b in attack(block, best["verilog"], a)[1]]
            if broke:
                best["judge"] = {**best["judge"], "right": False, "wrong": [f"A4 found a wrong answer: {json.dumps(broke[0], default=str)}"]}
                last_wrong, best = best, next((v for v in sorted(versions, key=lambda v: v["judge"]["size"].get("cells", 1 << 30)) if v["judge"]["right"]), None)
        if left() < 0.02:
            why_stop = f"the cost limit (${max_usd:.2f})"
            break
        if before and best and rnd < rounds:
            a, b = before["judge"]["size"].get("cells"), best["judge"]["size"].get("cells")
            if a and b and b > a * (1 - WORTH):
                why_stop = f"round {rnd} saved less than {WORTH:.0%}"
                break
    alone = next((v for v in versions if v["round"] == 1 and v["name"].endswith("_a2_1")), None)
    if alone and stored:
        alone = None                                                     # it had the stored version and A3's advice: not alone
    rec = {"circuit": block, "ops": [s["op"] for s in ops], "ok": best is not None, "best": best and best["name"], "by": best and best["by"],
           "judge": best and best["judge"], "plan": {k: plan[k] for k in ("max_cells", "approach", "by")}, "in_budget": bool(best) and best["judge"]["size"].get("cells", 1 << 30) <= plan["max_cells"],
           "stopped_because": why_stop, "cost_usd": round(spent, 4), "seconds": round(time.time() - t0, 1), "talk": talk,
           "attack_inputs": sum(map(len, attacks)), "improved_stored": bool(stored and best and best["name"] != "v0_stored"),
           "a2_alone": alone and {"right": alone["judge"]["right"], "size": alone["judge"]["size"]},
           "versions": [{k: v.get(k) for k in ("name", "by", "round", "judge", "attack", "same_as")} for v in versions]}
    (folder / "team.json").write_text(json.dumps(rec, indent=1, default=str) + "\n", encoding="utf-8")
    (folder / "TEAM.md").write_text(page(rec), encoding="utf-8")
    shutil.rmtree(folder / "build", ignore_errors=True)
    rec["verilog"] = best and best["verilog"]
    return rec


def _size(s):
    if "error" in s:
        return s["error"]
    return (f"{s['cells']} cells, {s['ram']} RAM, {s['multipliers']} multipliers" + (f", {s['mhz']:.2f} MHz" if s["mhz"] else "")
            + (f" (the whole design with it: {s['whole_design_cells']} of {CHIP['cells']} cells)" if "whole_design_cells" in s else ""))


def page(r):
    L = [f"# The team on `{r['circuit']}`", "",
         (f"**Result: `{r['best']}.v` by {r['by']}: {_size(r['judge']['size'])}**, right for all {r['judge']['inputs_tried']:,} inputs tried." if r["ok"]
          else "**Result: no version is right.** The operations stay in software."), "",
         f"Budget: {r['plan']['max_cells']} logic cells, set by {r['plan']['by']}: " + ("met." if r["in_budget"] else "not met."),
         f"Stopped by {r['stopped_because']}. Cost ${r['cost_usd']:.4f}, {r['seconds']:.0f} s.", ""]
    if r["ok"] and too_slow(r["judge"]["size"]):
        L += [f"**Too slow for the bitstream as it is:** {r['judge']['size']['mhz']:.2f} MHz, the chip's clock is {CLOCK_MHZ}. The slot stays empty.", ""]
    if a := r["a2_alone"]:
        L += [f"A2 alone (its first version): {'right' if a['right'] else 'WRONG'}, {_size(a['size'])}. The team: {_size(r['judge']['size']) if r['ok'] else 'nothing right'}.", ""]
    L += ["## Versions", "", "| Version | Round | By | Right? | Size and speed (real chip build) | A4's attack |", "|---|---:|---|---|---|---|"]
    for v in r["versions"]:
        at = v.get("attack")
        L.append((f"| {v['name']}{' **(best)**' if v['name'] == r['best'] else ''} | {v['round']} | {v['by']} | {'yes' if v['judge']['right'] else 'NO: ' + v['judge']['wrong'][0][:160]} "
                  f"| {'the same as ' + v['same_as'] if v['same_as'] else _size(v['judge']['size'])} | {'-' if not at else str(at['tried']) + ' inputs, ' + (str(len(at['broken'])) + ' broke it' if at['broken'] else 'none broke it')} |").replace("\n", " "))
    L += ["", "## Who did what", "", "| # | Agent | Model | What | Cost | Time | Full talk |", "|---:|---|---|---|---:|---:|---|"]
    for i, t in enumerate(r["talk"], 1):
        L.append(f"| {i} | {t['agent']} | {t['model'] or '-'} | {t['did']}{' (error: ' + str(t['error'])[:120] + ')' if t['error'] else ''} | ${t['cost_usd']:.4f} | {t['seconds']} s | `{t['log']}` |".replace("\n", " "))
    return "\n".join([*L, "", "Every version is a .v file here. Code decided right or wrong and the size; agents only proposed.",
                      "Simulation and a real chip build. hardware/CHECKS.md says whether it is in the bitstream. Not silicon."]) + "\n"


def agents_page_entry(rows, decided):
    """The team in logs/agents/AGENTS.md (flow_page): who answered, what it cost, where the full talk is."""
    talk = [t for r in rows for t in r["team"]["talk"]]
    return {"used": True, "why": "the design team (A1 plans, A2 designs, A4 attacks, A3 explains) worked on " + ", ".join(r["circuit"] for r in rows),
            "who": " + ".join(dict.fromkeys(str(t["model"] or "free stand-in") for t in talk)), "calls": [], "sent_back": [], "task": None,
            "answer": " / ".join(f"{t['agent']}: {t['did']}" for t in talk), "error": None, "cost_usd": sum(t["cost_usd"] for t in talk),
            "decided": decided, "file": ", ".join(f"team/{r['circuit']}/TEAM.md" for r in rows)}


# ---------------------------------------------------------------- free stand-ins (fixed rules, no AI): a rehearsal of the loop
class _StandIn:
    def __init__(self, first, answer):
        self.first, self.answer = first, answer

    def start(self, goal, tool_schemas, system_prompt=None):
        from x2c.agents.llm import Action
        return Action("tool_calls", calls=[self.first[0]])

    def send_tool_results(self, results, force_final=False):
        from x2c.agents.llm import Action
        self.first = self.first[1:]
        return Action("tool_calls", calls=[self.first[0]]) if self.first and not force_final else Action("final", text=self.answer)


def stand_ins(block, stored):
    """A2's stand-in hands in the stored circuit again: x2c has no Verilog of its own for these, so nothing can improve."""
    cycles = ([{"we": 1, "waddr": i, "wdata": 255 - i, "x": i} for i in (0, 255, 0, 255)] + [{"we": 0, "waddr": 0, "wdata": 1, "x": i} for i in (0, 255)]
              if block == G.TABLE else [{"en": int(t % 3 != 2), "first": int(t % 8 == 0), "a": a, "b": b, "za": -128, "zb": 127}
                                        for t, (a, b) in enumerate([(127, -128), (-128, 127), (127, 127), (-128, -128)] * 6)])
    return {"A1": lambda usd: _StandIn([("chip_room", {})], json.dumps({"max_cells": FREE, "max_pins": 36, "approach": ""})),
            "A2": [("stand-in", lambda usd: _StandIn([("get_spec", {}), ("submit_verilog", {"verilog": stored})], "[stand-in] handed in the stored circuit"))],
            "A3": lambda usd: _StandIn([("read_result", {})], json.dumps({"cause": "[stand-in] no analysis", "advice": []})),
            "A4": lambda usd: _StandIn([("read_circuit", {}), ("try_inputs", {"inputs": cycles})],
                                       json.dumps({"broken": False, "summary": "[stand-in] corner values"}))}


def real_crew(llm_model=None):
    """The real models: A2 has two designers (its model and its fallback), each limited by the team's money."""
    from x2c.agents.llm import AGENT_FALLBACKS, AGENT_MODELS, OpenRouter
    one = lambda agent, model=None: lambda usd: OpenRouter(model=model or llm_model, agent=agent, max_usd=min(1.0, max(usd, 0.01)))      # noqa: E731
    names = [llm_model] if llm_model else [AGENT_MODELS["A2"], AGENT_FALLBACKS["A2"][0]]
    return {"A1": one("A1"), "A2": [(n.split("/")[-1], one("A2", n)) for n in names], "A3": one("A3"), "A4": one("A4")}
