"""x2c flow: a model, its mapping file and an input -> every layer on the X2 crossbars as the file places it, chained
to the model's final output, every tensor checked against TFLite; the agents only where they add something.

    x2c flow yolo26n                                    # the team's YOLO26n, its mapping file, bus.jpg
    x2c flow yolo26n --layers 1-10 --x2 bit             # only these layers on the crossbars (bit-level model)
    x2c flow model.tflite --image pic.jpg               # a model without a team file: x2c writes one (marked as such)
    x2c flow yolo26n --llm openrouter --repair 2        # agents with a real model (PAID only when they run)
    x2c flow yolo26n --layers 1 --plant-bug sign_flip   # a planted X2 bug: watch A3 name it (free with --llm mock)
    x2c flow yolo26n --layers 1 --x2 bit --demo-bug sign --llm mock   # a code bug in a throw-away copy: A3 + fix agent

Steps, in this order (each written to <out>/logs/run_log.txt and <out>/logs/steps/NN_<step>.json):
  1. inputs       the .tflite, the mapping file, the input picture (or a seeded random input)
  2. mapping      the team's file (config/mappings, compiler/maestro); none: x2c writes one (baseline, or A1 with --llm,
                  every choice checked by code) and says so; --suggest: A1 compares its choices with the team's file
  3. check        the file is legal on the crossbars and matches the model layer by layer (else: stop, which layer, why)
  4. reference    TFLite's interpreter (reference kernels) on the input: every tensor
  5. a4-tests     with --llm (or --a4): A4 picks tests for the file's risky spots (partial folds, > 16 rows, depthwise,
                  stride 2, ...); code runs them on the crossbar model vs exact integers, then against 29 planted bugs
  6. chain        input -> layer 1 on the crossbars as the file places it -> the operations between the layers (the exact
                  integer arithmetic) -> layer 2 -> ... -> output; every op's output compared with TFLite's
  7. output       the final output (YOLO: detections and the picture with boxes) and its comparison with TFLite
  8. debug        ONLY if a check failed: A3 names the cause from the first failing layer's accumulators; with
                  --repair N (and a real code bug) the fix agent changes the X2-path code in a throw-away copy, the
                  flow runs again there, and a fix that passes is kept on a branch for you to review (never merged)
     circuits     the circuits that A2 writes for the eFPGA design (verification/gap_circuits): reused from agent_store, else
                  A2 writes them (a real model only); code judges each on every input of the model's own operations, the
                  chain then takes those operations' values from the simulated circuit, and it is built into the bitstream
     hardware     with --hardware, after an exact run: <out>/hardware/1_efpga_bitstream.bit (everything after the crossbars)
                  + 2_crossbar_weights.bin, the two files for the chip, read back from disk and checked, CHECKS.md
                  (compiler/hardware_files, compiler/efpga, verification/chip_run)
  9. report       <out>/report.json; per layer <out>/logs/layers/layerN.json; tensors of the first 5 layers and of
                  every failing layer (--save-all: every layer)
Evidence: x2c's X2 crossbar model per the mapping file and TFLite's reference kernels; NOT the fabric, NOT silicon.
"""
import argparse
import copy
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from x2c import paths
from x2c.agents import flow_page as AP
from x2c.agents import store as ST

EVIDENCE = ("x2c's X2 crossbar model (32 x 32, 4-bit cells) per the mapping file, chained with TFLite's reference "
            "kernels as code; every tensor compared with TFLite; NOT the fabric, NOT silicon")
KEEP_FIRST = 5


class Log:
    """Every step, readable (run_log.txt) and complete (steps/NN_<step>.json)."""
    def __init__(self, out):
        self.dir = Path(out) / "logs"
        (self.dir / "steps").mkdir(parents=True, exist_ok=True)
        self.txt = self.dir / "run_log.txt"
        self.txt.write_text("", encoding="utf-8")
        self.n, self.t0, self.steps = 0, time.time(), []

    def line(self, text):
        print(text, flush=True)
        with self.txt.open("a", encoding="utf-8") as f:
            f.write(text + "\n")

    def step(self, name, ok, summary, data=None, seconds=None):
        self.n += 1
        rec = {"step": self.n, "name": name, "ok": ok, "summary": summary,
               "seconds": round(seconds, 1) if seconds is not None else None, **(data or {})}
        (self.dir / "steps" / f"{self.n:02d}_{name}.json").write_text(json.dumps(rec, indent=1, default=_j) + "\n",
                                                                       encoding="utf-8")
        self.steps.append({k: rec[k] for k in ("step", "name", "ok", "summary", "seconds")})
        mark = "PASS" if ok is True else "FAIL" if ok is False else "----"
        self.line(f"[{self.n:02d}] {mark} {name:10} {summary}" + (f"  ({rec['seconds']} s)" if seconds is not None else ""))
        return rec


def _j(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    return str(v)


def checksum(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def make_llm(name, agent, model=None):
    """The agent's model: none -> None (code only), mock -> the agent's stand-in, openrouter/groq -> a real model."""
    if name in (None, "none"):
        return None
    if name == "openrouter":
        from x2c.agents.llm import OpenRouter
        return OpenRouter(model=model, agent=agent)
    if name == "groq":
        from x2c.agents.llm import GroqLLM
        return GroqLLM(model=model)
    return "mock"


def resolve_input(g, it, name, image, seed):
    """(int8 input, picture shown, letterbox info or None, description)."""
    from x2c import media
    import x2c.verification.tflite as T
    shape = list(it.get_input_details()[0]["shape"])
    if image is None and "yolo" in name.lower():
        from x2c.commands.mapped import BUS
        image = paths.BMSEMI / BUS
    if image is not None:
        img = media.load_image(str(image))
        if shape[1:] == [640, 640, 3] and "yolo" in name.lower():
            boxed, letter = media.letterbox(img, 640)
            return media.yolo_input(boxed), img, letter, f"{Path(image).name} ({img.shape[1]} x {img.shape[0]}, letterboxed)"
        from x2c.commands.deploy import picture_input
        return picture_input(img, shape), img, None, f"{Path(image).name} (resized to the model's input)"
    return T.model_input(it, seed=seed), None, None, f"random INT8, seed {seed}"


def a1_verdict(a1):
    return (f"{len(a1['accepted'])} choice(s) accepted (legal and cheaper), {len(a1['rejected'])} refused; "
            "every other layer keeps the baseline")


def a3_report(g, op, Lm, it, hw, x2, fault, path, layer_no, chain_rows):
    """A3's evidence for the first failing crossbar layer, on TFLite's own input to it: accumulators (crossbar vs exact
    integers) and the INT8 output (crossbar vs TFLite), as samples (positions x channels)."""
    from x2c.commands.mapped import run_layer
    from x2c.verification.debug import LEVEL, _as2d
    keep = {}
    row, y, _ = run_layer(g, op, Lm, it, hw, x2, fault=fault, keep=keep)
    acc_ok = bool((keep["acc"] == keep["golden_acc"]).all())
    y_ref = np.asarray(it.get_tensor(op.outputs[0])).reshape(y.shape)
    P = min(64, keep["acc"].shape[0])
    K = min(32, keep["acc"].shape[1])
    yr, yy = y_ref.reshape(-1, y_ref.shape[-1])[:P, :K], np.asarray(y).reshape(-1, y.shape[-1])[:P, :K]
    facts = {"first_failing_step": f"layer {layer_no} {Lm['name']}", "kind": "x2_layer", "acc_equal": acc_ok,
             "out_equal": row["exact"],
             "where": ("the X2 path (accumulators differ)" if not acc_ok else
                       "the epilogue (accumulators exact, INT8 output differs)" if not row["exact"] else
                       "not reproduced on TFLite's input to this layer (the error comes from an earlier step)"),
             "failing_ops": [r["op"] for r in chain_rows if r["mismatches"]][:20]}
    results = [{"test": f"{Lm['name']} X2 sums (positions x channels)", "passed": acc_ok, "shape": [P, K],
                "expected": _as2d(keep["golden_acc"][:P, :K]).tolist(), "actual": _as2d(keep["acc"][:P, :K]).tolist(),
                "first_failing_layer": Lm["name"]},
               {"test": f"{Lm['name']} int8 output", "passed": row["exact"], "shape": [P, K],
                "expected": _as2d(yr).tolist(), "actual": _as2d(yy).tolist(), "first_failing_layer": Lm["name"]}]
    rep = {"total": 2, "passed": int(acc_ok) + int(row["exact"]), "level": LEVEL, "facts": facts, "results": results}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(rep, default=int), encoding="utf-8")
    return rep


def run_a3(llm_name, model, report_path, log_path):
    from x2c.agents.debug import run_debug_agent
    from x2c.agents.llm import MockDebugLLM
    llm = make_llm(llm_name, "A3", model)
    d = run_debug_agent(MockDebugLLM() if llm in (None, "mock") else llm, str(report_path), log_path=str(log_path), full_log=True)
    from x2c.verification.debug import CAUSES
    return {"final_cause": d["final_cause"], "final_cause_source": d["final_cause_source"],
            "known_fix": d.get("known_fix_for_cause") or (CAUSES.get(d["final_cause"]) or {}).get("fix"),
            "model_said": (d.get("diagnosis") or {}).get("cause_id"), "explanation": (d.get("diagnosis") or {}).get("explanation"),
            "rule_based_baseline": d.get("rule_based_baseline"), "observed_failure_categories": d.get("observed_failure_categories"),
            "model": d.get("model") or ("stand-in (rules, free)" if llm in (None, "mock") else None),
            "cost_usd": d.get("cost_usd"), "report": str(report_path), "log": str(log_path)}


def flow(model="yolo26n", mapping=None, image=None, seed=0, layers="all", x2="auto", llm="none", llm_model=None,
         a4=None, suggest=False, plant_bug=None, save_all=False, out=None, hardware=False, team=False):
    import x2c.compiler.maestro as M
    import x2c.frontend.sources as S
    import x2c.verification.tflite as T
    from x2c.commands.mapped import model_file, parse_layers, run_layer, SAVE_UP_TO
    from x2c.compiler.partition import load_hardware

    name, tfl = model_file(model)
    out = Path(out or paths.ROOT / "deploy" / name / "flow")
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out)
    rep = {"model": name, "tflite": str(tfl), "evidence_level": EVIDENCE, "llm": llm, "ok": False, "a3": None}
    ad = log.dir / "agents"
    ad.mkdir(exist_ok=True)
    who = rep["agents"] = {"A1": AP.unused("the run stopped before it"), "A2": AP.unused(AP.A2_WHY),
                           "A3": AP.unused("no crossbar check failed, so there was nothing to debug"),
                           "A4": AP.unused("the run stopped before it"),
                           "fix": AP.unused("nothing to repair")}
    log.line(f"x2c flow {name}  {time.strftime('%Y-%m-%d %H:%M:%S')}  llm={llm}" + (f"  planted bug={plant_bug}" if plant_bug else ""))

    real = llm in ("openrouter", "groq")         # a real model: its accepted work is kept for the next runs (agents/store)

    # 1. inputs ------------------------------------------------------------------------------------------------
    t = time.time()
    g = S.load(tfl)
    hw = copy.deepcopy(load_hardware())
    hw["x2"]["cell_bits"] = 4
    it = T.interpreter(str(tfl))
    x, shown, letter, source = resolve_input(g, it, name, image, seed)
    np.save(log.dir / "input_int8.npy", x)
    log.step("inputs", True, f"{tfl.name}, input {source} {list(x.shape)}",
             {"tflite": str(tfl), "tflite_sha256": hashlib.sha256(Path(tfl).read_bytes()).hexdigest(), "input": source,
              "input_shape": list(x.shape), "input_checksum": checksum(x), "crossbars": hw["x2"]["blocks"],
              "crossbar_size": [hw["x2"]["rows"], hw["x2"]["cols"]], "cell_bits": 4}, time.time() - t)

    # 2. mapping -----------------------------------------------------------------------------------------------
    t = time.time()
    from x2c.compiler import mapping_writer as MW
    mpath = M.mapping_for(model if str(model).endswith(".tflite") else name, mapping)

    def a1_llm():                                # made only when A1 has work
        a1 = make_llm(llm, "A1", llm_model)
        return MW.MockMappingWriterLLM() if a1 == "mock" else a1
    mkey = f"{name}_{ST.digest(tfl)}.m"
    stored = ST.load("a1", mkey) if mpath is None else None
    if stored:                                   # A1's file from an earlier run for exactly this model: checked again below
        mpath = MW.save(out / "mapping" / f"{name}_x2c.m", stored)
        who["A1"] = AP.unused("its mapping file from an earlier run is reused (the same model)")
        rep["mapping_source"] = "x2c (no team file: A1's from an earlier run + code check)"
        log.step("mapping", True, f"no team mapping file: {mpath.name} from an earlier run is reused (A1 + code check); "
                 "replace it with the team's file when it arrives", {"path": str(mpath), "store": mkey}, time.time() - t)
    elif mpath is None:
        w = MW.write(g, name, hw, a1_llm(), log_path=log.dir / "agents" / "a1_mapping.jsonl")
        mpath = MW.save(out / "mapping" / f"{name}_x2c.m", w["text"])
        if real and w["a1"] and not w["a1"].get("llm_error"):
            ST.save("a1", mkey, w["text"])
        who["A1"] = (AP.used(ad, "a1_mapping.jsonl", "the model has no team mapping file", a1_verdict(w["a1"])) if w["a1"]
                     else AP.unused("llm = none: code wrote the baseline mapping without an agent"))
        rep["mapping_source"] = "x2c (no team file: " + ("A1 + code check" if w["a1"] else "baseline") + ")"
        log.step("mapping", True, f"no team mapping file: x2c wrote {mpath.name} ({rep['mapping_source']}); replace it "
                 "with the team's file when it arrives", {"path": str(mpath), "a1": w["a1"], "cost_x2c_estimate": w["cost"]},
                 time.time() - t)
    else:
        rep["mapping_source"] = "team file"
        (out / "mapping").mkdir(exist_ok=True)               # a copy of the file that ran, in the same folder as the results
        (out / "mapping" / Path(mpath).name).write_bytes(Path(mpath).read_bytes())
        data = {"path": str(mpath), "sha256": hashlib.sha256(Path(mpath).read_bytes()).hexdigest()}
        who["A1"] = AP.unused("the team's mapping file is there and is used as it is (suggest = off)")
        if suggest:
            s = MW.suggest(g, M.load(mpath), name, hw, a1_llm(), log_path=log.dir / "agents" / "a1_suggest.jsonl")
            (log.dir / "agents").mkdir(exist_ok=True)
            (log.dir / "agents" / "a1_suggestions.json").write_text(json.dumps(s, indent=1, default=_j), encoding="utf-8")
            who["A1"] = (AP.used(ad, "a1_suggest.jsonl", "suggest = on", a1_verdict(s["a1"]) + "; the team's file still runs")
                         if s["a1"] else AP.unused("llm = none: code alone compared the choices"))
            data["suggestions"] = {"cheaper_layers_by_x2c_estimate": s["cheaper_layers"], "file": "logs/agents/a1_suggestions.json"}
        log.step("mapping", True, f"team file {Path(mpath).name}" + (f"; A1 suggests other choices for {len(data['suggestions']['cheaper_layers_by_x2c_estimate'])} layers (suggestions only)" if suggest else ""),
                 data, time.time() - t)
    rep["mapping"] = str(mpath)

    # 3. check -------------------------------------------------------------------------------------------------
    t = time.time()
    m = M.load(mpath)
    errs, totals, findings = M.check(m, hw["x2"]["blocks"])
    mism = M.match(g, m["layers"])
    if errs or mism:
        log.step("check", False, f"{Path(mpath).name} cannot run {name}: " + "; ".join((errs + mism)[:3]),
                 {"errors": errs, "mismatches": mism}, time.time() - t)
        rep.update(steps=log.steps, stopped_at="check")
        return _finish(rep, out, log)
    log.step("check", True, f"{len(m['layers'])} layers legal on {hw['x2']['blocks']} crossbars and matching the model",
             {"totals": totals, "findings": findings}, time.time() - t)

    # 4. reference ---------------------------------------------------------------------------------------------
    t = time.time()
    T.run_model(it, x)
    ref_out = {o: np.asarray(it.get_tensor(o)) for o in g.outputs}
    log.step("reference", True, f"TFLite (reference kernels) ran {len(g.ops)} ops", {"outputs": {str(k): list(v.shape) for k, v in ref_out.items()}},
             time.time() - t)

    fault = None
    if plant_bug:
        from x2c.commands.agents import a4_catalogue
        fault = {lab: fn for lab, fn, _ in a4_catalogue()}.get(plant_bug)
        if fault is None:
            raise SystemExit(f"--plant-bug {plant_bug}: not a planted bug; choose from x2c eval a4's list")

    # 5. A4 tests ----------------------------------------------------------------------------------------------
    rep["a4"] = None
    who["A4"] = AP.unused("switched off (a4 = off, or llm = none)")
    if (a4 if a4 is not None else llm != "none"):
        t = time.time()
        from x2c.agents import mapping_tests as MT
        tkey = f"{name}_{ST.digest(tfl, mpath)}.json"
        had = ST.load("a4", tkey)
        if had:                                  # A4's tests from an earlier run for exactly this model and mapping file
            r = {"tests": had["tests"], "results": MT.run_tests(g, m, hw, had["tests"]), "features": MT.features(g, m, hw),
                 "agent": {"model": had.get("model"), "reused_from": tkey}}
        else:
            a4_llm = make_llm(llm, "A4", llm_model)
            r = MT.plan(MT.MockMappingTestLLM() if a4_llm in (None, "mock") else a4_llm, g, m, hw,
                        log_path=log.dir / "agents" / "a4_mapping_tests.jsonl")
        sc = MT.self_check(g, m, hw, r["tests"])
        fallback = None
        if not any("passed" in x_ for x_ in r["results"]):      # no usable test from the model: that is not a crossbar failure
            fallback = (r["agent"] or {}).get("llm_error") or "the model gave no test that can run"
            r = {**r, "tests": (sp := MT.stand_in_plan(r["features"])), "results": MT.run_tests(g, m, hw, sp)}
            sc = MT.self_check(g, m, hw, sp)
        healthy = [x_ for x_ in r["results"] if "passed" in x_]
        ok4 = bool(healthy) and all(x_["passed"] for x_ in healthy)
        rep["a4"] = {"tests": len(r["tests"]), "all_pass_on_healthy": ok4, "planted_bugs_caught": sc["caught_count"],
                     "missed": sc["missed"], "agent": r["agent"], "fallback": fallback}
        if real and not had and not fallback:
            ST.save("a4", tkey, {"tests": r["tests"], "model": (r["agent"] or {}).get("model"), "mapping": Path(mpath).name,
                                 "written": time.strftime("%Y-%m-%d")})
        who["A4"] = AP.unused(f"its {len(r['tests'])} tests from an earlier run are run again (the same model and mapping file; "
                              f"they catch {sc['caught_count']} planted bugs)") if had else AP.used(
                            ad, "a4_mapping_tests.jsonl", "tests the mapping file before the full run",
                            f"{sum(x_['passed'] for x_ in healthy)}/{len(healthy)} tests pass on the healthy crossbar model, "
                            f"the tests catch {sc['caught_count']} planted bugs (missed: {', '.join(sc['missed']) or 'none'})"
                            + (f"; the code's own test list was used, because: {fallback}" if fallback else ""))
        log.step("a4-tests", ok4, ("A4's stored " if had else "") + f"{len(healthy)} tests on the mapping's risky spots, "
                 f"{sum(x_['passed'] for x_ in healthy)} pass on the healthy model; they catch {sc['caught_count']} planted bugs",
                 {"tests": r["tests"], "results": r["results"], "self_check": sc, "agent": r["agent"]}, time.time() - t)

    # the eFPGA circuits the model still needs (A2 writes them; the library's are reused) ------------------------
    t = time.time()
    from x2c.compiler import efpga as EF
    from x2c.verification import gap_circuits as GC
    from x2c.agents import circuit_team as CT
    a2_models, crew = [], None
    if llm == "openrouter":                      # the design team: a missing circuit, or with --team also a stored one
        crew = lambda block, stored: CT.real_crew(llm_model)                                                 # noqa: E731
    elif real:                                   # Groq: A2 alone
        a2_models = [lambda: make_llm(llm, "A2", llm_model)]
    elif llm == "mock" and team:                 # a free rehearsal: the stand-ins can only hand in a stored circuit again
        crew = lambda block, stored: CT.stand_ins(block, stored) if stored else None                         # noqa: E731
    gaps, circuits = GC.provide(g, out / "circuits", a2_models, ad, crew=crew, improve=team, say=log.line)
    from x2c.verification import dataflow as DF
    moved = DF.write(gaps, g, it.get_tensor, out / "circuits")     # how data moves in and out of them, value by value
    plan = EF.plan(g)
    slot = GC.for_the_slot(gaps, out / "circuits")
    others = {why: sum(s.get("why") == why for s in plan) for why in dict.fromkeys(s["why"] for s in plan if s["where"] == "missing")}
    rep["circuits"] = {"needed": gaps, "ops_on_a2_circuits": sorted(circuits), "where_everything_runs": EF.count(plan, slot is not None), "no_circuit_yet": others, "dataflow": moved}
    if not gaps:
        who["A2"] = AP.unused("this model needs none of the circuits that A2 writes")
        log.step("circuits", None, "this model needs none of the circuits that A2 writes", rep["circuits"], time.time() - t)
    else:
        wrote = [r for r in gaps if any("verified" in x_ for x_ in r["tries"])]
        said = "; ".join(f"{r['circuit']} ({len(r['ops'])} ops): " + (f"{r['source']}, right for every input" + (f", but {r['unfit']}" if r.get("unfit") else "") if r["ok"] else f"{r['why']}") for r in gaps)
        teams = [r for r in gaps if r.get("team")]
        if teams:
            who["A2"] = CT.agents_page_entry(teams, said)
            for n in ("A1", "A3", "A4"):         # their work in the team is on TEAM.md; the table must not hide it
                AP.in_the_team(who[n], [{**t, "log": f"team/{r['circuit']}/{t['log']}"} for r in teams for t in r["team"]["talk"] if t["agent"] == n])
            rep["team"] = {r["circuit"]: {k: r["team"][k] for k in ("best", "by", "ok", "in_budget", "cost_usd", "a2_alone", "improved_stored")} for r in teams}
        elif wrote:
            runs = [AP.used(ad, x_["log"], "", "") for r in wrote for x_ in r["tries"] if "verified" in x_]
            who["A2"] = {**runs[0], "who": " + ".join(dict.fromkeys(u["who"] for u in runs)), "why": "the model needs circuits nobody has written: " + ", ".join(r["circuit"] for r in wrote),
                         "calls": [c for u in runs for c in u["calls"]], "sent_back": [c for u in runs for c in u["sent_back"]],
                         "answer": " / ".join(str(u["answer"]) for u in runs), "decided": said,
                         "cost_usd": sum(u["cost_usd"] or 0 for u in runs), "file": ", ".join(u["file"] for u in runs)}
        else:
            who["A2"] = AP.unused("its circuits from an earlier run are reused" if all(r["ok"] for r in gaps)
                                  else "it was called and stopped: " + said if any(r["tries"] for r in gaps)
                                  else "it has work (" + ", ".join(r["circuit"] for r in gaps if not r["ok"]) + "), but only a real model writes "
                                       "Verilog: agents = openrouter")
        log.step("circuits", True if all(r["ok"] for r in gaps) else False if any(r["tries"] or r["source"] for r in gaps if not r["ok"]) else None,
                 said + f". {len(circuits)} operations run on the simulated circuits"
                 + (". No circuit yet: " + "; ".join(f"{v} op(s): {k}" for k, v in others.items()) if others else ""), rep["circuits"], time.time() - t)

    # 6. chain -------------------------------------------------------------------------------------------------
    t = time.time()
    ops = [op for op in g.ops if op.type in T.CONV_OPS]
    chosen = set(parse_layers(layers, len(m["layers"])))
    x2m = ("bit" if len(chosen) <= SAVE_UP_TO else "fast") if x2 == "auto" else x2
    by_op = {op.index: (i + 1, op) for i, op in enumerate(ops)}
    layer_rows, failing = [], []
    (log.dir / "layers").mkdir(exist_ok=True)

    def conv(g_, op, ins):
        n, _ = by_op[op.index]
        x_in = np.asarray(ins[0])
        src = op.inputs[2] if op.type == "TRANSPOSE_CONV" else op.inputs[0]
        same_in = bool(np.array_equal(x_in, it.get_tensor(src)))
        y_tfl = np.asarray(it.get_tensor(op.outputs[0]))
        if n not in chosen:                     # not on the crossbars in this run: the exact integer formula
            y = T.conv_op(g_, op, x_in)[0]
            layer_rows.append({"layer": n, "name": m["layers"][n - 1]["name"], "on_crossbars": False,
                               "input_matches_tflite": same_in, "exact": bool(np.array_equal(np.asarray(y).reshape(y_tfl.shape), y_tfl))})
            return [np.asarray(y).reshape(y_tfl.shape)]
        if x_in.ndim == 4 and x_in.shape[0] > 1 and y_tfl.ndim == 4:   # a batch: one picture at a time
            parts = [run_layer(g_, op, m["layers"][n - 1], it, hw, x2m, x_in=x_in[b], y_ref=y_tfl[b], fault=fault)
                     for b in range(x_in.shape[0])]
            row = parts[0][0]
            row.update(positions=sum(p_[0]["positions"] for p_ in parts),
                       differs_from_tflite=sum(p_[0]["differs_from_tflite"] for p_ in parts), batch=x_in.shape[0])
            row["exact"] = row["differs_from_tflite"] == 0
            y = np.stack([np.asarray(p_[1]) for p_ in parts])
        else:
            row, y, _ = run_layer(g_, op, m["layers"][n - 1], it, hw, x2m, x_in=x_in, y_ref=y_tfl, fault=fault)
        y = np.asarray(y).reshape(y_tfl.shape)
        row.update(layer=n, on_crossbars=True, input_matches_tflite=same_in, input_checksum=checksum(x_in),
                   output_checksum=checksum(y), per_pe=row["per_pe"][:8])
        layer_rows.append(row)
        keep_it = save_all or n <= KEEP_FIRST or not row["exact"]
        if not row["exact"]:
            failing.append(n)
        if keep_it:
            d = log.dir / "layers" / f"layer{n}"
            d.mkdir(parents=True, exist_ok=True)
            np.save(d / "input_int8.npy", x_in)
            np.save(d / "output_int8.npy", y)
            np.save(d / "tflite_output_int8.npy", y_tfl)
        (log.dir / "layers" / f"layer{n}.json").write_text(json.dumps(row, indent=1, default=_j) + "\n", encoding="utf-8")
        mark = "exact" if row["exact"] else f"{row['differs_from_tflite']} values differ"
        log.line(f"     layer {n:3} {row['name']:22} {row['op_type']:18} {row['pes']:3} PEs, {row['crossbars']:3} crossbars,"
                 f" {row['positions']:7,} positions | {mark} ({row['seconds']} s)")
        return [y]

    used = []
    outs, op_rows, own = T.run(g, x, it, anchor=T.FLOAT_OPS, conv=conv, fallback=it, used=used, circuits=circuits)
    bad_ops = [r for r in op_rows if r["mismatches"]]
    xb = [r for r in layer_rows if r.get("on_crossbars")]
    chain_ok = not bad_ops
    rep["chain"] = {"ops": len(op_rows), "ops_differ": len(bad_ops), "layers_on_crossbars": len(xb),
                    "layers_exact": sum(r["exact"] for r in xb), "failing_layers": failing, "x2_model": x2m,
                    "anchored_float_ops": list(T.FLOAT_OPS), "host_ran_tflite_kernel_for": sorted(set(used)), "ops_on_a2_circuits": len(circuits),
                    "first_failing_op": bad_ops[0] if bad_ops else None}
    (log.dir / "ops.json").write_text(json.dumps(op_rows, indent=0) + "\n", encoding="utf-8")
    log.step("chain", chain_ok, f"{len(xb)} layers on the crossbars ({x2m} model), {rep['chain']['layers_exact']} exact; "
             f"{len(op_rows)} ops compared with TFLite, {len(bad_ops)} differ",
             {**rep["chain"], "layers": [{k: r.get(k) for k in ("layer", "name", "on_crossbars", "exact", "pes", "crossbars",
                                                                 "positions", "differs_from_tflite", "input_matches_tflite")}
                                         for r in layer_rows]}, time.time() - t)

    # 7. output ------------------------------------------------------------------------------------------------
    t = time.time()
    od = out / "output"
    od.mkdir(exist_ok=True)
    y = np.asarray(outs[g.outputs[0]])
    np.save(od / "output.npy", y)
    np.save(od / "tflite_output.npy", ref_out[g.outputs[0]])
    same = all(np.array_equal(np.asarray(outs[o]), ref_out[o]) for o in g.outputs)
    data = {"output_shape": list(y.shape), "equal_to_tflite": same,
            "values_differ": int(sum(np.sum(np.asarray(outs[o]) != ref_out[o]) for o in g.outputs))}
    summary = f"final output {list(y.shape)} " + ("== TFLite's" if same else f"differs from TFLite in {data['values_differ']} values")
    if boxes := letter is not None and y.ndim == 3 and y.shape[2] == 6:
        from x2c import media
        q = it.get_output_details()[0]["quantization_parameters"]
        dets = media.yolo_detections(y, q["scales"][0], q["zero_points"][0], letter, 640)
        ref_dets = media.yolo_detections(ref_out[g.outputs[0]], q["scales"][0], q["zero_points"][0], letter, 640)
        fine = media.yolo_box_tensors(g)            # the export rounds the boxes coarsely at the end: use the tensors before
        if fine:
            media.save_json(dets, od / "detections_model_output.json")
            dets = media.yolo_fine_detections(g, own.__getitem__, fine, letter)
            ref_dets = media.yolo_fine_detections(g, it.get_tensor, fine, letter)
            data["boxes_from"] = {**fine, "why": f"the model's final output has one scale for boxes, scores and class numbers (a "
                                  f"step of {fine['coarse_step'] * 640:.0f} of 640 pixels); these are its own values before that "
                                  f"rounding (a step of {fine['fine_step'] * 640:.0f}). detections_model_output.json: the final output as it is"}
        media.save_json(dets, od / "detections.json")
        media.save_json(ref_dets, od / "tflite_detections.json")
        media.draw_detections(shown, dets, od / "result.png")
        data.update(detections=len(dets), tflite_detections=len(ref_dets), same_detections=dets == ref_dets)
        summary += f"; {len(dets)} detections: " + ", ".join(f"{d['name']} {d['score']}" for d in dets[:6])
        if fine:
            summary += (f" (boxes read before the model's last rounding, whose step is {fine['coarse_step'] * 640:.0f} pixels; "
                        f"now {fine['fine_step'] * 640:.0f})")
    log.step("output", same, summary, data, time.time() - t)
    rep["output"] = data

    rep["ok"] = chain_ok and same and (rep["a4"] is None or rep["a4"]["all_pass_on_healthy"])

    # 8. the two files for the chip (only of a run that is exact) ----------------------------------------------
    if hardware and rep["ok"]:
        t = time.time()
        from x2c.compiler import hardware_files as HF
        h = HF.make(g, m, name, it, hw, out / "hardware", log.dir / "hardware", slot, picture=(shown, letter) if boxes else None, say=log.line)
        rep["hardware"] = {k: h[k] for k in ("ok", "final", "summary", "program", "bitstream", "loaded", "counts", "missing", "embeddings", "folder")}
        log.step("hardware", h["ok"], h["summary"], h, time.time() - t)
        rep["ok"] = h["ok"]
        if not h["ok"]:
            who["A3"] = AP.unused("the crossbar layers are exact; a chip file failed its checks (hardware/CHECKS.md says where)")
            rep["steps"] = log.steps
            return _finish(rep, out, log)

    # 9. debug (only on a failure) -----------------------------------------------------------------------------
    if not rep["ok"]:
        t = time.time()
        if failing:
            n = failing[0]
            from x2c.verification.debug import REPORTS_DIR       # A3 reads reports only from reports/ (a safety rule)
            path = REPORTS_DIR / "flow" / name / "a3_evidence.json"
            ev = a3_report(g, ops[n - 1], m["layers"][n - 1], it, hw, x2m, fault, path, n, op_rows)
            rep["a3"] = {"facts": ev["facts"], **run_a3(llm, llm_model, path, log.dir / "agents" / "a3_log.jsonl")}
            import shutil
            shutil.copy2(path, log.dir / "agents" / "a3_evidence.json")
            rep["a3"]["report"] = "logs/agents/a3_evidence.json"
            who["A3"] = AP.used(ad, "a3_log.jsonl", f"{ev['facts']['first_failing_step']} failed",
                                f"cause = {rep['a3']['final_cause']} ({'the answer agrees with the code rules' if rep['a3']['final_cause_source'] == 'llm_validated' else rep['a3']['final_cause_source']}); suggested fix: {rep['a3']['known_fix'] or '-'}")
            log.step("debug", None, f"A3 ({rep['a3']['model']}): {rep['a3']['final_cause']} at {ev['facts']['first_failing_step']}"
                     f" ({ev['facts']['where']}); fix: {(rep['a3']['known_fix'] or '-')[:120]}", {"a3": rep["a3"]}, time.time() - t)
        else:
            rep["a3"] = {"final_cause": "unknown", "facts": {"first_failing_step": str(rep["chain"]["first_failing_op"]),
                                                             "kind": "host_op_or_a4_test"}}
            log.step("debug", None, "no crossbar layer failed (a host op or an A4 test did): see logs/ops.json and "
                     "the a4-tests step", {"a3": rep["a3"]}, time.time() - t)
    rep["steps"] = log.steps
    return _finish(rep, out, log)


def _finish(rep, out, log):
    if ST.root().is_dir() and any(ST.root().rglob("*.*")):   # what is stored now, in the download too (commit it to keep it for good)
        import shutil
        shutil.copytree(ST.root(), Path(out) / "agent_store", dirs_exist_ok=True)
    log.line("Agents in this run (details: logs/agents/AGENTS.md)"
             + (": NO AI model was called, llm = " + rep["llm"] if rep["llm"] in ("none", "mock") else ""))
    for n, a in rep["agents"].items():
        log.line(AP.line(n, a))
    AP.write(log.dir / "agents", rep["agents"], rep["llm"])
    rep["agents"] = {n: {k: (len(v) if isinstance(v, list) else v) for k, v in a.items()} for n, a in rep["agents"].items()}
    rep["logs"] = {"run_log": "logs/run_log.txt", "steps": "logs/steps/", "layers": "logs/layers/", "agents": "logs/agents/"}
    (Path(out) / "report.json").write_text(json.dumps(rep, indent=1, default=_j) + "\n", encoding="utf-8")
    log.line(f"FLOW {'EXACT' if rep['ok'] else 'NOT EXACT'}  [{EVIDENCE}]  -> {Path(out).as_posix()}/report.json "
             f"({round(time.time() - log.t0, 1)} s)")
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", nargs="?", default="yolo26n", help="a team model name (yolo26n) or an INT8 .tflite file")
    ap.add_argument("--mapping", help="the mapping file (default: the team's for this model; none: x2c writes one)")
    ap.add_argument("--image", help="input picture (default: the team's bus.jpg for YOLO, else a seeded random input)")
    ap.add_argument("--seed", type=int, default=0, help="seed of the random input when there is no picture")
    ap.add_argument("--layers", default="all", help="layers on the crossbars, e.g. all, 1, 1-10,20 (the rest: exact integers)")
    ap.add_argument("--x2", choices=["auto", "bit", "fast"], default="auto", help="crossbar model: bit-level or the equivalent fast one")
    ap.add_argument("--llm", choices=["none", "mock", "groq", "openrouter"], default="none",
                    help="the agents' model: none = code only; mock = free stand-ins; openrouter = each agent's own "
                         "model (USES YOUR API KEY, only when an agent runs)")
    ap.add_argument("--model-name", dest="llm_model", default=None, help="one OpenRouter model for every agent")
    ap.add_argument("--a4", dest="a4", action="store_true", default=None, help="run A4's mapping tests even with --llm none (stand-in plan)")
    ap.add_argument("--no-a4", dest="a4", action="store_false", help="skip A4's mapping tests")
    ap.add_argument("--hardware", action="store_true", help="also write the two files for the chip (needs the chip repo + OSS CAD Suite)")
    ap.add_argument("--team", action="store_true", help="the design team (A1-A4) also tries to make the stored circuits smaller (openrouter: paid)")
    ap.add_argument("--suggest", action="store_true", help="A1 compares its choices with the team's file (suggestions only)")
    ap.add_argument("--repair", type=int, default=0, help="on a failure: let the fix agent try (at most N checks; needs git)")
    ap.add_argument("--plant-bug", help="a planted X2 bug (x2c eval a4's list) in every crossbar layer: watch A3 name it")
    ap.add_argument("--demo-bug", help="a known code bug (x2c fix's list) in a throw-away copy: A3 + the fix agent repair it")
    ap.add_argument("--save-all", action="store_true", help="save every layer's input and output tensors (large for YOLO)")
    ap.add_argument("--out", help="output folder (default deploy/<model>/flow)")
    a = ap.parse_args(argv)
    keys = {"openrouter": "OPENROUTER_API_KEY", "groq": "GROQ_API_KEY"}
    if a.llm in keys and not os.environ.get(keys[a.llm]):
        sys.exit(f"--llm {a.llm}: {keys[a.llm]} is not set in this terminal")
    if a.demo_bug or (a.repair and a.llm != "none"):
        # the repair lane works on a throw-away copy of the code; the flow runs first only when no demo bug is planted
        if not a.demo_bug:
            rep = flow(a.model, a.mapping, a.image, a.seed, a.layers, a.x2, a.llm, a.llm_model, a.a4, a.suggest,
                       a.plant_bug, a.save_all, a.out, a.hardware, a.team)
            if rep["ok"]:
                return 0
            if a.plant_bug:
                print("repair skipped: the failure is a planted bug (--plant-bug), not a code bug the fix agent could fix")
                return 1
        return repair(a)
    rep = flow(a.model, a.mapping, a.image, a.seed, a.layers, a.x2, a.llm, a.llm_model, a.a4, a.suggest, a.plant_bug,
               a.save_all, a.out, a.hardware, a.team)
    return 0 if rep["ok"] else 1


def repair(a):
    """The fix agent (agents/repair.py) on a throw-away git worktree; its check = this flow, run again there."""
    import x2c.agents.repair as fa
    name = Path(a.model).stem
    mapping = str(Path(a.mapping).resolve()) if a.mapping else None
    model = str(Path(a.model).resolve()) if str(a.model).endswith(".tflite") else a.model
    cmd = ["flow", model, "--layers", a.layers, "--x2", a.x2, "--llm", "mock" if a.llm == "none" else a.llm, "--no-a4",
           "--out", "{out}"] + (["--mapping", mapping] if mapping else []) + (["--image", str(Path(a.image).resolve())] if a.image else [])
    if a.llm == "openrouter":
        from x2c.agents.llm import OpenRouter
        llm = OpenRouter(model=a.llm_model, agent="A3")
    elif a.llm == "groq":
        from x2c.agents.llm import GroqLLM
        llm = GroqLLM(model=a.llm_model)
    else:
        llm = fa.MockFixLLM()
    if a.demo_bug:
        os.environ["X2C_PLANTED_BUG"] = a.demo_bug
    rec = fa.fix(f"flow-{name}", llm, demo_bug=a.demo_bug, push=False, max_checks=max(1, a.repair or 2),
                 check_cmd=cmd)
    out = Path(a.out or paths.ROOT / "deploy" / name / "flow")
    d = out / "logs" / "agents"
    d.mkdir(parents=True, exist_ok=True)
    (d / "fix_report.json").write_text(json.dumps(rec, indent=1, default=str) + "\n", encoding="utf-8")
    if rec.get("diff"):                   # the fix as a patch: review it, then `git apply logs/agents/fix.patch`
        (d / "fix.patch").write_text(rec["diff"] + "\n", encoding="utf-8")
    with (d / "AGENTS.md").open("a", encoding="utf-8") as f:
        f.write(f"\n## fix agent (repair)\n\nUSED: a check failed and repair was on. Result: **{rec.get('status')}**. "
                "Every step: `fix_report.json`" + ("; the change: `fix.patch` (not merged)" if rec.get("diff") else "") + "\n")
    print(f"REPAIR: {rec.get('status')}  (logs/agents/fix_report.json)"
          + (f"  branch {rec.get('branch')} (review it; nothing is merged by itself)" if str(rec.get("status", "")).startswith("fixed") else ""))
    return 0 if str(rec.get("status", "")).startswith("fixed") or rec.get("status") == "nothing_to_fix" else 1


if __name__ == "__main__":
    sys.exit(main())
