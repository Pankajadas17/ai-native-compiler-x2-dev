"""Benchmark LLMs on A1-A4. Production code is imported, never changed. Code (checkers, Yosys, golden models)
grades every task; a model's own claim is never evidence.

    uv run --all-extras python benchmarks/agent_benchmark.py --mock                  # free: checks the harness only
    uv run --all-extras python benchmarks/agent_benchmark.py --preflight             # free: keys, model IDs, cost estimate
    uv run --all-extras python benchmarks/agent_benchmark.py --approve-paid          # PAID hosted models
    uv run --all-extras python benchmarks/agent_benchmark.py --merge DIR DIR --out DIR
Local models run in Google Colab: see benchmarks/colab_local.py.
"""
import argparse, csv, hashlib, json, math, os, platform, shutil, subprocess, sys, time, traceback
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rtl_tasks
ROOT = HERE.parent
VERSION = "4"
MAX_STEPS = 8

A2_OPS = ["relu8", "add8_sat", "max8", "requant_i32_i8", "x2_acc_step", "alu8", "mac8", "fifo4x8"]
TB_OPS = ["add8_sat", "requant_i32_i8", "x2_acc_step", "mac8"]
EST_TOKENS = (8000, 3000)          # assumed average per task (input, output), only for the estimate
# A3 repair bugs: id -> (operator, correct text, buggy text)
BUGS = {
    "syntax": ("relu8", ": x;", ": x"),
    "width": ("add8_sat", "wire signed [8:0] s", "wire signed [7:0] s"),
    "signedness": ("max8", "input signed [7:0] a, input signed [7:0] b", "input [7:0] a, input [7:0] b"),
    "arithmetic": ("requant_i32_i8", " + 48'sd512", ""),
    "control": ("x2_acc_step", "neg ? acc_in -", "!neg ? acc_in -"),
    "shift": ("requant_i32_i8", "p >>> 10", "p >> 10"),
}
# A4 stimulus: operator -> planted bugs the model's own test inputs should expose
STIM = {
    "add8_sat": [("8'sd127 :", "8'sd126 :"), ("? -8'sd128", "? -8'sd127"), ("(s > 9'sd127)", "(s > 9'sd128)")],
    "requant_i32_i8": [("48'sd127)", "48'sd128)"), ("48'sd19", "48'sd18"), (" + 48'sd512", " + 48'sd511")],
    "x2_acc_step": [("{18'd0, count} << shift", "{18'd0, count} << shift[2:0]"),
                    ("{18'd0, count}", "{19'd0, count[12:0]}"), ("acc_in + $signed(v)", "acc_in + $signed(v[23:0])")],
}
# A1 reading the team's mapping file: task id -> (model in compiler/maestro.TEAM_MAPPING, layer index from 0)
MAP_LAYERS = {"yolo26n_l1": ("yolo26n", 0)}
# A1 tile arithmetic: (K outputs, C inputs, R, S, groups)
CALC = {"conv3x3": (16, 3, 3, 3, 1), "depthwise": (32, 32, 3, 3, 32), "pointwise": (64, 24, 1, 1, 1),
        "fc": (10, 784, 1, 1, 1)}


def tasks(mock):
    out = [("A1", f"calc:{k}") for k in CALC] + [("A1", f"map:{k}") for k in MAP_LAYERS]
    if (ROOT / "BMsemi_Model").is_dir():
        from x2c.frontend.bmsemi_models import all_workloads
        from x2c.frontend.sources import ReadOnlyRepo
        out += [("A1", f"plan:{w.id}") for w in all_workloads(ReadOnlyRepo())]
    out += [("A2", f"rtl:{o}") for o in A2_OPS]
    out += [("A2", f"gen:{o}") for o in A2_OPS]
    bugs = [*BUGS, *rtl_tasks.SEQ_BUGS]
    from x2c.commands.agents import a3_eval_cases
    have_team = (ROOT / "BMsemi_Model").is_dir()
    out += [("A3", f"{k}:{b}") for k in ("fix", "repair", "classify") for b in bugs]
    out += [("A3", f"diag:{c[0]}") for c in a3_eval_cases() if c[1] != "workload" or have_team]
    out += [("A4", "plan:x2")] + [("A4", f"stim:{o}") for o in STIM]
    out += [("A4", f"tb:{o}") for o in TB_OPS] + [("A4", f"sva:{o}") for o in STIM]
    return out


class Scripted:
    """Offline stand-in: makes the given tool calls once, then gives the given answer."""
    def __init__(self, calls=(), text=""):
        self.calls, self.text = list(calls), text

    def start(self, goal, schemas, system_prompt=None):
        from x2c.agents.llm import Action
        return Action(kind="tool_calls", calls=self.calls) if self.calls else Action(kind="final", text=self.text)

    def send_tool_results(self, results, force_final=False):
        from x2c.agents.llm import Action
        return Action(kind="final", text=self.text)


def ask(llm, system, question):
    """One question, no tools, parsed as a JSON object."""
    import x2c.agents.llm as h
    r = h.run(llm, system, question, tools={"schemas": [], "call": lambda n, a: {"error": "no tools"}}, max_steps=2)
    return h.parse_json_object(r["text"]) or {}


def run_task(agent, task, model, out):
    """Runs in its own process. Returns {passed, score, first_try, false_positive, detail}."""
    import x2c.agents.llm as h
    kind, name = task.split(":", 1)
    mock = model == "mock"
    bugs = {**BUGS, **rtl_tasks.SEQ_BUGS}
    events, usage = [], {"input": 0, "output": 0, "cost": 0.0, "errors": []}
    real_run, real_converse = h.run, h.converse

    def run(llm, system, question, *, tools, **kw):
        def call(n, a, inner=tools["call"]):
            res = inner(n, a)
            events.append({"tool": n, "arguments": a, "result": res})
            return res
        events.append({"system": system, "task": question})
        r = real_run(llm, system, question, tools={**tools, "call": call}, **kw)
        events.append({"reply": r.get("text"), "stopped": r.get("stopped"), "llm_error": r.get("llm_error")})
        if r.get("llm_error"):
            usage["errors"].append(r["llm_error"])
        return r

    def converse(*a, **kw):
        r = real_converse(*a, **kw)
        for k in ("input", "output"):
            usage[k] += r["tokens"][k]
        usage["cost"] += r["cost_usd"]
        return r
    h.run, h.converse = run, converse
    spec = {} if mock else json.loads(os.environ["BENCH_SPEC"])
    if not mock:
        import agents, openai
        openai.AsyncOpenAI = partial(openai.AsyncOpenAI, timeout=spec["request_timeout"])
        price = spec["price"]
        h.estimate_usd = lambda m, i, o: (i * price[0] + o * price[1]) / 1e6
        if spec["provider"] != "openrouter":
            h.provider_routing = lambda m=None: {}           # an OpenRouter-only request field
        # the production client reads this variable; here it carries the chosen provider's key to its base_url
        os.environ["OPENROUTER_API_KEY"] = os.environ.get(spec["key_env"] or "", "") or "local"

    def llm(stand_in):
        if mock:
            return stand_in()
        return h.OpenRouter(model=spec["id"], groq_fallback=False, base_url=spec["base_url"],   # the pipeline's output limit
                            max_usd=float(os.environ["BENCH_TASK_USD"]))

    def answer(stand_in_text, system, question):
        r = h.run(llm(lambda: Scripted(text=stand_in_text)), system, question,
                  tools={"schemas": [], "call": lambda n, a: {"error": "no tools"}}, max_steps=2)
        return r["text"] or ""

    work = f"reports/bench/{os.getpid()}"            # the debug tools only accept paths under reports/
    Path(work).mkdir(parents=True, exist_ok=True)
    res = {"passed": False, "score": 0.0, "first_try": None, "false_positive": False, "detail": {}}
    try:
        if agent == "A1" and kind == "calc":
            from x2c.compiler.partition import load_hardware
            from x2c.compiler.x2 import cells_per_weight, layer_shape
            hw = load_hardware()
            K, C, R, S, g = CALC[name]
            rows, cols = hw["x2"]["rows"], hw["x2"]["cols"]
            gg, taps, outs = layer_shape({"K": K, "C": C, "R": R, "S": S, "groups": g})
            ocols = outs * cells_per_weight(hw)
            truth = {"rows_per_group": taps, "cols_per_group": ocols,
                     "tiles": gg * math.ceil(taps / rows) * math.ceil(ocols / cols)}
            w = hw["weights"]
            q = (f"Layer: K={K} output channels, C={C} input channels, kernel {R}x{S}, groups={g}. Crossbar {rows}x{cols}, "
                 f"{hw['x2']['cell_bits']}-bit cells; weights have {w['magnitude_bits']} magnitude bits and separate "
                 f"positive/negative banks (sign factor {w['sign_factor']}): cells per weight = sign factor x ceil(magnitude "
                 f"bits / cell bits). Each group is its own matrix: rows = inputs seen by one output, "
                 "columns = cells for all outputs of the group. No packing of groups into one crossbar. Reply with ONLY "
                 'JSON {"rows_per_group": int, "cols_per_group": int, "tiles": int}.')
            got = ask(llm(lambda: Scripted(text=json.dumps(truth))), "You do exact hardware mapping arithmetic.", q)
            res.update(score=sum(got.get(k) == v for k, v in truth.items()) / 3, detail={"truth": truth, "got": got})
            res["passed"] = res["first_try"] = res["score"] == 1.0
        elif agent == "A1" and kind == "map":
            import re as _re
            from x2c.compiler import maestro
            from x2c.compiler.partition import load_hardware
            from x2c.compiler.x2 import cells_per_weight
            hw = load_hardware()
            model, idx = MAP_LAYERS[name]
            path = maestro.TEAM_MAPPING[model]
            L = maestro.load(path)["layers"][idx]
            block = [m.group(0) for m in _re.finditer(r"    Layer\s+(\S+)\s*\{.*?\n    \}", path.read_text(), _re.S)][idx]
            rows, cols, cpw = hw["x2"]["rows"], hw["x2"]["cols"], cells_per_weight(hw)
            per_pe = maestro.crossbars_per_pe(L, rows, cols, cpw)
            truth = {"filters_per_pe": L["filters_per_pe"], "input_rows_per_pe": L["row_fold"],
                     "pes_at_once": maestro.pes_at_once(L), "crossbars_per_pe": per_pe,
                     "crossbars_total": maestro.pes_at_once(L) * per_pe,
                     "output_positions": math.ceil(L["Y"] / L["stride"]) * math.ceil(L["X"] / L["stride"])}
            w = hw["weights"]
            q = (f"Layer {idx + 1} of {model}, as the team's mapping file (MAESTRO style) gives it:\n\n{block}\n\n"
                 f"Hardware: X2 crossbars of {rows} x {cols} cells, {hw['x2']['cell_bits']}-bit cells; weights have "
                 f"{w['magnitude_bits']} magnitude bits and separate positive/negative banks (sign factor "
                 f"{w['sign_factor']}), so cells per weight = sign factor x ceil(magnitude bits / cell bits). One PE holds "
                 "the filters of the SpatialMap(n,n) K line; its input rows are the file's row fold; a PE needs "
                 "ceil(input rows / crossbar rows) x ceil(filters x cells per weight / crossbar columns) crossbars. PEs at "
                 "once = ceil(K / filters per PE) x the Cluster(n,P) size (1 when there is none). Output positions = "
                 "ceil(Y / stride) x ceil(X / stride). Reply with ONLY JSON {" + ", ".join(f'"{k}": int' for k in truth) + "}.")
            got = ask(llm(lambda: Scripted(text=json.dumps(truth))), "You do exact hardware mapping arithmetic.", q)
            res.update(score=sum(got.get(k) == v for k, v in truth.items()) / len(truth), detail={"truth": truth, "got": got})
            res["passed"] = res["first_try"] = res["score"] == 1.0
        elif agent == "A1":
            from x2c.agents.mapping_agent import run_mapping_agent
            from x2c.commands.agents import build_ir
            from x2c.compiler.partition import load_hardware
            from x2c.frontend.bmsemi_models import all_workloads
            from x2c.frontend.sources import ReadOnlyRepo
            repo = ReadOnlyRepo()
            wl = {w.id: w for w in all_workloads(repo)}[name]
            from x2c.commands.agents import a1_verdict
            r = run_mapping_agent(llm(h.MockMappingLLM), build_ir(repo, wl), load_hardware(),   # the pipeline's settings
                                  log_path=f"{work}/a1.jsonl")
            legal = bool(r["llm_plan_legal"])
            verdict = a1_verdict(r)                    # as x2c eval a1: beats / matches / slower than code's best schedule
            fast = verdict in ("beats code", "matches code")
            res.update(passed=legal and fast, score=(legal + fast) / 2, first_try=legal and fast and not r.get("end_of_turn_sendbacks"),
                       detail={"plan_legal": legal, "schedule": verdict, "final_source": r["final_source"],
                               "errors": r["llm_errors"][:5]})
        elif agent == "A2" and kind == "gen":
            from x2c.agents.rtl_agent import describe
            ref = rtl_tasks.reference_of(name)
            code = rtl_tasks.verilog_of(answer(ref, "You write synthesizable Verilog.",
                                               f"Specification: {json.dumps(describe(name), default=str)}\nReply with ONLY "
                                               "the complete module in one ```verilog block."))
            g = rtl_tasks.grade_rtl(name, code)
            events.append({"graded_code": code, "checker_verdict": g["check"]})
            ok = g["sim"] and g["formal"] is not False
            res.update(passed=ok, score=float(ok), first_try=ok, compile=g["compile"], sim=g["sim"], formal=g["formal"],
                       detail={"errors": g["errors"]})
        elif agent == "A3" and kind in ("repair", "classify"):
            from x2c.agents.rtl_agent import describe
            op, good, bad = bugs[name]
            ref = rtl_tasks.reference_of(op)
            assert good in ref, "bug does not apply to the reference"
            buggy = ref.replace(good, bad, 1)
            assert not rtl_tasks.grade_rtl(op, buggy)["sim"], "planted bug is not detected by the checker"
            context = f"Specification: {json.dumps(describe(op), default=str)}\nThis module has one bug:\n{buggy}\n"
            if kind == "repair":
                code = rtl_tasks.verilog_of(answer(ref, "You debug synthesizable Verilog.",
                                                   context + "Reply with ONLY the corrected module in one ```verilog block."))
                g = rtl_tasks.grade_rtl(op, code)
                events.append({"graded_code": code, "checker_verdict": g["check"]})
                ok = g["sim"] and g["formal"] is not False
                res.update(passed=ok, score=float(ok), first_try=ok, compile=g["compile"], sim=g["sim"],
                           formal=g["formal"], detail={"errors": g["errors"]})
            else:
                truth = rtl_tasks.BUG_CLASS[name]
                got = h.parse_json_object(rtl_tasks.strip_think(answer(
                    json.dumps({"bug_class": truth}), "You debug synthesizable Verilog.",
                    context + "Which kind of bug is it? syntax = the module does not compile; width = a signal has the "
                    "wrong number of bits; signedness = a port or signal is declared unsigned where it must be signed (or "
                    "the reverse); arithmetic = a wrong or missing term or constant in a calculation; control = a wrong "
                    "condition or branch; shift = a wrong shift operator or shift amount. "
                    'Reply with ONLY JSON {"bug_class": one of "syntax", "width", '
                    '"signedness", "arithmetic", "control", "shift"}.'))) or {}
                ok = got.get("bug_class") == truth
                res.update(passed=ok, score=float(ok), first_try=ok, detail={"truth": truth, "got": got})
        elif agent == "A4" and kind == "tb":
            from x2c.agents.rtl_agent import describe
            mutants = STIM.get(name) or rtl_tasks.TB_EXTRA[name]
            example = "module tb; initial begin $finish; end endmodule"
            q = (f"Specification of the design under test: {json.dumps(describe(name), default=str)}\nWrite a self-checking "
                 "Verilog testbench, module name tb, that instantiates the design by its top module name. Compute expected "
                 "values from the specification. On any mismatch print TEST_FAIL. After all checks, if there was no "
                 "mismatch, print TEST_PASS, then call $finish. Do not include the design. Use no file or system tasks "
                 "except $display, $finish, $random, $signed, $unsigned, $time. Reply with ONE ```verilog block.")
            tb = rtl_tasks.verilog_of(answer(example, "You verify Verilog designs.", q))
            g = rtl_tasks.grade_tb(tb, name, mutants)
            events.append({"graded_code": tb, "grader_result": g})
            res.update(score=g["score"], passed=g["score"] == 1.0, first_try=g["score"] == 1.0, compile=g["compile"],
                       sim=g["sim"], false_positive=g.get("false_positive", False), detail={"errors": g["errors"]})
        elif agent == "A4" and kind == "sva":
            from x2c.agents.rtl_agent import describe
            stand_in = {"add8_sat": "assert (y <= 8'sd127);", "requant_i32_i8": "assert (y <= 8'sd127);",
                        "x2_acc_step": "assert (count != 0 || acc_out == acc_in);"}[name]
            q = (f"Specification: {json.dumps(describe(name), default=str)}\nWrite SystemVerilog IMMEDIATE assertions "
                 "(assert (expression);) that are true for every correct implementation and fail for buggy ones. They are "
                 "placed inside `always @*` where every port name is a signal. Helper variables cannot be declared. Reply "
                 "with ONLY the assert statements in one ```verilog block.")
            sva = answer(stand_in, "You write hardware assertions.", q)
            g = rtl_tasks.grade_sva(sva, name, STIM[name])
            events.append({"graded_code": sva, "grader_result": g})
            res.update(score=g["score"], passed=g["score"] == 1.0, first_try=g["score"] == 1.0, compile=g["compile"],
                       formal=g["formal"], false_positive=g.get("false_positive", False), detail={"errors": g["errors"]})
        elif agent == "A2":
            from x2c.agents.rtl_agent import MockRTLLLM, run_rtl_agent
            r = run_rtl_agent(llm(lambda: MockRTLLLM(name)), name, out_dir=f"{work}/rtl",      # the pipeline's settings
                              log_path=f"{work}/a2.jsonl", failed_dir=f"{work}/failed")
            proof = (r.get("same_as_hand_written") or {}).get("result")
            res.update(passed=r["verified"], score=float(r["verified"]), first_try=r["verified"] and r["attempts"] == 1,
                       sim=r["verified"], compile=r["verified"] or r["last_stage"] == "function",
                       formal=None if name in ("alu8", "mac8", "fifo4x8") else proof == "proved",
                       detail={k: r[k] for k in ("attempts", "draft_tests", "last_stage", "last_errors")})
        elif agent == "A3" and kind == "fix":
            from x2c.agents import rtl_agent as ra
            from x2c.agents.rtl_agent import _Session, end_check, reference, suite_of, check
            op, good, bad = bugs[name]
            assert good in reference(op), "bug does not apply to the reference"
            buggy = reference(op).replace(good, bad, 1)
            assert check(op, buggy)["status"] != "pass", "planted bug is not detected by the checker"
            s = _Session(op)
            q = (f"This Verilog for operator '{op}' is wrong. Call get_spec, find the bug, and submit a corrected "
                 f"module with submit_verilog.\n\n{buggy}")
            system = ra.BENCH_PROMPT if suite_of(op) == "bench" else ra.RTL_PROMPT
            h.run(llm(lambda: Scripted([("submit_verilog", {"verilog": reference(op)})])), system, q,
                  max_steps=MAX_STEPS, max_model_calls=MAX_STEPS + 4, max_continues=ra.MAX_SUBMISSIONS - 1,
                  end_check=lambda reply, used: end_check(s, used),
                  tools={"schemas": ra.RTL_TOOL_SCHEMAS, "call": s.call})
            ok = s.best_pass is not None
            res.update(passed=ok, score=float(ok), first_try=ok and s.attempts == 1, sim=ok, detail={"attempts": s.attempts})
        elif agent == "A3":
            import x2c.verification.agent_tools as tools
            import x2c.verification.debug as dbg
            import x2c.verification.x2_checks as faults
            from x2c.agents.debug import run_debug_agent
            from x2c.commands.agents import a3_eval_cases
            _, case_kind, fault, truth = {c[0]: c for c in a3_eval_cases()}[name]     # the cases of x2c eval a3
            path = f"{work}/case.json"                  # neutral name: no hint about the bug
            try:
                if case_kind == "matmul":
                    tools.set_x2_backend(fault)
                    tools.run_suite(report_path=path)
                elif case_kind == "saved":              # a real failure, as its report was saved
                    Path(path).write_text(json.dumps(fault, default=str), encoding="utf-8")
                else:
                    faults.set_mapping_transform(fault)
                    tools.run_workloads(report_path=path)
            finally:
                tools.set_x2_backend(None)
                faults.set_mapping_transform(None)
            r = run_debug_agent(llm(h.MockDebugLLM), path, log_path=f"{work}/a3.jsonl")   # the pipeline's settings
            said = (r["diagnosis"] or {}).get("cause_id")     # the MODEL's answer, not the rules fallback
            res.update(passed=said == truth, score=float(said == truth),
                       false_positive=said not in (truth, "unknown", None),
                       first_try=said == truth and not r.get("end_of_turn_sendbacks"),
                       detail={"truth": truth, "model_said": said, "system_said": r["final_cause"],
                               "rules_alone": (r.get("rule_based_baseline") or ["unknown"])[0]})
        elif agent == "A4" and kind == "plan":
            import x2c.verification.agent_tools as tools
            import x2c.verification.x2_checks as faults
            from x2c.agents.verification_agent import plan_tests
            from x2c.commands.agents import a4_catalogue
            cat = a4_catalogue()                        # the 29 planted bugs of x2c eval a4
            specs = plan_tests(llm(h.MockPlannerLLM), log_path=f"{work}/a4.jsonl")["specs"]   # the pipeline's settings
            caught, false_fail = [], 0
            if specs:
                tools.reset_generated()
                false_fail = len(tools.run_generated_tests(specs, report_path=f"{work}/healthy.json")["failed"])
                for label, fn, _family in cat:
                    tools.reset_generated()
                    if tools.run_generated_tests(specs, report_path=f"{work}/f.json", x2_fn=fn)["failed"]:
                        caught.append(label)
            res.update(score=len(caught) / len(cat), passed=len(caught) == len(cat) and not false_fail,
                       false_positive=false_fail > 0,
                       detail={"specs": len(specs), "caught": f"{len(caught)}/{len(cat)}",
                               "missed": [c[0] for c in cat if c[0] not in caught], "failures_on_healthy": false_fail})
        else:
            from x2c.agents.rtl_agent import REFERENCE_VERILOG
            from x2c.verification.rtl import OPS, check_rtl, describe_op, try_vectors
            q = (f"Operator spec: {json.dumps(describe_op(name), default=str)}\nChoose at most 64 test inputs that would "
                 "expose likely bugs (boundaries, rounding, overflow, sign). Ports: " + ", ".join(OPS[name]["inputs"]) +
                 '. Reply with ONLY JSON {"inputs": [{port: integer or hex string}, ...]}; write hex as a quoted string, '
                 'e.g. "0x7FFFFFFF", and a negative value of a signed port with a minus sign ("-0x80000000"), not as its '
                 'bit pattern.')
            default = {"inputs": [{p: 1 for p in OPS[name]["inputs"]}]}
            got = ask(llm(lambda: Scripted(text=json.dumps(default))), "You write hardware verification stimulus.", q)
            caught = 0
            try:
                vec = try_vectors(name, got.get("inputs") or None) if got.get("inputs") else None
                if vec is not None:
                    for good, bad in STIM[name]:
                        ref = REFERENCE_VERILOG[name]
                        assert good in ref, f"bug does not apply: {good}"
                        caught += check_rtl(name, ref.replace(good, bad, 1), vectors=vec)["status"] != "pass"
            except (ValueError, TypeError, KeyError) as e:
                res["detail"]["invalid_inputs"] = str(e)[:200]
            res.update(score=caught / len(STIM[name]), passed=caught == len(STIM[name]))
            res["first_try"] = res["passed"]
            res["detail"]["caught"] = f"{caught}/{len(STIM[name])}"
        res["status"] = "llm_error" if usage["errors"] else "ok"
    except Exception as e:  # noqa: BLE001  (recorded: one broken task must not stop the run)
        api = getattr(e, "status_code", None)                 # the provider refused the request: not a harness bug
        res.update(status="llm_error" if api else "harness_error", detail={"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]})
    finally:
        text = json.dumps(events, indent=1, default=str)
        key = os.environ.get("OPENROUTER_API_KEY")
        (out / "raw_logs" / f"{slug(model, agent, task)}__r{os.environ.get('BENCH_REP', '0')}.json").write_text(text.replace(key, "***") if key else text)
        shutil.rmtree(work, ignore_errors=True)
    res.update(tokens_in=usage["input"], tokens_out=usage["output"], cost_usd=round(usage["cost"], 6),
               llm_errors=usage["errors"][:3])
    return res


RATE_LIMIT_WAITS = (30, 60, 120)    # run 15: qwen3-coder hit OpenRouter's 429 in its 3rd repeat and lost 62 tasks


def _rate_limited(r):
    return r.get("status") == "llm_error" and any("429" in str(e) or "rate limit" in str(e).lower()
                                                  for e in r.get("llm_errors") or [])


def _llm_settings():
    import x2c.agents.llm as llm_mod
    return {"temperature": llm_mod.TEMPERATURE,
            "max_output_tokens": {"default": llm_mod.DEFAULT_MAX_TOKENS, **llm_mod.MODEL_MAX_TOKENS}}


def slug(model, agent, task):
    return f"{model}__{agent}__{task}".replace("/", "-").replace(":", "-")


def one(model, agent, task, rep, out, timeout, spec=None, resume=False):
    """One task in a child process, with a hard time limit. resume: keep an earlier finished result."""
    path = out / "task_results" / f"{slug(model, agent, task)}__r{rep}.json"
    if resume and path.exists():
        old = json.loads(path.read_text())
        if old.get("status") == "ok":
            return old
    env = {k: v for k, v in os.environ.items() if k not in ("BM_LLM_FALLBACKS", "BM_LLM_MODEL", "GROQ_API_KEY")}
    env["BENCH_REP"] = str(rep)
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), str(ROOT)])      # ROOT: where BMsemi_Model is imported from
    if spec:
        env["BENCH_SPEC"] = json.dumps(spec)
    t0, started = time.time(), time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    try:
        p = subprocess.run([sys.executable, __file__, "--worker", model, agent, task, str(out)], cwd=ROOT, env=env,
                           capture_output=True, text=True, timeout=timeout)
        r = json.loads(p.stdout.strip().splitlines()[-1])
    except subprocess.TimeoutExpired:
        r = {"status": "timeout", "detail": {"limit_s": timeout}}
    except Exception as e:  # noqa: BLE001
        r = {"status": "harness_error", "detail": {"error": str(e), "stderr": p.stderr[-1500:]}}
    r = {"model": model, "agent": agent, "task": task, "repeat": rep, "seconds": round(time.time() - t0, 1),
         "started_at": started, "provider": (spec or {}).get("provider", "mock"), "model_id": (spec or {}).get("id", "mock"),
         "environment": ENVIRONMENT, "compile": None, "sim": None, "formal": None,
         "passed": False, "score": 0.0, "first_try": False, "false_positive": False, "cost_usd": 0.0,
         "tokens_in": 0, "tokens_out": 0, **r}
    path.write_text(json.dumps(r, indent=1, default=str))
    print(f"{model:36} {agent} {task:28} {r['status']:13} score {r['score']:.2f}  {r['seconds']}s  ${r['cost_usd']:.4f}", flush=True)
    return r


ENVIRONMENT = os.environ.get("BENCH_ENV") or ("github-actions" if os.environ.get("GITHUB_ACTIONS") else "local")


def resolve(key, cfg, provider_override):
    """Model config (models.json) + provider config (providers.json) -> what one request needs."""
    m = cfg[key]
    provider = provider_override.get(key, m["default_provider"])
    p = json.loads((HERE / "providers.json").read_text())[provider]
    return {"provider": provider, "id": m["providers"][provider]["id"], "price": m["providers"][provider]["price"],
            "base_url": os.environ.get(p.get("base_url_env") or "") or p["base_url"], "key_env": p["key_env"],
            "request_timeout": 600 if provider == "local" else 120}


def preflight(specs):
    """Keys, model IDs and quota, without any model call. Returns {model: {ok, why, ...}}."""
    import urllib.request

    def get(url, key):
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}", "User-Agent": "x2c-benchmark"})
        with urllib.request.urlopen(req, timeout=30) as f:
            return json.load(f)
    out = {}
    for m, s in specs.items():
        r = {"ok": False, "provider": s["provider"], "id": s["id"]}
        key = os.environ.get(s["key_env"] or "", "")
        try:
            if s["key_env"] and not key:
                r["why"] = f"{s['key_env']} is not set"
            else:
                if s["provider"] == "openrouter":          # /models needs no key, so check the key itself too
                    d = get(s["base_url"] + "/key", key)["data"]
                    r["key_limit_remaining_usd"] = d.get("limit_remaining")
                ids = [x["id"] for x in get(s["base_url"] + "/models", key or "local")["data"]]
                r["ok"] = s["provider"] == "local" or s["id"] in ids
                r["why"] = "listed (inference not tried)" if r["ok"] else "model ID not in the provider's list"
        except Exception as e:  # noqa: BLE001
            r["why"] = f"{type(e).__name__}: {str(e)[:150]}"
        out[m] = r
    return out


def estimate(specs, n_tasks, per_task_cap):
    return {m: round(min(per_task_cap, (EST_TOKENS[0] * s["price"][0] + EST_TOKENS[1] * s["price"][1]) / 1e6) * n_tasks, 2)
            for m, s in specs.items()}


def fingerprint(task_list):
    """Runs are comparable only with the same tasks, settings, harness and agent/checker code."""
    import x2c.agents.llm as llm_mod                 # the pipeline's model settings are part of what is compared
    h = hashlib.sha256(json.dumps([VERSION, MAX_STEPS, llm_mod.TEMPERATURE, llm_mod.DEFAULT_MAX_TOKENS,
                                   llm_mod.MODEL_MAX_TOKENS, sorted(task_list)]).encode())
    files = [HERE / "agent_benchmark.py", HERE / "rtl_tasks.py", *sorted((ROOT / "src" / "x2c").rglob("*.py"))]
    for f in files:
        h.update(f.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def rate(rows, key):
    v = [bool(x[key]) for x in rows if x.get(key) is not None]
    return round(sum(v) / len(v), 3) if v else None


def report(rows, models, out, blocked, expected=None):
    """expected: {agent: number of task runs each model must have}. A model with less is INCOMPLETE and not ranked."""
    expected = expected or {}
    metrics = []
    for m in models:
        for agent in ("A1", "A2", "A3", "A4"):
            r = [x for x in rows if x["model"] == m and x["agent"] == agent]
            if not r:
                continue
            n = max(len(r), expected.get(agent, 0))
            done = sum(x["status"] == "ok" for x in r)
            metrics.append({"agent": agent, "model": m, "model_id": r[0].get("model_id"), "provider": r[0].get("provider"),
                            "environment": r[0].get("environment"), "status": "COMPLETE" if done == n else "INCOMPLETE",
                            "tasks": n, "completed": done, "passed": sum(x["passed"] for x in r),
                            "failed": n - sum(x["passed"] for x in r), "score": round(sum(x["score"] for x in r) / n, 3),
                            "compile_rate": rate(r, "compile"), "sim_rate": rate(r, "sim"), "formal_rate": rate(r, "formal"),
                            "first_try_rate": round(sum(bool(x["first_try"]) for x in r) / n, 3),
                            "false_positives": sum(x["false_positive"] for x in r),
                            "timeouts": sum(x["status"] == "timeout" for x in r),
                            "mean_seconds": round(sum(x["seconds"] for x in r) / len(r), 1),
                            "tokens_in": sum(x["tokens_in"] for x in r), "tokens_out": sum(x["tokens_out"] for x in r),
                            "cost_usd": round(sum(x["cost_usd"] for x in r), 4)})
    overall = []
    for m in models:
        r = [x for x in metrics if x["model"] == m]
        if len(r) == 4:
            overall.append({"model": m, "status": "COMPLETE" if all(x["status"] == "COMPLETE" for x in r) else "INCOMPLETE",
                            "score": round(sum(x["score"] for x in r) / 4, 3), "cost_usd": round(sum(x["cost_usd"] for x in r), 4)})
    (out / "metrics.json").write_text(json.dumps({"by_agent": metrics, "overall": overall, "blocked": blocked}, indent=1))
    (out / "results.json").write_text(json.dumps(rows, indent=1, default=str))
    if metrics:
        with open(out / "results.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(metrics[0]))
            w.writeheader(); w.writerows(metrics)
    pct = lambda v: "-" if v is None else f"{v:.0%}"
    md = ["# Agent model benchmark", "", "Graded by code. Simulation and Yosys only, not silicon.", ""]
    if "mock" in models:
        md += ["**MOCK RUN: tests the harness only. These are not model results.**", ""]
    dec = decide(rows, models, expected)
    (out / "decision.json").write_text(json.dumps(dec, indent=1) + "\n")
    md += decision_md(dec)
    for agent in ("A1", "A2", "A3", "A4"):
        rank = sorted((x for x in metrics if x["agent"] == agent),
                      key=lambda x: (-x["score"], x["status"] != "COMPLETE", -x["first_try_rate"], x["false_positives"],
                                     x["cost_usd"], x["mean_seconds"]))
        if not rank:
            continue
        md += [f"## {agent}", "", "| Model | Provider | Status | Score | Passed | Compile | Sim | Formal | False pos. | Mean s | Cost $ |",
               "|---|---|---|---|---|---|---|---|---|---|---|"]
        md += [f"| {x['model']} | {x['provider']} | {x['status']} | {x['score']:.0%} | {x['passed']}/{x['tasks']} | "
               f"{pct(x['compile_rate'])} | {pct(x['sim_rate'])} | {pct(x['formal_rate'])} | {x['false_positives']} | "
               f"{x['mean_seconds']} | {x['cost_usd']} |" for x in rank]
        full = [x for x in rank if x["status"] == "COMPLETE"]
        md += ["", (f"Top: **{full[0]['model']}**" + (f", then {full[1]['model']}" if len(full) > 1 else "")
                    if full else "No model completed every task: no winner."), ""]
    if overall:
        md += ["## Overall (mean of A1-A4)", "", "| Model | Status | Score | Cost $ |", "|---|---|---|---|"]
        md += [f"| {x['model']} | {x['status']} | {x['score']:.0%} | {x['cost_usd']} |"
               for x in sorted(overall, key=lambda x: (-x["score"], x["status"] != "COMPLETE"))]
        md += [""]
    reasons = [f"- {x['model']} {x['agent']} {x['task']}: {x['status']}" for x in rows if x["status"] != "ok"]
    untested = [m for m in models if m not in {x["model"] for x in rows} and m not in blocked]
    if blocked or untested:
        md += ["## Blocked or untested", ""] + [f"- {k}: BLOCKED, {v}" for k, v in blocked.items()] \
              + [f"- {m}: UNTESTED" for m in untested] + [""]
    if reasons:
        md += ["## Tasks that did not finish", "", *reasons[:60], ""]
    md += ["Small task set: a gap of one or two tasks is not a real difference. Repeat before switching models."]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    failure_logs(rows, out)


# What each agent does in the pipeline: these tasks decide the model (the others are supporting evidence)
PIPELINE_TASKS = {"A1": "plan:", "A2": "rtl:", "A3": "diag:", "A4": "plan:"}
DECISION_RULE = ("Per agent, only its pipeline tasks decide (A1 plan: = x2c eval a1, A2 rtl: = the RTL agent with its "
                 "tools, A3 diag: = the cases of x2c eval a3, A4 plan: = the 29 planted bugs of x2c eval a4). A model is "
                 "out if a pipeline task crashed, timed out or was not run in any repeat. Score per repeat = mean of its "
                 "pipeline tasks; the model with the highest mean over the repeats wins. A model whose mean is within the "
                 "leader's run-to-run spread (its max - min over the repeats) ties with it; the cheapest of the tied "
                 "models per run wins. Fewer than 3 repeats: marked PRELIMINARY.")


def decide(rows, models, expected=None):
    """The model per agent by DECISION_RULE, with every number it used. Written to decision.json."""
    out = {"rule": DECISION_RULE, "agents": {}}
    for agent, prefix in PIPELINE_TASKS.items():
        cands = []
        for m in models:
            r = [x for x in rows if x["model"] == m and x["agent"] == agent and x["task"].startswith(prefix)]
            if not r:
                continue
            reps = sorted({x.get("repeat", 0) for x in r})
            tasks_ = sorted({x["task"] for x in r})
            per_rep = []
            for k in reps:
                rr = [x for x in r if x.get("repeat", 0) == k]
                per_rep.append(round(sum(x["score"] for x in rr) / len(tasks_), 4))   # a missing task counts as 0
            bad = sorted({f"{x['task']} (repeat {x.get('repeat', 0)}): {x['status']}" for x in r if x["status"] != "ok"})
            missing = len(tasks_) * len(reps) - len(r)
            all_ = [x for x in rows if x["model"] == m and x["agent"] == agent]
            cost = sum(x["cost_usd"] for x in all_) / max(1, len(reps))
            pcost = sum(x["cost_usd"] for x in r) / max(1, len(reps))
            cands.append({"model": m, "model_id": r[0].get("model_id"), "repeats": len(reps), "tasks": len(tasks_),
                          "score_per_repeat": per_rep, "mean": round(sum(per_rep) / len(per_rep), 4),
                          "spread": round(max(per_rep) - min(per_rep), 4),
                          "pipeline_cost_per_run_usd": round(pcost, 4), "agent_cost_per_run_usd": round(cost, 4),
                          "out": (bad[:5] + ([f"{missing} task runs missing"] if missing > 0 else [])) or None,
                          "supporting_score": _support(rows, m, agent, prefix)})
        ok = [c for c in cands if not c["out"]]
        res = {"pipeline_tasks": prefix.rstrip(":"), "candidates": sorted(cands, key=lambda c: -c["mean"])}
        if not ok:
            res.update(chosen=None, why="no model completed every pipeline task without a crash or timeout")
        else:
            lead = max(ok, key=lambda c: c["mean"])
            tie = [c for c in ok if lead["mean"] - c["mean"] <= lead["spread"]]     # within the leader's own noise
            pick = min(tie, key=lambda c: (c["pipeline_cost_per_run_usd"], -c["mean"]))
            others = [c["model"] for c in tie if c is not pick]
            why = (f"highest mean {pick['mean']:.0%}" if pick is lead and not others else
                   f"tied with {', '.join(others)} within the run-to-run spread; cheapest per run "
                   f"(${pick['pipeline_cost_per_run_usd']:.4f})" if others else f"highest mean {pick['mean']:.0%}")
            res.update(chosen=pick["model"], chosen_id=pick["model_id"], why=why,
                       preliminary=min(c["repeats"] for c in ok) < 3)
        out["agents"][agent] = res
    return out


def _support(rows, m, agent, prefix):
    r = [x for x in rows if x["model"] == m and x["agent"] == agent and not x["task"].startswith(prefix)]
    return round(sum(x["score"] for x in r) / len(r), 4) if r else None


def decision_md(dec):
    md = ["## Choice per agent", "", dec["rule"], "",
          "| Agent | Chosen | Why | Candidates: mean of pipeline tasks [per repeat] · cost per run · supporting tasks |",
          "|---|---|---|---|"]
    for agent, d in dec["agents"].items():
        if not d["candidates"]:
            continue
        cands = "<br>".join(f"{c['model']}: {c['mean']:.0%} {c['score_per_repeat']} · ${c['pipeline_cost_per_run_usd']:.4f}"
                            f" · {'-' if c['supporting_score'] is None else format(c['supporting_score'], '.0%')}"
                            + (f" · OUT: {'; '.join(c['out'])}" if c["out"] else "") for c in d["candidates"])
        chosen = (f"**{d['chosen']}**" + (" (PRELIMINARY: fewer than 3 repeats)" if d.get("preliminary") else "")
                  if d.get("chosen") else "none")
        md.append(f"| {agent} ({d['pipeline_tasks']}) | {chosen} | {d['why']} | {cands} |")
    return md + [""]


def failure_logs(rows, out):
    """One readable log per task that did not pass: what was asked, what the model did, what the checker said."""
    import shutil as _sh
    d = out / "failures"
    _sh.rmtree(d, ignore_errors=True)
    bad = [x for x in rows if not x.get("passed") or x.get("status") != "ok"]
    if not bad:
        return
    d.mkdir(parents=True)
    index = ["# Tasks that did not pass", "", f"{len(bad)} of {len(rows)} task runs. One file per task run in this folder.", "",
             "| Model | Agent | Task | Repeat | Status | Score | Why | Log |", "|---|---|---|---|---|---|---|---|"]
    for x in sorted(bad, key=lambda x: (x["model"], x["agent"], x["task"], x.get("repeat", 0))):
        name = f"{slug(x['model'], x['agent'], x['task'])}__r{x.get('repeat', 0)}"
        raw = out / "raw_logs" / f"{name}.json"
        if not raw.exists():                                  # logs from before the repeat number was in the name
            raw = out / "raw_logs" / f"{slug(x['model'], x['agent'], x['task'])}.json"
        events = json.loads(raw.read_text()) if raw.exists() else []
        events += _recheck(x, events)
        why = _why(x)
        index.append(f"| {x['model']} | {x['agent']} | {x['task']} | {x.get('repeat', 0)} | {x['status']} | "
                     f"{x['score']:.2f} | {why[:120].replace('|', '/')} | [{name}.txt]({name}.txt) |")
        L = [f"MODEL   {x['model']} ({x.get('model_id')}, {x.get('provider')})", f"AGENT   {x['agent']}",
             f"TASK    {x['task']}   repeat {x.get('repeat', 0)}",
             f"RESULT  status={x['status']} passed={x['passed']} score={x['score']} compile={x.get('compile')} "
             f"sim={x.get('sim')} formal={x.get('formal')} false_positive={x.get('false_positive')}",
             f"TIME    {x.get('seconds')} s   COST ${x.get('cost_usd')}   tokens in/out {x.get('tokens_in')}/{x.get('tokens_out')}",
             f"WHY     {why}", "", "DETAIL (from the grader or the error)", json.dumps(x.get("detail"), indent=1, default=str)]
        if x.get("llm_errors"):
            L += ["", "LLM ERRORS", json.dumps(x["llm_errors"], indent=1, default=str)]
        if not events:
            L += ["", "(no model log was saved for this task: it timed out or crashed before writing one)"]
        for i, e in enumerate(events):
            L += ["", "=" * 100, f"STEP {i + 1}: " + ", ".join(e)]
            for k, v in e.items():
                if k == "checker_verdict" or (k == "result" and isinstance(v, dict) and "mismatches" in v):
                    L += _verdict(v)
                else:
                    L += [f"--- {k}", v if isinstance(v, str) else json.dumps(v, indent=1, default=str)]
        (d / f"{name}.txt").write_text("\n".join(L) + "\n")
    (d / "INDEX.md").write_text("\n".join(index) + "\n")


def _recheck(x, events):
    """Logs from before the verdict was saved: grade the model's last Verilog again (same checker), so the log has it."""
    kind, name = x["task"].split(":", 1)
    if (x["agent"], kind) not in (("A2", "gen"), ("A3", "repair")) or any("checker_verdict" in e for e in events):
        return []
    reply = next((e["reply"] for e in reversed(events) if e.get("reply")), None)
    if not reply:
        return []
    op = name if kind == "gen" else {**BUGS, **rtl_tasks.SEQ_BUGS}[name][0]
    try:
        code = rtl_tasks.verilog_of(reply)
        return [{"note": "verdict re-computed when this log was written (the run did not save it)",
                 "graded_code": code, "checker_verdict": rtl_tasks.grade_rtl(op, code)["check"]}]
    except Exception as e:  # noqa: BLE001  (a log must still be written)
        return [{"note": f"could not re-check: {type(e).__name__}: {e}"}]


def _why(x):
    det = x.get("detail") or {}
    if x["status"] != "ok":
        return f"{x['status']}: " + str(det.get("error") or det.get("limit_s") or det)[:300]
    for k in ("errors", "last_errors"):
        if det.get(k):
            return "; ".join(map(str, det[k]))[:300]
    if "truth" in det:
        return f"expected {det['truth']}, model said {det.get('got', det.get('model_said'))}"
    return json.dumps(det, default=str)[:300]


def _verdict(v):
    """Checker verdict as text: status, counts, and each wrong value with the inputs that led to it."""
    L = [f"--- CHECKER VERDICT: status={v.get('status')} stage={v.get('stage')}"]
    for k in ("errors", "wrong_per_output", "when_wrong", "how_to_read", "hints"):
        if v.get(k):
            L.append(f"{k}: {v[k] if isinstance(v[k], str) else json.dumps(v[k], default=str)}")
    mm = v.get("mismatches") or []
    if mm:
        L.append("wrong values (cycle/vector | output | expected | got | inputs | earlier cycles):")
        for m in mm:
            ins = m.get("inputs_this_cycle") or m.get("inputs") or {}
            ec = "; ".join("c{}:{}".format(c.get("cycle"), {k: c[k] for k in c if k != "cycle"}) for c in m.get("earlier_cycles", []))
            L.append(f"  {m.get('cycle', m.get('index', '-'))} | {m.get('output')} | {m.get('expected')} | {m.get('got')} | {ins} | {ec}")
    rest = {k: v[k] for k in v if k not in ("status", "stage", "errors", "wrong_per_output", "when_wrong", "how_to_read", "hints", "mismatches")}
    if rest:
        L.append("other fields: " + json.dumps(rest, default=str)[:3000])
    return L


def merge(dirs, out):
    """Combine runs (GitHub artifact folder, Colab folders) only when their fingerprints match."""
    out.mkdir(parents=True, exist_ok=True)
    rows, blocked, models, prints, expected, seen = [], {}, [], {}, {}, set()
    for d in map(Path, dirs):
        if (d / "blocked.json").exists():
            blocked.update(json.loads((d / "blocked.json").read_text()))
        if not (d / "run_config.json").exists():
            continue
        cfg = json.loads((d / "run_config.json").read_text())
        if "mock" in cfg["models"]:
            sys.exit(f"{d} is a mock run: mock results are never merged")
        prints[str(d)] = cfg["fingerprint"]
        expected = cfg["expected"]
        models += [m for m in cfg["models"] if m not in models]
        for f in sorted((d / "task_results").glob("*.json")):
            r = json.loads(f.read_text())
            key = (r["model"], r["agent"], r["task"], r["repeat"])
            if key in seen:
                sys.exit(f"the same result is in two folders: {key}")
            seen.add(key)
            rows.append(r)
        if (d / "raw_logs").is_dir() and d.resolve() != out.resolve():        # the failure logs need them
            (out / "raw_logs").mkdir(exist_ok=True)
            for f in (d / "raw_logs").glob("*.json"):
                shutil.copy2(f, out / "raw_logs" / f.name)
    if len(set(prints.values())) > 1:
        sys.exit(f"not comparable (different code, tasks or settings): {prints}")
    models += [m for m in blocked if m not in models]
    report(rows, models, out, blocked, expected)
    print((out / "summary.md").read_text())
    return 0


def version(cmd):
    exe = shutil.which(cmd)
    return (subprocess.run([exe, "-V"], capture_output=True, text=True).stdout.strip().splitlines() or ["?"])[0] if exe else "not found"


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        _, _, model, agent, task, out = sys.argv
        real, sys.stdout = sys.stdout, sys.stderr
        r = run_task(agent, task, model, Path(out))
        print(json.dumps(r, default=str), file=real)
        return 0
    cfg = {k: v for k, v in json.loads((HERE / "models.json").read_text()).items() if not k.startswith("_")}
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--preflight", action="store_true", help="check keys and model IDs, print the cost estimate, stop")
    ap.add_argument("--approve-paid", action="store_true", help="required before any paid model call")
    ap.add_argument("--models", default="", help="comma separated keys of models.json; default: all hosted")
    ap.add_argument("--provider", default="", help="override, e.g. gpt-oss-120b=groq,qwen3-coder-30b=openrouter")
    ap.add_argument("--agents", default="A1,A2,A3,A4")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--max-usd", type=float, default=3.0)
    ap.add_argument("--max-usd-per-model", type=float, default=None,
                    help="default: max-usd (the models share the run's cap)")
    ap.add_argument("--max-usd-per-task", type=float, default=0.15)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--merge", nargs="+", default=None)
    ap.add_argument("--out", default="bench_results")
    a = ap.parse_args()
    out = (ROOT / a.out).resolve()
    if a.merge:
        return merge(a.merge, out)
    sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
    a.max_usd = min(a.max_usd, 3.0)                                  # the hard cap
    models = ["mock"] if a.mock else ([m.strip() for m in a.models.split(",") if m.strip()]
                                      or [k for k, v in cfg.items() if v["group"] == "hosted"])
    if not a.mock and set(models) - set(cfg):
        sys.exit(f"unknown model(s) {sorted(set(models) - set(cfg))}; known: {sorted(cfg)}")
    if a.max_usd_per_model is None:                  # the models share the run's cap: each may use what it needs
        a.max_usd_per_model = a.max_usd             # (run 15: an even $1 share cut nemotron's 3rd repeat)
    override = dict(x.split("=", 1) for x in a.provider.split(",") if x)
    specs = {} if a.mock else {m: resolve(m, cfg, override) for m in models}
    task_list = [t for t in tasks(a.mock) if t[0] in a.agents.split(",")]
    for d in ("raw_logs", "task_results"):
        (out / d).mkdir(parents=True, exist_ok=True)
    checks, blocked = {}, {}
    if not a.mock:
        est = estimate(specs, len(task_list) * a.repeat, a.max_usd_per_task)
        checks = preflight(specs)
        print(f"{len(task_list)} tasks x {a.repeat} repeat(s) per model; assumed {EST_TOKENS} tokens per task")
        for m in models:
            print(f"  {m:26} {specs[m]['provider']:11} estimate ${est[m]:.2f}  {'OK' if checks[m]['ok'] else 'BLOCKED'}: {checks[m]['why']}")
        print(f"estimated total ${sum(est.values()):.2f} | hard cap ${a.max_usd:.2f}")
        (out / "preflight_api.json").write_text(json.dumps({"checks": checks, "estimate_usd": est}, indent=1))
        blocked = {m: checks[m]["why"] for m in models if not checks[m]["ok"]}
        if a.preflight:
            return 0
        if any(sum(specs[m]["price"]) > 0 for m in models if m not in blocked) and not a.approve_paid:
            sys.exit("paid inference not approved: check the estimate, then add --approve-paid")
    os.environ["BENCH_TASK_USD"] = str(a.max_usd_per_task)
    from x2c.verification.x2_checks import run_all                  # the graders must work before any model is paid for
    healthy = run_all(report_path=str(out / "preflight.json"))
    if healthy["passed"] != healthy["total"]:
        sys.exit(f"preflight failed: healthy X2 passes only {healthy['passed']}/{healthy['total']} (see preflight.json)")
    live = [m for m in models if m not in blocked]
    todo = [(m, ag, t, r) for r in range(a.repeat) for ag, t in task_list for m in live]
    expected = {ag: a.repeat * sum(t[0] == ag for t in task_list) for ag in ("A1", "A2", "A3", "A4")}
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    (out / "run_config.json").write_text(json.dumps({
        "version": VERSION, "fingerprint": fingerprint(task_list), "commit": git, "run_id": os.environ.get("GITHUB_RUN_ID"),
        "environment": ENVIRONMENT, "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "models": models,
        "specs": specs, "temperature": _llm_settings()["temperature"], "max_output_tokens": _llm_settings()["max_output_tokens"],
        "max_steps_probe_tasks": MAX_STEPS, "args": vars(a),
        "expected": expected, "tasks": sorted(task_list)}, indent=1))
    (out / "environment.txt").write_text(f"python {platform.python_version()}\n{platform.platform()}\n"
                                         + "".join(f"{c}: {version(c)}\n" for c in ("yosys", "yowasp-yosys", "iverilog")))
    spent, errors, rows = {m: 0.0 for m in live}, {m: 0 for m in live}, []

    def guarded(job):
        m = job[0]
        empty = {"model": m, "agent": job[1], "task": job[2], "repeat": job[3], "passed": False, "score": 0.0,
                 "first_try": False, "false_positive": False, "seconds": 0, "cost_usd": 0.0, "tokens_in": 0, "tokens_out": 0}
        if spent[m] >= a.max_usd_per_model or sum(spent.values()) >= a.max_usd:
            return {**empty, "status": "skipped_budget"}
        if errors[m] >= 4:                                    # four provider errors in a row: stop paying for them
            return {**empty, "status": "blocked"}
        for wait in RATE_LIMIT_WAITS + (None,):         # a rate limit (429) clears: wait and run the task again
            r = one(*job, out, a.timeout, specs.get(m), a.resume)
            if wait is None or not _rate_limited(r):
                break
            print(f"{m} {job[2]}: rate limited (429), retrying in {wait}s", flush=True)
            time.sleep(wait)
        errors[m] = errors[m] + 1 if r["status"] == "llm_error" and not _rate_limited(r) else 0
        # a killed task reports no cost: count its cap, so the total budget still holds
        paid = bool(specs) and sum(specs[m]["price"]) > 0
        spent[m] += a.max_usd_per_task if r["status"] == "timeout" and paid else r["cost_usd"]
        return r
    with ThreadPoolExecutor(a.jobs) as pool:
        rows = list(pool.map(guarded, todo))
    report(rows, models, out, blocked, expected)
    print((out / "summary.md").read_text())
    broken = [r for r in rows if r["status"] == "harness_error"]
    print(f"harness errors: {len(broken)} | estimated spend: ${sum(spent.values()):.3f}")
    return 1 if broken or not rows else 0


if __name__ == "__main__":
    sys.exit(main())
