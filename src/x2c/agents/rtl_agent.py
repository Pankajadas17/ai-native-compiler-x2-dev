"""
RTL agent (A2). The LLM writes Verilog for one eFPGA-side operator; verification.rtl_check decides pass/fail by running it in Yosys
against a NumPy golden model. The LLM sees the checker's verdict (stage, errors, a few mismatching vectors) and may retry.
Before submitting it can test drafts with test_verilog (free, up to 10): expected vs got on inputs it chooses, or on a
default set drawn with another seed than the checker's, so a draft test is never the grading set.

Rule: only a checker 'pass' counts. Nothing the LLM says about its own code is evidence. Verilog is saved only after a pass.
Evidence level: Yosys RTL evaluation vs NumPy golden (NOT nextpnr, NOT bitstream, NOT silicon).
"""
import json
import re
from pathlib import Path

import x2c.agents.llm as harness
from x2c.agents.llm import Action
from x2c.verification.rtl import BENCH_OPS, REFERENCE_BENCH, check_bench, describe_bench
from x2c.verification.rtl import EVIDENCE_LEVEL__bench as BENCH_EVIDENCE
from x2c.verification.rtl import EVIDENCE_LEVEL, OPS, check_rtl, describe_op

MAX_SUBMISSIONS = 4
MAX_TESTS = 10                      # test_verilog calls: free (not submissions), bounded

RTL_PROMPT = """You are the RTL agent (A2) for an eFPGA compiler flow. You write small, synthesizable, purely combinational Verilog.
Rules:
1. Call get_spec first. Use exactly the module name and ports it lists (names, directions, widths); declare them signed.
2. Test your draft with test_verilog before submitting: it compiles the module and shows expected vs got on a few
   inputs; give your own `inputs` (a list of {port: value}) to try corner cases: overflow, the most negative value,
   rounding ties. Tests are free (up to 10) and do not count as submissions.
3. Call submit_verilog with the complete module text only when your tests pass. The checker runs it in Yosys on many
   more vectors against a golden model. If it fails, read the stage and errors, test the fix, and submit again
   (at most 4 submissions). Only a checker 'pass' counts.
4. No clocks, registers, latches, memories, `include, or system tasks. Mind widths: sums and products need extra bits before saturating.
   Mind signedness: compare and shift signed values as signed (>>> for an arithmetic right shift, $signed(...) around
   mixed expressions, sized signed constants such as 9'sd127); an unsigned compare or >> is wrong for negative values.
   Write any number with more than 6 digits in hexadecimal: in Verilog as 32'sh7FFF_FFFF, in test inputs as a
   string "0x7FFFFFFF" or "-0x80000000". Long decimal digit runs can be cut out by the provider's content filter.
5. Never claim the design is verified, synthesized or tested on hardware; say only what the checker reported.
6. Finish with one plain sentence on the outcome."""

BENCH_PROMPT = """You are the RTL agent (A2) for an eFPGA compiler flow. You write synthesizable Verilog for one hardware block.
Rules:
1. Call get_spec first. Use exactly the module name and ports it lists (names, directions, widths, signedness).
2. Test your draft with test_verilog before submitting (free, up to 10): it builds and simulates the design on
   other random sequences than the final checker and reports mismatches.
3. Call submit_verilog with the complete module text when your tests pass. The checker turns it into gates and
   flip-flops with Yosys and simulates it, cycle by cycle, against a golden model on many test sequences. If it fails,
   read the stage, errors and mismatches (cycle, output, expected, got, inputs), fix it, submit again (at most 4).
   Only a checker 'pass' counts.
4. Clocked blocks: registers only in always @(posedge clk); synchronous active-high rst; registers start at random
   values in the test, so reset every register the outputs depend on. Outputs that only describe the stored state
   (a count, empty/full flags, the oldest entry) come from the state registers with assign, not from extra registers
   that lag one cycle; update the state itself in one place in the clocked block. Combinational blocks: no clock,
   registers or latches (assign every output in every branch). No `include or system tasks.
5. Never claim the design is verified, synthesized or tested on hardware; say only what the checker reported.
6. Finish with one plain sentence on the outcome."""


def suite_of(op):
    """'bench' for the benchmark designs (rtl_bench), 'fabric' for the compiler's fabric operators (rtl_check)."""
    if op in OPS:
        return "fabric"
    if op in BENCH_OPS:
        return "bench"
    from x2c.verification.gap_circuits import GAPS               # circuits with no reference anywhere: only A2 writes them
    if op in GAPS:
        return GAPS[op]["kind"]
    raise ValueError(f"unknown op '{op}'; known: {sorted(OPS) + sorted(BENCH_OPS)}")


def check(op, verilog):
    return check_bench(op, verilog) if suite_of(op) == "bench" else check_rtl(op, verilog)


def describe(op):
    return describe_bench(op) if suite_of(op) == "bench" else describe_op(op)


def reference(op):
    return REFERENCE_BENCH[op] if suite_of(op) == "bench" else REFERENCE_VERILOG[op]


RTL_TOOL_SCHEMAS = [
    {"name": "get_spec", "description": "Return the operator specification (module name, ports, behaviour).",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "test_verilog", "description": "Free draft test (not a submission, up to 10): compile the module and show "
     "expected vs got on a few inputs. Optional `inputs`: your own list of {port: integer, or a hex string such as \"0x7FFFFFFF\"} (fabric operators only).",
     "input_schema": {"type": "object", "properties": {"verilog": {"type": "string"},
                                                       "inputs": {"type": "array", "items": {"type": "object"}}},
                      "required": ["verilog"]}},
    {"name": "submit_verilog", "description": "Check a complete Verilog module; returns pass/fail with stage and errors.",
     "input_schema": {"type": "object", "properties": {"verilog": {"type": "string"}}, "required": ["verilog"]}},
]

# Reference solutions: used ONLY by the mock stand-in and by tests (never shown to a real LLM).
REFERENCE_VERILOG = {
    "relu8": "module relu8(input signed [7:0] x, output signed [7:0] y);\n  assign y = x[7] ? 8'sd0 : x;\nendmodule\n",
    "add8_sat": """module add8_sat(input signed [7:0] a, input signed [7:0] b, output signed [7:0] y);
  wire signed [8:0] s = a + b;
  assign y = (s > 9'sd127) ? 8'sd127 : (s < -9'sd128) ? -8'sd128 : s[7:0];
endmodule
""",
    "requant_i32_i8": """module requant_i32_i8(input signed [31:0] acc, output signed [7:0] y);
  wire signed [47:0] p = acc * 48'sd19 + 48'sd512;
  wire signed [47:0] q = p >>> 10;
  assign y = (q > 48'sd127) ? 8'sd127 : (q < -48'sd128) ? -8'sd128 : q[7:0];
endmodule
""",
    "max8": """module max8(input signed [7:0] a, input signed [7:0] b, output signed [7:0] y);
  assign y = (a > b) ? a : b;
endmodule
""",
    "x2_acc_step": """module x2_acc_step(input signed [31:0] acc_in, input [13:0] count, input [3:0] shift, input neg,
                   output signed [31:0] acc_out);
  wire [31:0] v = {18'd0, count} << shift;
  assign acc_out = neg ? acc_in - $signed(v) : acc_in + $signed(v);
endmodule
""",
}


class MockRTLLLM:
    """Rule-based stand-in (NOT a real model): submits the reference Verilog for the op."""
    def __init__(self, op):
        self.op = op

    def start(self, goal, tool_schemas, system_prompt=None):
        return Action("tool_calls", calls=[("get_spec", {})])

    def send_tool_results(self, results, force_final=False):
        name, res = results[0]
        if name == "get_spec":
            return Action("tool_calls", calls=[("test_verilog", {"verilog": reference(self.op)})])
        if name == "test_verilog":
            return Action("tool_calls", calls=[("submit_verilog", {"verilog": reference(self.op)})])
        return Action("final", text=f"[mock] tested, then submitted the reference Verilog for {self.op}")


class _Session:
    def __init__(self, op):
        self.op, self.attempts, self.last, self.best_pass, self.tests = op, 0, None, None, 0

    def get_spec(self):
        return describe(self.op)

    def test_verilog(self, verilog, inputs=None):
        """A draft test: other inputs than the grading set; never saves, never counts as a submission."""
        if self.tests >= MAX_TESTS:
            return {"status": "fail", "errors": [f"test limit ({MAX_TESTS}) reached: submit with submit_verilog"]}
        self.tests += 1
        if suite_of(self.op) == "bench":
            if inputs:
                return {"error": "own inputs are for the fabric operators; for this block test_verilog runs other "
                                 "random sequences than the final checker"}
            res = check_bench(self.op, verilog, seed=7)
        else:
            from x2c.verification.rtl import try_vectors
            res = check_rtl(self.op, verilog, vectors=try_vectors(self.op, inputs), show=16)
        out = {k: v for k, v in res.items() if k != "evidence_level"}
        out["note"] = f"draft test {self.tests}/{MAX_TESTS}: not a submission; the checker uses more vectors"
        return out

    def submit_verilog(self, verilog):
        if self.best_pass is not None:
            return {"status": "pass", "note": "already passed; no more submissions needed"}
        if self.attempts >= MAX_SUBMISSIONS:
            return {"status": "fail", "errors": [f"submission limit ({MAX_SUBMISSIONS}) reached"]}
        self.attempts += 1
        res = check(self.op, verilog)
        self.last = {"verilog": verilog if isinstance(verilog, str) else "", **res}
        if res["status"] == "pass":
            self.best_pass = self.last
        return {k: v for k, v in res.items() if k != "evidence_level"}

    def call(self, name, arguments):
        """Untrusted-LLM entry point: unknown tools and arguments are rejected."""
        schema = next((s for s in RTL_TOOL_SCHEMAS if s["name"] == name), None)
        if schema is None:
            return {"error": f"unknown tool '{name}'", "available": [s["name"] for s in RTL_TOOL_SCHEMAS]}
        args = dict(arguments or {})
        allowed = schema["input_schema"]["properties"]
        if set(args) - set(allowed):
            return {"error": f"unknown arguments {sorted(set(args) - set(allowed))}; allowed: {sorted(allowed)}"}
        if name in ("test_verilog", "submit_verilog"):
            long_dec = long_decimals(args)
            if long_dec:
                return {"status": "rejected", "error": (
                    f"not run: write numbers with more than 6 digits in hexadecimal, not decimal ({', '.join(long_dec[:3])}). "
                    "In Verilog: 32'sh7FFF_FFFF, -32'sh8000_0000; in test inputs: \"0x7FFFFFFF\", \"-0x80000000\". "
                    "Long decimal digit runs get your reply blocked by the provider's content filter. "
                    "This did not use a test or a submission.")}
        try:
            return hexify(getattr(self, name)(**args))
        except (TypeError, ValueError, KeyError, AttributeError) as e:
            return {"error": hexify(f"{type(e).__name__}: {e}")}


def end_check(session, tools_used):
    """A2's end-of-turn check: the agent may stop only when the CHECKER passed one of its submissions (or no submission
    is left). What the model says about its own Verilog is never evidence. Returns the send-back reason or None."""
    if session.best_pass is not None or session.attempts >= MAX_SUBMISSIONS:
        return None
    if "submit_verilog" not in tools_used or session.last is None:
        return "You have not submitted any Verilog. Call submit_verilog with the complete module."
    errors = hexify("; ".join(str(e) for e in (session.last.get("errors") or [])[:2])) or "see the mismatches it returned"
    hint = hexify(" ".join(session.last.get("hints") or []))
    return (f"The checker rejected your last submission (stage '{session.last.get('stage')}': {errors[:300]}). "
            + (f"Hint: {hint[:400]} " if hint else "") +
            f"Fix the module and submit it again with submit_verilog ({MAX_SUBMISSIONS - session.attempts} submission(s) "
            "left). Only a checker 'pass' counts.")


# 7+ decimal digits as a bare number or a Verilog decimal literal ('d / 'sd); hex (0x.., 'h..) never matches.
_LONG_DECIMAL = re.compile(r"(?<![\w'])-?\d{7,}(?!\w)|'s?[dD]_?\d[\d_]{6,}")


def long_decimals(args):
    """The long decimal numbers in a tool call's arguments (the content-filter trigger seen in run #36)."""
    return _LONG_DECIMAL.findall(json.dumps(args, default=str))


def _hex(n):
    return f"-0x{-n:X}" if n < 0 else f"0x{n:X}"


def hexify(x):
    """What A2's tools send back to the model, with every number of 7+ digits in hex (as the prompt asks the model to
    write them): the checker's mismatches showed -2147483648 in decimal and the model copied it into its next call."""
    if isinstance(x, bool):
        return x
    if isinstance(x, int):
        return _hex(x) if abs(x) >= 1_000_000 else x
    if isinstance(x, str):
        return re.sub(r"(?<![\w'.])-?\d{7,}(?![\w.])", lambda m: _hex(int(m[0])), x)
    if isinstance(x, dict):
        return {k: hexify(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [hexify(v) for v in x]
    return x


def _number_style(args):
    """Evidence for the content-filter question: how the model wrote big numbers in this tool call (7+ decimal digits,
    which look like phone numbers to some filters, against hex), with the first few of each."""
    text = json.dumps(args, default=str)
    dec = long_decimals(args)
    hexes = re.findall(r"0x[0-9A-Fa-f_]{6,}|'s?h[0-9A-Fa-f_]{6,}", text)
    return {"long_decimals": dec[:5], "n_long_decimals": len(dec), "n_long_hex": len(hexes)}


def run_rtl_agent(llm, op, out_dir="hardware/rtl", max_steps=10, log_path=None, failed_dir=None, full_log=False, extra_task=""):
    """llm: harness.OpenRouter(...) (OpenAI's Agents SDK via OpenRouter, then Groq if no model is left), or an object with start /
    send_tool_results (the stand-in MockRTLLLM the pipeline uses, GroqLLM, test doubles). Only a checker pass is saved."""
    suite = suite_of(op)                                   # raises on an unknown op
    log_path = log_path or f"reports/rtl_agent_logs/{op}.jsonl"   # one log per operator: no run overwrites another's
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    session = _Session(op)
    log = harness.jsonl_logger(log_path, full=full_log)
    run = harness.run(llm, BENCH_PROMPT if suite == "bench" else RTL_PROMPT, f"Write Verilog for operator '{op}'." + (f"\n{extra_task}" if extra_task else ""), max_steps=max_steps,
                      max_model_calls=max_steps + 4, max_continues=MAX_SUBMISSIONS - 1, log=log,
                      end_check=lambda reply, used: end_check(session, used),
                      tools=dict(schemas=RTL_TOOL_SCHEMAS, call=session.call,
                                  on_tool=lambda step, name, args, res: log("tool", step=step, tool=name, status=res.get("status"),
                                                                            stage=res.get("stage"), **_number_style(args))))
    text, stopped, steps, llm_error = run["text"], run["stopped"], run["steps"], run["llm_error"]
    extra = {"end_of_turn_sendbacks": run["continues"], "model": run["model"], "cost_usd": run.get("cost_usd")}
    ok = session.best_pass is not None
    path, same = None, None
    if ok:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        path = str(Path(out_dir) / f"{op}.v")
        Path(path).write_text(session.best_pass["verilog"], encoding="utf-8")
        if op in REFERENCE_VERILOG:
            # beyond the test vectors: is A2's design the same as the hand-written block for EVERY input? (Yosys SAT)
            from x2c.verification.rtl import prove_same
            same = prove_same(op, session.best_pass["verilog"], REFERENCE_VERILOG[op])
    last = session.last or {}
    failed_path = None
    if not ok and last.get("verilog"):
        # Kept ONLY to diagnose a failure (is it the model, or an unclear spec?). Never in out_dir, never used by the flow.
        base = Path(log_path).parent
        base = base.parent if base.name == "rtl_agent_logs" else base
        fdir = Path(failed_dir) if failed_dir else base / "a2_failed"                       # reports/a2_failed by default
        fdir.mkdir(parents=True, exist_ok=True)
        failed_path = str(fdir / f"{op}.v")
        Path(failed_path).write_text(
            f"// NOT VERIFIED: the last of {session.attempts} attempt(s) by {run.get('model') or 'the model'} for '{op}'.\n"
            f"// The checker rejected it at stage '{last.get('stage')}': {(last.get('errors') or [''])[0]}\n"
            "// Saved only to diagnose the failure; nothing uses this file.\n" + last["verilog"], encoding="utf-8")
    return {"op": op, "verified": ok, "verilog_path": path, "failed_attempt_path": failed_path,
            "last_mismatches": (last.get("mismatches") or [])[:6] if not ok else [], "attempts": session.attempts, "draft_tests": session.tests, "stopped": stopped, "steps": steps,
            "llm_error": llm_error, "last_stage": last.get("stage"), "last_errors": (last.get("errors") or [])[:4],
            "last_hints": last.get("hints") or [],
            "vectors": (session.best_pass or {}).get("vectors"), "llm_summary_unverified": text[:600],
            "evidence_level": BENCH_EVIDENCE if suite == "bench" else EVIDENCE_LEVEL, "suite": suite,
            "same_as_hand_written": same, "audit_log": log_path, **extra}
