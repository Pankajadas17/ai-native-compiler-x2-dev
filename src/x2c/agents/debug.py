"""Merged modules: debug_agent, chain_debug_agent."""
import json
import re
from pathlib import Path
import x2c.agents.llm as harness
from x2c.agents.llm import Action
import x2c.verification.debug as cd
import x2c.verification.debug as debug_tools
from x2c.verification.debug import CAUSE_IDS
from x2c.verification.debug import CAUSES
from x2c.verification.debug import rule_based_candidates
from x2c.verification import experiments


# ====================================================================================================
# debug_agent: Debug agent (A3). Reads a failing verification report through deterministic tools and answers with a
# ====================================================================================================

MENU = "\n".join(f"   - {k}: {v['suspect']}" + (f" [applies only to: {v['only_for']}]" if v.get("only_for") else "")
                 + f" [diagnosis category: {', '.join(sorted(v['categories']))}]"
                 for k, v in CAUSES.items()) + "\n   - unknown: none of the above fits the evidence"

DEBUG_PROMPT = f"""You are the debug agent for a compiler-to-hardware verification flow (X2 behavioral model, mapper, adapters).
You receive a FAILING verification report. Use the tools to investigate, then answer.
Rules:
1. Start with diagnose_report. Optionally use check_hypothesis / reproduce_failure to confirm.
2. Base every claim on tool results. Do not invent numbers, tests or causes.
3. Check report_kind in diagnose_report: a cause marked "applies only to" must not be chosen for other report kinds.
   Choose cause_id ONLY from this menu (id: what it means). Use "unknown" if the evidence does not clearly support one;
   "unknown" is a GOOD answer when the failure does not match any menu entry.
   A cause fits only when diagnose_report gives the failures one of its "diagnosis category" values below (and the
   report kind is one it applies to). When no cause fits (e.g. localized_mismatch or numerical_mismatch in a plain
   matmul report), answer "unknown": do not stretch the nearest entry to cover it. A hypothesis you tested with check_hypothesis and
   that came back false rules that cause out.
{MENU}
4. Final answer: ONLY a JSON object with keys cause_id, confidence ("low"|"medium"|"high"), explanation, proposed_fix, next_check.
   Write it as your normal reply text. Do NOT call a tool (e.g. one named "json") to deliver the answer.
5. Evidence level is Python behavioral simulation; never claim RTL or silicon findings.
6. The explanation always gives the reason, quoting the tool results, also for "unknown": say what the evidence shows
   (which outputs are wrong and how: values, rows/columns, sign, size, pattern) and, for "unknown", why each close menu
   entry does NOT fit. proposed_fix and next_check name a concrete place to look or a concrete test.
7. When NO menu cause fits, you may PROVE a new cause with run_experiment (e.g. outputs clipped, wrapped, two columns
   swapped, a row always zero). Only if it returns holds=true, answer cause_id "proven:<experiment>" and add the key
   "params" with the exact params you checked. Code checks the claim again on every test; if it does not hold, or
   another explanation fits too, your answer is rejected. If no experiment holds, answer "unknown"."""


def _parse_json(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except ValueError:
        return None


ANSWER_KEYS = ("cause_id", "confidence", "explanation", "proposed_fix", "next_check")


def check_answer(text, tools_used, first_tool, menu_ids):
    """End-of-turn check of both A3 agents: the answer CONTRACT (looked at the evidence, one JSON object with every key,
    a cause from the menu). Whether that cause is supported by the evidence is still decided AFTER the run by code
    (_finish here, chain_debug.decide for the chain agent), exactly as before. Returns the send-back reason or None."""
    return harness.check_json_answer(text, tools_used, first_tool=first_tool, keys=ANSWER_KEYS, field_name="cause_id",
                                     allowed=set(menu_ids))


def run_debug_agent(llm, report_path, max_steps=6, log_path="reports/debug_agent_log.jsonl", full_log=False):
    """llm: harness.OpenRouter(...) (OpenAI's Agents SDK via OpenRouter, then Groq if no model is left), or an object with start /
    send_tool_results (the no-model stand-in MockDebugLLM, GroqLLM, test doubles). Code validates the answer either way."""
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    goal = f"Diagnose the failures in the verification report. report_path={report_path}"
    log = harness.jsonl_logger(log_path, full=full_log)
    run = harness.run(llm, DEBUG_PROMPT, goal, max_steps=max_steps, max_model_calls=max_steps + 6,
                      end_check=lambda text, used: check_answer(text, used, "diagnose_report",
                                                                CAUSE_IDS + list(experiments.PROVEN_IDS)), log=log,
                      tools=dict(schemas=debug_tools.DEBUG_TOOL_SCHEMAS, call=debug_tools.call_debug_tool,
                                  on_tool=lambda step, name, args, res: log("tool", step=step, tool=name, args=args,
                                                                            ok="error" not in res)))
    out = _finish(run["text"], run["stopped"], run["steps"], llm, report_path, log_path, run["llm_error"])
    return {**out, "end_of_turn_sendbacks": run["continues"], "model": run["model"], "cost_usd": run.get("cost_usd")}


def _finish(final_text, stopped, steps, llm, report_path, log_path, llm_error):
    # ---- validation by code, independent of the LLM ----
    rep = debug_tools._load(report_path)
    fails = debug_tools._failures(rep)
    observed = sorted({f["diagnosis"]["category"] for f in fails})
    baseline = rule_based_candidates(fails)
    parsed = _parse_json(final_text)
    checks = {"json_ok": parsed is not None, "cause_known": False, "supported_by_evidence": False}
    proof = None                                      # G97: a new cause, proven by an experiment that code re-checked
    search = experiments.search(rep) if not baseline else None
    if parsed:
        cid = parsed.get("cause_id")
        checks["cause_known"] = cid in CAUSE_IDS or cid in experiments.PROVEN_IDS
        # strict: a specific cause counts only if the deterministic evidence rules also support it
        checks["supported_by_evidence"] = (cid == "unknown") or (cid in baseline)
        if cid in experiments.PROVEN_IDS:
            name = cid[len(experiments.CAUSE_PREFIX):]
            claim = experiments.check(rep, name, parsed.get("params") or {})
            unique = search is not None and search["families"] == [name]      # no rule fits and no other experiment
            checks["supported_by_evidence"] = bool(claim.get("holds")) and unique
            proof = {**claim, "source": "model, re-checked by code", "unique": unique}
        elif cid == "unknown" and search and search["proven"]:
            checks["supported_by_evidence"] = False     # 'unknown' is wrong once an experiment proves the cause
    # ---- the SYSTEM's answer is decided by code: validated LLM answer > rule fallback > unknown ----
    validated = all(checks.values())
    said = (parsed or {}).get("cause_id")
    if validated and said in experiments.PROVEN_IDS:
        final_cause, source = said, "llm_experiment_confirmed"
    elif validated and said != "unknown":
        final_cause, source = said, "llm_validated"
    elif validated and said == "unknown" and not baseline:
        final_cause, source = "unknown", "llm_unknown_confirmed_by_rules"
    elif baseline:
        final_cause = baseline[0]
        source = "rules_fallback (" + ("llm said unknown" if said == "unknown" else "llm claim rejected" if parsed else "llm unavailable" if llm_error else "no usable llm answer") + ")"
    elif search and search["proven"]:                 # G97: no rule fits; exactly one experiment explains everything
        final_cause = experiments.CAUSE_PREFIX + search["proven"]["experiment"]
        proof = {**search["proven"], "source": "experiment search by code", "unique": True}
        source = "experiment_search (" + ("llm claim rejected" if parsed and said != "unknown" else "llm said unknown" if said == "unknown" else "llm unavailable" if llm_error else "no usable llm answer") + ")"
    else:
        final_cause, source = "unknown", "unknown_fallback (" + ("llm claim rejected" if parsed else "llm unavailable" if llm_error else "no usable llm answer") + ")"
    if final_cause not in experiments.PROVEN_IDS:
        proof = None
    return {"final_cause": final_cause, "final_cause_source": source, "proof": proof,
            "stopped": stopped, "steps": steps, "diagnosis": parsed, "raw_answer": None if parsed else final_text[:300],
            "validation": checks, "validated": validated,
            "observed_failure_categories": observed, "rule_based_baseline": baseline[:3],
            "agrees_with_rules": bool(parsed and baseline and parsed.get("cause_id") == baseline[0]),
            "known_fix_for_cause": CAUSES.get((parsed or {}).get("cause_id"), {}).get("fix"),
            "llm_error": llm_error, "llm_recovered_answers": getattr(llm, "recoveries", 0),
            "audit_log": log_path, "evidence_level": rep.get("level")}


# ====================================================================================================
# chain_debug_agent: Debug agent (A3) for the FABulous chain. Given a chain result that did not pass, the LLM reads the evidence through ONE read-only tool and
# ====================================================================================================

MENU__chain_debug_agent = "\n".join(f"   - {k}: {v['suspect']}" for k, v in cd.CAUSES__chain_debug.items()) + "\n   - unknown: none of the above fits the evidence"

PROMPT = f"""You are the debug agent for a hardware compiler flow: operator Verilog -> FABulous (Yosys, nextpnr) -> bitstream -> simulation of
the configured fabric, compared with a NumPy golden model. A chain run did NOT pass. Find the most likely root cause.
Rules:
1. Call chain_evidence first. Base every claim on what it returns. Do not invent numbers, file contents or causes.
2. Choose cause_id ONLY from this menu. "unknown" is a GOOD answer when the evidence does not clearly support an entry.
{MENU__chain_debug_agent}
3. A fabric output shown as 'x' means UNKNOWN (never configured or never driven), not a wrong number.
4. Final answer: ONLY a JSON object with keys cause_id, confidence ("low"|"medium"|"high"), explanation, proposed_fix, next_check.
   Write it as your normal reply text. Do NOT call a tool to deliver the answer.
5. All evidence is simulation and tool logs. Never claim timing, gate-level or silicon findings."""

CHIP_MENU = "\n".join(f"   - {k}: {cd.cause_info(k)['suspect']}" for k in cd.chip_menu_ids()) + "\n   - unknown: none of the above fits the evidence"

CHIP_PROMPT = f"""You are the debug agent for a hardware compiler flow on the BM Labs chip (sky130-reram-fpga): operator Verilog -> chip-pin
wrapper -> the chip repo's flow (Yosys with the repo techmaps, nextpnr) -> bitstream checked by the V0 audit -> simulation of the SYNTHESIZED
NETLIST, compared with a NumPy golden model. A chain run did NOT pass. Find the most likely root cause.
Rules:
1. Call chain_evidence first. Base every claim on what it returns. Do not invent numbers, file contents or causes.
2. Choose cause_id ONLY from this menu. "unknown" is a GOOD answer when the evidence does not clearly support an entry.
{CHIP_MENU}
3. A netlist output shown as None means UNDEFINED (x or z), not a wrong number.
4. Final answer: ONLY a JSON object with keys cause_id, confidence ("low"|"medium"|"high"), explanation, proposed_fix, next_check.
   Write it as your normal reply text. Do NOT call a tool to deliver the answer.
5. All evidence is netlist simulation and tool logs. Timing is nextpnr's estimate. Never claim configured-fabric or silicon findings."""

TOOL_SCHEMAS = [{"name": "chain_evidence",
                 "description": "Facts about the failed chain run of one operator: stage results, bitstream size, simulation result and first mismatch lines.",
                 "input_schema": {"type": "object", "properties": {"op": {"type": "string"}}}}]


def _parse_json__chain_debug_agent(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        v = json.loads(m.group(0))
    except ValueError:
        return None
    return v if isinstance(v, dict) else None


class MockChainDebugLLM:
    """Rule-based stand-in for the LLM (NOT a real model): asks for the evidence and answers with the first rule candidate."""
    def start(self, goal, tool_schemas, system_prompt=None):
        return Action("tool_calls", calls=[("chain_evidence", {"op": re.search(r"op=(\S+)", goal).group(1)})])

    def send_tool_results(self, results, force_final=False):
        cands = results[0][1].get("rule_based_candidates") or []
        cause = cands[0] if cands else "unknown"
        return Action("final", text=json.dumps({"cause_id": cause, "confidence": "medium" if cands else "low",
                                                "explanation": f"[mock] first rule-based candidate: {cause}",
                                                "proposed_fix": cd.cause_info(cause).get("fix", "none known"), "next_check": "run the chain again"}))


def run_chain_debug_agent(llm, op, result, jobs_dir=None, max_steps=3, blind=False, target="demo", build_dir=None):
    """result: one entry of fab_chain_report.json["results"] (target "chip": chip_chain_report.json). blind=True hides the rule candidates
    from the LLM (to measure the LLM itself)."""
    if target == "chip":
        ev = cd.collect_chip_evidence(op, result, jobs_dir or cd.CHIP_JOBS, build_dir or cd.CHIP_BUILD)
        cands, prompt = cd.chip_rule_candidates(ev), CHIP_PROMPT
    else:
        ev = cd.collect_evidence(op, result, jobs_dir or cd.JOBS)
        cands, prompt = cd.rule_candidates(ev), PROMPT

    def tool(name, args):
        if name != "chain_evidence":
            return {"error": f"unknown tool '{name}'", "available": ["chain_evidence"]}
        if set(args or {}) - {"op"} or (args or {}).get("op", op) != op:
            return {"error": f"this run is about op '{op}' only; allowed argument: op"}
        return {**ev, **({} if blind else {"rule_based_candidates": cands})}

    menu = (set(cd.chip_menu_ids()) if target == "chip" else set(cd.CAUSES__chain_debug)) | {"unknown"}
    run = harness.run(llm, prompt, f"Diagnose why the chain run did not pass. op={op}",
                      max_steps=max_steps, max_model_calls=max_steps + 5, tools=dict(schemas=TOOL_SCHEMAS, call=tool),
                      end_check=lambda text, used: harness.check_json_answer(
                          text, used, first_tool="chain_evidence", keys=ANSWER_KEYS, field_name="cause_id", allowed=menu))
    final_text, stopped, steps, llm_error = run["text"], run["stopped"], run["steps"], run["llm_error"]
    extra = {"end_of_turn_sendbacks": run["continues"], "model": run["model"], "cost_usd": run.get("cost_usd")}
    parsed = _parse_json__chain_debug_agent(final_text)
    cause, source, checks = cd.decide(parsed, cands, llm_error)
    info = cd.cause_info(cause)
    return {"op": op, "target": target, "final_cause": cause, "final_cause_source": source, "suspect": info.get("suspect"),
            "known_fix": info.get("fix"), "seen": info.get("seen"),
            "diagnosis": parsed, "raw_answer": None if parsed else (final_text or "")[:300], "validation": checks, "validated": all(checks.values()),
            "rule_based_candidates": cands, "evidence": ev, "stopped": stopped, "steps": steps, "llm_error": llm_error,
            "evidence_level": "reading of chain reports and logs (NOT a new verification result; NOT timing, NOT silicon)", **extra}
