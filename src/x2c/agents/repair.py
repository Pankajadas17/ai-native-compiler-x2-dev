"""
Automatic repair after A3 (G22): the feedback lane of the simulation flow, closed for the causes where the fix is
mechanical. A3 names the cause (its answer counts only if the evidence rules support it); this table says what to do.

Only three kinds of action are automatic, and none of them changes a check:
  regen_rtl   A2 writes new operator Verilog (with the checker's errors and hints); the SAME checks then judge it
  rerun       the stage that was cut short runs again (Ubuntu stopped, a simulation wrote no result, an empty bitstream copy)
  (nothing else) every other cause needs a person or a decision: the repair loop stops and prints the known fix
Guards: at most `max_attempts` repairs per operator; the same action for the same cause never runs twice (if it came
back, that repair did not help); the checker, the golden model and the tests are never edited by a repair.
Evidence level: the repaired run is a normal chain run; the repair log only says what was tried.
"""
from dataclasses import dataclass, field

STAGES = ("rtl", "prep", "env", "flow", "sim", "check")


@dataclass
class Plan:
    cause: str
    auto: bool
    action: str
    from_stage: str = "rtl"
    regen_rtl: bool = False
    why: str = ""
    fix: str = ""
    extra: dict = field(default_factory=dict)


# cause -> (action, stage to restart from or "failed" = the stage that did not pass, why)
AUTO = {
    "rtl_not_verified": ("regen_rtl", "rtl",
                         "A2 gets a new attempt budget with the checker's errors; its Verilog is judged by the same checks"),
    "bitstream_not_loaded": ("rerun", "flow", "the fabric ran without a valid bitstream (an empty copy): rebuild and copy it"),
    "ubuntu_died_during_run": ("rerun", "failed", "Ubuntu stopped during the stage and wrote no result: run that stage again"),
    "chip_flow_crashed": ("rerun", "flow", "the chip flow stopped without a report: run it again"),
    "chip_sim_not_finished": ("rerun", "sim", "the netlist simulation did not finish: run it again"),
}
NEEDS_DECISION = {
    "timing_not_met": "the clock target is a design decision: rerun with --freq-mhz N only if the team accepts that clock",
    "chip_timing_not_met": "the clock target is a design decision (the chip flow uses 12 MHz): ask the team",
}


def plan_for(cause, result=None, info=None):
    """The repair for a cause A3 named. info: {suspect, fix} from the cause table (for the message)."""
    fix = (info or {}).get("fix") or ""
    if cause in AUTO:
        action, stage, why = AUTO[cause]
        if stage == "failed":
            stage = _first_bad(result) or "rtl"
        return Plan(cause, True, action, stage, action == "regen_rtl", why, fix)
    if cause in NEEDS_DECISION:
        return Plan(cause, False, "needs_decision", why=NEEDS_DECISION[cause], fix=fix)
    if cause == "unknown":
        return Plan(cause, False, "needs_person", why="A3 could not name a known cause from the evidence", fix=fix)
    return Plan(cause, False, "needs_person", why="the fix is not mechanical (environment, tools, flow setup or a bug)", fix=fix)


def _first_bad(result):
    for s in (result or {}).get("stages", []):
        if s.get("status") in ("fail", "blocked", "unverified"):
            return s.get("stage") if s.get("stage") in STAGES else None
    return None


def passed(result):
    return str((result or {}).get("verdict", "")).startswith("PASS")


def repair_loop(result, diagnose, rerun, max_attempts=2, say=print):
    """result: a chain result that may have failed. diagnose(result) -> A3's answer {final_cause, final_cause_source,
    known_fix, suspect}. rerun(plan) -> a new chain result. Returns (final result, repair record)."""
    attempts, done = [], set()
    if passed(result) or max_attempts <= 0:
        return result, {"status": "not_needed" if passed(result) else "off", "attempts": []}
    for n in range(1, max_attempts + 1):
        d = diagnose(result)
        cause = d.get("final_cause") or "unknown"
        plan = plan_for(cause, result, {"fix": d.get("known_fix")})
        entry = {"attempt": n, "cause": cause, "cause_source": d.get("final_cause_source"), "action": plan.action,
                 "automatic": plan.auto, "why": plan.why}
        if not plan.auto:
            entry["stopped"] = ("needs a decision: " if plan.action == "needs_decision" else "needs a person: ") + \
                (plan.fix or plan.why)
            attempts.append(entry)
            say(f"  repair: [{cause}] not automatic: {entry['stopped']}")
            break
        key = (cause, plan.action, plan.from_stage)
        if key in done:
            entry["stopped"] = f"the same repair ({plan.action} from {plan.from_stage}) already ran and [{cause}] came back"
            attempts.append(entry)
            say(f"  repair: stopped, {entry['stopped']}")
            break
        done.add(key)
        entry["from_stage"] = plan.from_stage
        say(f"  repair {n}/{max_attempts}: [{cause}] -> {plan.action} from stage {plan.from_stage} ({plan.why})")
        result = rerun(plan)
        entry["verdict_after"] = result.get("verdict")
        attempts.append(entry)
        if passed(result):
            break
    status = ("repaired" if passed(result) else
              "stopped" if attempts and "stopped" in attempts[-1] else "attempts_used_up")
    return result, {"status": status, "attempts": attempts, "max_attempts": max_attempts}
