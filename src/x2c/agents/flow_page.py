"""logs/agents/AGENTS.md of x2c flow: one page that says, for A1..A4 and the fix agent, whether it was used in this run,
why (not), who answered (an AI model or a free stand-in), every tool call, its answer and what the code decided."""
import json
from pathlib import Path

JOBS = {"A1": "writes a mapping file when the team gave none (or suggests cheaper choices)",
        "A2": "writes the Verilog of eFPGA circuits the model needs and nobody has written",
        "A3": "names the cause when a check fails",
        "A4": "picks tests for the risky spots of the mapping file",
        "fix": "changes the code after a failure, in a throw-away copy"}
A2_WHY = "the run stopped before it"


def read_log(path):
    p = Path(path)
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def _short(v, n=300):
    t = v if isinstance(v, str) else json.dumps(v, default=str)
    return t if len(t) <= n else f"{t[:n]} ... ({len(t):,} characters; all of it in the .jsonl)"


def used(log_dir, file, why, decided):
    """One agent that ran: read back from its own log, so the page cannot say more than the log holds."""
    ev = read_log(Path(log_dir) / file)
    asked = next((e for e in ev if e["kind"] == "asked"), {})
    ans = next((e for e in reversed(ev) if e["kind"] == "answer"), {})
    who = asked.get("who", "no agent log")
    if who == "AI model":
        who = f"AI model {ans.get('model') or '(none answered)'}"
    return {"used": True, "why": why, "who": who, "calls": [e for e in ev if e["kind"] == "tool_call"],
            "sent_back": [e for e in ev if e["kind"] == "sent_back"], "task": asked.get("task"), "answer": ans.get("text"),
            "error": ans.get("llm_error"), "cost_usd": ans.get("cost_usd"), "decided": decided, "file": file}


def unused(why):
    return {"used": False, "why": why}


def in_the_team(a, talk):
    """An agent whose own job was (not) needed also worked in the circuit design team (agents/circuit_team.py): say so."""
    if talk:
        a.update(team=f"{len(talk)} turn(s): " + ", ".join(dict.fromkeys(f"`{t['log']}`" for t in talk)),
                 who=" + ".join(dict.fromkeys(filter(None, [a.get("who"), *(str(t["model"] or "free stand-in") for t in talk)]))))


def _state(a):
    return "USED" if a["used"] else f"USED in the design team, {a['team']}. Its own job was not needed" if a.get("team") else "not used"


def line(name, a):
    """One line for run_log.txt."""
    if not a["used"]:
        return f"     {name:3} " + (f"USED      in the design team, {a['team']}; its own job was not needed: " if a.get("team") else "NOT USED  ") + a["why"]
    return (f"     {name:3} USED      {a['who']}; " + (f"{a['turns']} turn(s) of the design team" if a.get("turns") else f"{len(a['calls'])} tool call(s)")
            + (f"; cost ${a['cost_usd']:.4f}" if a.get("cost_usd") is not None else "") + f"; code decided: {a['decided']}")


def page(agents, llm):
    out = ["# What each agent did in this run", ""]
    if llm in ("none", "mock"):
        out += [f"**No AI model was called (llm = {llm}).** " + ("Free stand-ins with fixed rules took the agents' places, "
                "to test the workflow at no cost. " if llm == "mock" else "") + "With llm = openrouter the real models answer.", ""]
    out += ["| Agent | Its job | This run | Who answered | What the code decided |", "|---|---|---|---|---|"]
    for n, a in agents.items():
        out.append(f"| {n} | {JOBS[n]} | {_state(a)}: {a['why']} | {a.get('who', '-')} | {a.get('decided', '-')} |".replace("\n", " "))
    for n, a in agents.items():
        if not a["used"]:
            continue
        out += ["", f"## {n}: step by step", "", f"Full conversation: `{a['file']}` (one JSON object per line)", "",
                f"1. **Asked:** {_short(a['task'] or '-')}"]
        k = 2
        for c in a["calls"]:
            out += [f"{k}. **Called `{c['tool']}`** with `{_short(c['args'])}`", f"   - code answered: `{_short(c['code_answered'])}`"]
            k += 1
        for c in a["sent_back"]:
            out.append(f"{k}. **Reply refused by code:** {_short(c['why'])}")
            k += 1
        if a["error"]:
            out.append(f"{k}. **Model error:** {_short(a['error'])}")
            k += 1
        out += [f"{k}. **Answered:** `{_short(a['answer'] or '(nothing)', 900)}`", f"{k + 1}. **Code decided:** {a['decided']}"]
    return "\n".join(out) + "\n"


def write(log_dir, agents, llm):
    d = Path(log_dir)
    d.mkdir(parents=True, exist_ok=True)
    (d / "AGENTS.md").write_text(page(agents, llm), encoding="utf-8")
