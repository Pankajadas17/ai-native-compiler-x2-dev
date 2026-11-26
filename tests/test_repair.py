"""G22: A3 + automatic repair in the simulation flow (x2c chain --repair N). Unit tests of the loop with fake A3 and fake
reruns, then the real chain command with the fake Ubuntu of tests/test_fab_chain.py."""
import json

import x2c.commands.chain as chain
from tests.test_fab_chain import FakeUbuntu, proj, run_main  # noqa: F401  (proj is a fixture)
from x2c.agents import repair as rp

FAIL_RTL = {"verdict": "FAIL", "stages": [{"stage": "rtl", "status": "fail", "detail": "A2 produced no passing Verilog"}]}
FAIL_SIM = {"verdict": "NOT VERIFIED", "stages": [{"stage": "rtl", "status": "pass"}, {"stage": "sim", "status": "unverified"}]}
PASS = {"verdict": "PASS", "stages": []}


def a3(cause):
    return lambda res: {"final_cause": cause, "final_cause_source": "rules", "known_fix": f"fix for {cause}"}


def test_the_table_only_automates_mechanical_fixes():
    p = rp.plan_for("rtl_not_verified", FAIL_RTL)
    assert p.auto and p.action == "regen_rtl" and p.regen_rtl and p.from_stage == "rtl"
    p = rp.plan_for("ubuntu_died_during_run", FAIL_SIM)
    assert p.auto and p.action == "rerun" and p.from_stage == "sim"            # the stage that was cut short
    assert rp.plan_for("bitstream_not_loaded").from_stage == "flow"
    for cause in ("timing_not_met", "chip_timing_not_met"):
        assert rp.plan_for(cause).action == "needs_decision"
    for cause in ("pins_not_connected", "chip_signed_multiplier", "golden_convention_mismatch", "unknown"):
        assert not rp.plan_for(cause).auto


def test_a_repair_that_works_is_recorded():
    calls = []
    final, rec = rp.repair_loop(FAIL_RTL, a3("rtl_not_verified"), lambda plan: calls.append(plan) or PASS, 2, say=lambda m: None)
    assert final["verdict"] == "PASS" and rec["status"] == "repaired" and len(calls) == 1 and calls[0].regen_rtl
    assert rec["attempts"][0] == {"attempt": 1, "cause": "rtl_not_verified", "cause_source": "rules", "action": "regen_rtl",
                                  "automatic": True, "why": rp.AUTO["rtl_not_verified"][2], "from_stage": "rtl",
                                  "verdict_after": "PASS"}


def test_the_same_repair_never_runs_twice():
    calls = []
    final, rec = rp.repair_loop(FAIL_RTL, a3("rtl_not_verified"), lambda plan: calls.append(plan) or FAIL_RTL, 3,
                                say=lambda m: None)
    assert len(calls) == 1 and rec["status"] == "stopped" and "came back" in rec["attempts"][-1]["stopped"]


def test_a_cause_that_needs_a_person_runs_nothing():
    final, rec = rp.repair_loop(FAIL_RTL, a3("pins_not_connected"), lambda plan: 1 / 0, 2, say=lambda m: None)
    assert final is FAIL_RTL and rec["status"] == "stopped"
    assert rec["attempts"][0]["stopped"] == "needs a person: fix for pins_not_connected"


def test_nothing_to_repair():
    assert rp.repair_loop(PASS, a3("x"), lambda p: 1 / 0, 2)[1]["status"] == "not_needed"
    assert rp.repair_loop(FAIL_RTL, a3("x"), lambda p: 1 / 0, 0)[1]["status"] == "off"


class FlakyUbuntu(FakeUbuntu):
    """The first simulation writes no result (Ubuntu stopped during it); every later call behaves."""
    def __init__(self):
        super().__init__()
        self.sims = 0

    def __call__(self, cmd, timeout_s, heartbeat_s, say):
        if any(c.endswith("run_fab_sim.sh") for c in cmd):
            self.sims += 1
            if self.sims == 1:
                self.mode = "no_sim_log"
                try:
                    return super().__call__(cmd, timeout_s, heartbeat_s, say)
                finally:
                    self.mode = "ok"
        return super().__call__(cmd, timeout_s, heartbeat_s, say)


def test_the_chain_repairs_a_simulation_cut_short(proj, capsys):
    import sys
    if sys.platform == "win32":
        return                                                     # the fake Ubuntu needs Linux paths for a full pass
    fake = FlakyUbuntu()
    assert run_main(["--op", "add8_sat", "--repair", "2"], fake) == 0
    out = capsys.readouterr().out
    assert "repair 1/2: [ubuntu_died_during_run] -> rerun from stage sim" in out and fake.sims == 2
    r = json.loads(chain.REPORT.read_text())["results"][0]
    assert r["verdict"].startswith("PASS") and r["repair"]["status"] == "repaired"
    assert r["repair"]["attempts"][0]["cause"] == "ubuntu_died_during_run"


def test_the_chain_stops_on_a_cause_that_needs_a_person(proj, capsys):
    fake = FakeUbuntu("no_bin")
    assert run_main(["--op", "add8_sat", "--repair", "2"], fake) == 1
    out = capsys.readouterr().out
    assert "[flow_tool_error] not automatic: needs a person" in out
    r = json.loads(chain.REPORT.read_text())["results"][0]
    assert r["repair"]["status"] == "stopped" and sum("run_fab_flow.sh" in " ".join(c) for c in fake.cmds) == 1


def test_without_repair_nothing_changes(proj, capsys):
    assert run_main(["--op", "add8_sat"], FakeUbuntu("no_bin")) == 1
    assert "repair" not in json.loads(chain.REPORT.read_text())["results"][0]
