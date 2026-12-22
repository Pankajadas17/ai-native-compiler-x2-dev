"""Tests: the agents (A1-A4, the LLM harness) and mutation testing (do the checks catch planted bugs?)."""
import importlib
import importlib.util
import json
import numpy as np
import pytest
import subprocess
import tempfile
import x2c.agents.llm as h
import x2c.agents.llm as lc
import x2c.commands.agents as ea
import x2c.verification.debug as cd
import x2c.verification.mutation as mm
import x2c.verification.mutation as mu
import x2c.verification.rtl as rtl_check
from pathlib import Path
from tests.helpers import FakeModel, calls_so_far, texts_so_far
from tests.helpers import mini
from x2c.agents.debug import MockChainDebugLLM
from x2c.agents.debug import run_chain_debug_agent
from x2c.agents.llm import Action
from x2c.agents.llm import LLMUnavailable
from x2c.agents.mapping_agent import _Session
from x2c.agents.mapping_agent import end_check
from x2c.agents.mapping_agent import run_mapping_agent
from x2c.agents.rtl_agent import MockRTLLLM
from x2c.agents.rtl_agent import REFERENCE_VERILOG
from x2c.agents.rtl_agent import _Session as _Session__rtl_agent
from x2c.agents.rtl_agent import run_rtl_agent
from x2c.compiler.partition import has_chip
from x2c.compiler.partition import load_hardware
from x2c.compiler.partition import propose_partition_baseline
from x2c.verification.rtl import BENCH_OPS
from x2c.verification.rtl import OPS
from x2c.verification.rtl import REFERENCE_BENCH as R
from x2c.verification.rtl import check_bench
from x2c.verification.rtl import check_rtl
from x2c.verification.rtl import describe_bench
from x2c.verification.rtl import describe_op
from x2c.verification.rtl import vectors_for


def _importable(name):
    try:
        importlib.import_module(name)
        return True
    except ImportError:
        return False


# ====================================================================================================
# test_chain_debug.py: Debug agent (A3) for the FABulous chain. The cases use the exact stage messages and log lines of real runs where there was one
# ====================================================================================================
REAL_XX_LOG = """Read bitstream hex from build/add8_sat_fab.hex
FAB_SIM MISMATCH vector 0: io_in=0x0008080 expected=0x80 fabric=0xxx
FAB_SIM MISMATCH vector 1: io_in=0x0008081 expected=0x80 fabric=0xxx
FAB_SIM MISMATCH vector 2: io_in=0x00080c0 expected=0x80 fabric=0xxx
FAB_SIM MISMATCH vector 3: io_in=0x00080ff expected=0x80 fabric=0xxx
FAB_SIM MISMATCH vector 4: io_in=0x0008000 expected=0x80 fabric=0xxx
FAB_SIM RESULT: FAIL vectors=500 numpy_mismatches=500 rtl_mismatches=500
"""
MEMORY_BLOCK = ("Windows has only 0.8 GB of free RAM (commit headroom 3.1 GB): too little for Ubuntu's VM, which would most likely stop. "
                "Close browsers and other big programs, run `wsl --shutdown`, then try again. (Ignore this check with --ignore-memory.)")
ORDER = ["rtl", "prep", "env", "flow", "sim", "check"]


def result(bad_stage, status, detail, op="add8_sat", verdict="FAIL"):
    rows = []
    for s in ORDER:
        if ORDER.index(s) < ORDER.index(bad_stage):
            rows.append({"stage": s, "status": "pass", "detail": "ok", "seconds": 1.0})
        elif s == bad_stage:
            rows.append({"stage": s, "status": status, "detail": detail, "seconds": 1.0})
        else:
            rows.append({"stage": s, "status": "not_run", "detail": f"not run: {bad_stage} did not pass", "seconds": 0.0})
    return {"op": op, "verdict": verdict, "stages": rows, "facts": {}}


@pytest.fixture
def jobs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    d = tmp_path / "reports" / "fab_jobs" / "add8_sat"
    d.mkdir(parents=True)
    (d / "add8_sat_fab.bin").write_bytes(b"\x01" * 12024)
    return d


def cands(jobs, r):
    return cd.rule_candidates(cd.collect_evidence("add8_sat", r, jobs.parent))


# ------------------------------------------------------------ evidence and rules
def test_the_real_empty_bitstream_failure_is_recognised(jobs):
    (jobs / "sim_console.log").write_text(REAL_XX_LOG)
    r = result("sim", "fail", "500 numpy mismatch(es), 500 rtl mismatch(es) in 500 vectors")
    ev = cd.collect_evidence("add8_sat", r, jobs.parent)
    assert ev["first_bad_stage"] == "sim" and ev["sim_vectors"] == 500 and ev["sim_numpy_mismatches"] == 500 and ev["sim_rtl_mismatches"] == 500
    assert ev["sim_fabric_outputs_unknown"] is True and ev["sim_fabric_outputs_defined"] is False and ev["job_bitstream_bytes"] == 12024
    assert ev["sim_first_mismatches"][0] == "expected=0x80 fabric=0xxx" and ev["sim_mismatch_lines_shown"] == 5
    assert cd.rule_candidates(ev) == ["bitstream_not_loaded"]


def test_wrong_but_defined_outputs_are_a_different_cause(jobs):
    defined = REAL_XX_LOG.replace("fabric=0xxx", "fabric=0x7f").replace("numpy_mismatches=500 rtl_mismatches=500", "numpy_mismatches=3 rtl_mismatches=3")
    (jobs / "sim_console.log").write_text(defined)
    assert cands(jobs, result("sim", "fail", "3 numpy mismatch(es), 3 rtl mismatch(es) in 500 vectors")) == ["fabric_differs_from_rtl"]
    (jobs / "sim_console.log").write_text(defined.replace("rtl_mismatches=3", "rtl_mismatches=0"))
    assert cands(jobs, result("sim", "fail", "3 numpy mismatch(es), 0 rtl mismatch(es) in 500 vectors")) == ["golden_convention_mismatch"]
    some_x = REAL_XX_LOG.replace("fabric=0xxx", "fabric=0x7f", 2).replace("=500 rtl", "=40 rtl").replace("rtl_mismatches=500", "rtl_mismatches=40")
    (jobs / "sim_console.log").write_text(some_x)                                         # a few vectors, some unknown, some defined: no rule claims it
    assert cands(jobs, result("sim", "fail", "40 numpy mismatch(es), 40 rtl mismatch(es) in 500 vectors")) == []
    (jobs / "sim_console.log").write_text(REAL_XX_LOG.replace("fabric=0xxx", "fabric=0x7f", 2))        # EVERY vector wrong, but only some outputs unknown
    assert cands(jobs, result("sim", "fail", "500 numpy mismatch(es), 500 rtl mismatch(es) in 500 vectors")) == []
    (jobs / "sim_console.log").write_text(REAL_XX_LOG.replace("=500 rtl", "=40 rtl").replace("rtl_mismatches=500", "rtl_mismatches=40"))
    assert cands(jobs, result("sim", "fail", "40 numpy mismatch(es), 40 rtl mismatch(es) in 500 vectors")) == []      # all unknown, but only 40 of 500 vectors


def test_an_empty_bitstream_in_the_job_folder(jobs):
    (jobs / "add8_sat_fab.bin").write_bytes(b"")
    assert cands(jobs, result("sim", "fail", "the bitstream in the job folder is empty (0 bytes): run again with --from-stage flow")) == ["bitstream_not_loaded"]


def test_memory_block_and_dead_simulation(jobs):
    assert cands(jobs, result("sim", "blocked", MEMORY_BLOCK, verdict="NOT VERIFIED")) == ["windows_memory_low"]
    assert cands(jobs, result("env", "blocked", MEMORY_BLOCK, verdict="NOT RUN")) == ["windows_memory_low"]
    (jobs / "sim_console.log").write_text("INFO | Running simulation\n")                  # Ubuntu died: the log has no result line
    assert cands(jobs, result("sim", "unverified", "no FAB_SIM RESULT line: the simulation did not finish or did not compare anything")) == ["ubuntu_died_during_run"]
    (jobs / "sim_console.log").unlink()
    assert cands(jobs, result("sim", "fail", "no sim_console.log was written. Last output: nothing")) == ["ubuntu_died_during_run"]


def test_flow_env_and_rtl_causes(jobs):
    assert cands(jobs, result("flow", "fail", "FABulous could not connect the pins of the wrapper (src/x2c/verification/fab_connect.py refused); see flow_console.log")) == ["pins_not_connected"]
    (jobs / "exit_code.txt").write_text("97\n")
    assert cands(jobs, result("flow", "fail", "something else")) == ["pins_not_connected"]
    (jobs / "exit_code.txt").write_text("1\n")
    assert cands(jobs, result("flow", "fail", "FABulous exited with code 1; see reports/fab_jobs/add8_sat/flow_console.log. Last output: ERROR")) == ["flow_tool_error"]
    assert cands(jobs, result("flow", "fail", "the flow script did not finish (no exit_code.txt). Last output: x")) == ["ubuntu_died_during_run"]
    assert cands(jobs, result("env", "blocked", "Ubuntu did not answer the tool check (no output). Check the distro name with: wsl -l -v")) == ["ubuntu_not_answering"]
    assert cands(jobs, result("rtl", "blocked", "GROQ_API_KEY is not set in this terminal. Load it with:  . ~/.config/x2c/keys.env   (or: export GROQ_API_KEY=your-key), or use --llm mock")) == ["llm_key_missing"]
    assert cands(jobs, result("rtl", "fail", "A2 produced no passing Verilog (3 mismatches)")) == ["rtl_not_verified"]


def test_no_rule_means_no_candidate_and_a_pass_has_nothing_to_explain(jobs):
    assert cands(jobs, result("check", "fail", "flow check wrote no report")) == []
    ok = {"op": "add8_sat", "verdict": "PASS", "stages": [{"stage": s, "status": "pass", "detail": "ok"} for s in ORDER]}
    ev = cd.collect_evidence("add8_sat", ok, jobs.parent)
    assert ev["first_bad_stage"] is None and cd.rule_candidates(ev) == []
    assert cd.collect_evidence("add8_sat", None, jobs.parent)["first_bad_stage"] is None          # no result at all: still no exception


def test_every_cause_has_text_and_says_where_it_comes_from():
    for cid, c in cd.CAUSES__chain_debug.items():
        assert c["suspect"] and c["fix"] and c["seen"], cid
    assert "unknown" in cd.CAUSE_IDS__chain_debug and "unknown" not in cd.CAUSES__chain_debug


# ------------------------------------------------------------ the agent: code decides
class Says:
    """A fake LLM that asks for the evidence once and then answers with fixed text."""
    def __init__(self, text, ask=True):
        self.text, self.ask, self.seen = text, ask, None

    def start(self, goal, tool_schemas, system_prompt=None):
        self.prompt = system_prompt
        return Action("tool_calls", calls=[("chain_evidence", {"op": "add8_sat"})]) if self.ask else Action("final", text=self.text)

    def send_tool_results(self, results, force_final=False):
        self.seen = results[0][1]
        return Action("final", text=self.text)


def answer(cause, **more):
    return json.dumps({"cause_id": cause, "confidence": "high", "explanation": "because", "proposed_fix": "fix", "next_check": "check", **more})


@pytest.fixture
def xx(jobs):
    (jobs / "sim_console.log").write_text(REAL_XX_LOG)
    return result("sim", "fail", "500 numpy mismatch(es), 500 rtl mismatch(es) in 500 vectors"), jobs.parent


def test_mock_llm_is_validated_and_the_fix_is_the_known_one(xx):
    r, jd = xx
    d = run_chain_debug_agent(MockChainDebugLLM(), "add8_sat", r, jd)
    assert d["final_cause"] == "bitstream_not_loaded" and d["final_cause_source"] == "llm_validated" and d["validated"] is True
    assert "empty or wrong bitstream" in d["suspect"] and "--from-stage flow" in d["known_fix"] and "0-byte" in d["seen"] and d["steps"] == 1


def test_a_wrong_llm_claim_is_rejected_and_the_rules_answer(xx):
    r, jd = xx
    d = run_chain_debug_agent(Says(answer("pins_not_connected")), "add8_sat", r, jd)                    # a real cause, but not what the evidence shows
    assert d["final_cause"] == "bitstream_not_loaded" and d["final_cause_source"] == "rules_fallback (llm claim rejected)"
    assert d["validation"] == {"json_ok": True, "cause_known": True, "supported_by_evidence": False} and d["validated"] is False
    d = run_chain_debug_agent(Says(answer("cosmic_rays")), "add8_sat", r, jd)                           # an invented cause
    assert d["final_cause"] == "bitstream_not_loaded" and d["validation"]["cause_known"] is False


def test_unknown_rambling_and_a_list_instead_of_an_object(xx):
    r, jd = xx
    assert run_chain_debug_agent(Says(answer("unknown")), "add8_sat", r, jd)["final_cause_source"] == "rules_fallback (llm said unknown)"
    d = run_chain_debug_agent(Says("I think the fabric is broken, sorry."), "add8_sat", r, jd)
    assert d["final_cause"] == "bitstream_not_loaded" and d["final_cause_source"] == "rules_fallback (no usable llm answer)" and d["raw_answer"].startswith("I think")
    assert run_chain_debug_agent(Says('["bitstream_not_loaded"]'), "add8_sat", r, jd)["validation"]["json_ok"] is False


def test_when_the_rules_do_not_know_the_answer_is_unknown(jobs):
    r = result("check", "fail", "flow check wrote no report")
    d = run_chain_debug_agent(Says(answer("flow_tool_error")), "add8_sat", r, jobs.parent)              # a guess the evidence does not support
    assert d["final_cause"] == "unknown" and d["final_cause_source"] == "unknown_fallback (llm claim rejected)" and d["suspect"] is None
    d = run_chain_debug_agent(Says(answer("unknown")), "add8_sat", r, jobs.parent)
    assert d["final_cause"] == "unknown" and d["final_cause_source"] == "llm_unknown_confirmed_by_rules" and d["validated"] is True


def test_llm_down_or_broken(xx):
    r, jd = xx

    class Down:
        def start(self, *a, **k):
            raise LLMUnavailable("all models are rate-limited")
    d = run_chain_debug_agent(Down(), "add8_sat", r, jd)
    assert d["final_cause"] == "bitstream_not_loaded" and d["final_cause_source"] == "rules_fallback (llm unavailable)" and "rate-limited" in d["llm_error"]

    class Bug:
        def start(self, *a, **k):
            raise KeyError("a programming error must not be hidden")
    with pytest.raises(KeyError):
        run_chain_debug_agent(Bug(), "add8_sat", r, jd)


def test_an_llm_that_never_answers_hits_the_step_limit(xx):
    r, jd = xx

    class Loops:
        calls = 0

        def start(self, goal, tool_schemas, system_prompt=None):
            return Action("tool_calls", calls=[("chain_evidence", {"op": "add8_sat"})])

        def send_tool_results(self, results, force_final=False):
            Loops.calls += 1
            return Action("tool_calls", calls=[("chain_evidence", {"op": "add8_sat"})])
    d = run_chain_debug_agent(Loops(), "add8_sat", r, jd)
    assert d["stopped"] == "step_limit_reached" and Loops.calls == 3 and d["final_cause"] == "bitstream_not_loaded"


def test_the_tool_is_read_only_and_confined_to_this_operator(xx):
    r, jd = xx

    class Pokes(Says):
        def start(self, goal, tool_schemas, system_prompt=None):
            assert [t["name"] for t in tool_schemas] == ["chain_evidence"]
            return Action("tool_calls", calls=[("delete_files", {}), ("chain_evidence", {"op": "relu8"}), ("chain_evidence", {"op": "add8_sat", "path": "C:/"})])

        def send_tool_results(self, results, force_final=False):
            self.all = results
            return Action("final", text=answer("bitstream_not_loaded"))
    llm = Pokes("")
    d = run_chain_debug_agent(llm, "add8_sat", r, jd)
    assert all("error" in res for _, res in llm.all) and d["steps"] == 3 and d["final_cause_source"] == "llm_validated"


def test_blind_mode_hides_the_rules_from_the_llm_but_not_from_the_validation(xx):
    r, jd = xx
    open_llm, blind_llm = Says(answer("bitstream_not_loaded")), Says(answer("bitstream_not_loaded"))
    run_chain_debug_agent(open_llm, "add8_sat", r, jd)
    d = run_chain_debug_agent(blind_llm, "add8_sat", r, jd, blind=True)
    assert open_llm.seen["rule_based_candidates"] == ["bitstream_not_loaded"] and "rule_based_candidates" not in blind_llm.seen
    assert blind_llm.seen["sim_fabric_outputs_unknown"] is True and d["final_cause_source"] == "llm_validated"
    assert "'x' means UNKNOWN" in open_llm.prompt and "bitstream_not_loaded:" in open_llm.prompt and "silicon" in open_llm.prompt


def test_an_llm_that_answers_without_looking_is_still_checked(xx):
    r, jd = xx
    d = run_chain_debug_agent(Says(answer("windows_memory_low"), ask=False), "add8_sat", r, jd)
    assert d["steps"] == 0 and d["final_cause"] == "bitstream_not_loaded" and "rejected" in d["final_cause_source"]


# ------------------------------------------------------------ the command
def write_report(results):
    cd.REPORT.parent.mkdir(parents=True, exist_ok=True)
    cd.REPORT.write_text(json.dumps({"results": results}))


def test_load_result_reads_one_operator(xx):
    r, _ = xx
    assert cd.load_result("add8_sat") is None
    write_report([r])
    assert cd.load_result("add8_sat")["verdict"] == "FAIL" and cd.load_result("relu8") is None


# ====================================================================================================
# test_agent_harness.py: The agents' harness (OpenAI's Agents SDK, models through OpenRouter) and its end-of-turn check, tested OFFLINE with a
# ====================================================================================================
try:
    import agents as sdk
except ImportError:
    sdk = None
_mark_agent_harness_0 = pytest.mark.skipif(sdk is None, reason='agents is not installed')


KEYS = ("cause_id", "confidence", "explanation", "proposed_fix", "next_check")


@pytest.fixture(autouse=True)
def _fresh_skips():
    h.reset_skipped()
    yield
    h.reset_skipped()


@_mark_agent_harness_0
def test_errors_are_classified():
    assert h.classify(403, "", "Key limit exceeded (weekly limit). $233.80 of $50.00 used") == "billing"   # a real one
    assert h.classify(503) == "busy" and h.classify(500) == "busy" and h.classify(None) == "busy"
    assert h.classify(429, "rate_limit_exceeded") == "quota" and h.classify(429, "insufficient_quota") == "billing"
    assert h.classify(404, "model_not_found") == "missing"
    assert h.classify(401, "invalid_api_key") == "auth" and h.classify(403) == "auth"
    assert h.classify(400, "invalid_request_error") == "other"
    real = "Request blocked by content filter: Content filter redaction would produce invalid tool call arguments"  # run #33
    assert h.classify(403, "", real) == "filtered" and h.classify(403, "", "Forbidden") == "auth"


@_mark_agent_harness_0
def test_cost_estimate():
    assert h.estimate_usd("openai/gpt-5.6-luna", 1_000_000, 1_000_000) == 0.20 + 1.20
    assert h.estimate_usd("gpt-5.6-luna", 1_000_000, 0) == 0.20                # OpenAI's own name works too
    assert h.estimate_usd("some-new-model", 10, 10) == (10 * 5.0 + 10 * 30.0) / 1e6   # unknown price: costed high


# ------------------------------------------------------------------ the end-of-turn check itself (pure code)
@_mark_agent_harness_0
def test_the_json_answer_check():
    chk = lambda text, used, allowed={"x", "unknown"}: h.check_json_answer(text, used, first_tool="ev", keys=("a", "b"),
                                                                            field_name="a", allowed=allowed)
    assert "Call ev first" in chk('{"a": "x", "b": 1}', [])
    assert "ONLY one JSON object" in chk("the fabric is broken", ["ev"])
    assert "ONLY one JSON object" in chk('["x"]', ["ev"])
    assert "missing: b" in chk('{"a": "x"}', ["ev"])
    assert "not allowed" in chk('{"a": "cosmic_rays", "b": 1}', ["ev"]) and "'unknown'" in chk('{"a": "y", "b": 1}', ["ev"])
    assert "'unknown'" not in chk('{"a": "y", "b": 1}', ["ev"], allowed={"x"})
    assert chk('Here it is: {"a": "x", "b": 1}', ["ev"]) is None


@_mark_agent_harness_0
def test_model_order(monkeypatch):
    monkeypatch.delenv("BM_LLM_MODEL", raising=False)
    monkeypatch.delenv("BM_LLM_FALLBACKS", raising=False)
    assert h.OpenRouter().models() == [h.DEFAULT_MODEL, *h.DEFAULT_FALLBACKS]
    assert h.DEFAULT_MODEL == "qwen/qwen3-coder" and h.estimate_usd(h.DEFAULT_MODEL, 1_000_000, 0) == 0.30
    monkeypatch.setenv("BM_LLM_MODEL", "m1")
    monkeypatch.setenv("BM_LLM_FALLBACKS", "m2, m1 ,m3")
    assert h.OpenRouter().models() == ["m1", "m2", "m3"]
    assert h.OpenRouter(model="a", fallbacks=("b",)).models() == ["a", "b"]


@_mark_agent_harness_0
def test_spending_cap_setting(monkeypatch):
    monkeypatch.delenv("BM_LLM_MAX_USD", raising=False)
    assert h.OpenRouter().budget() == h.DEFAULT_MAX_USD
    monkeypatch.setenv("BM_LLM_MAX_USD", "0.25")
    assert h.OpenRouter().budget() == 0.25 and h.OpenRouter(max_usd=2).budget() == 2


# ------------------------------------------------------------------ the real harness with a stand-in model


@pytest.fixture
def xx__agent_harness(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    d = tmp_path / "reports" / "fab_jobs" / "add8_sat"
    d.mkdir(parents=True)
    (d / "add8_sat_fab.bin").write_bytes(b"\x01" * 12024)
    (d / "sim_console.log").write_text(REAL_XX_LOG)
    return result("sim", "fail", "500 numpy mismatch(es), 500 rtl mismatch(es) in 500 vectors"), d.parent


def chain(script_answers, model="fake"):
    """A model that asks for the evidence once, then gives the scripted replies in order (the last one repeats)."""
    def script(messages, request):
        if "chain_evidence" not in calls_so_far(messages):
            return ("tool", "chain_evidence", {"op": "add8_sat"})
        n = len(texts_so_far(messages))
        return ("text", script_answers[min(n, len(script_answers) - 1)])
    return script


@_mark_agent_harness_0
def test_only_our_tool_and_a_contract_breaking_reply_is_sent_back(xx__agent_harness):
    r, jd = xx__agent_harness
    with FakeModel(chain(["I think the fabric is broken, sorry.", answer("bitstream_not_loaded")])) as fm:
        d = run_chain_debug_agent(h.OpenRouter(model="fake", base_url=fm.url), "add8_sat", r, jd)
    assert fm.tools_offered() == ["chain_evidence"]              # none of the SDK's own file / shell / web tools
    assert d["end_of_turn_sendbacks"] == 1 and d["steps"] == 1 and d["model"] == "fake"
    assert d["final_cause"] == "bitstream_not_loaded" and d["final_cause_source"] == "llm_validated" and d["validated"]
    sent_back = [m for m in fm.all_chat() if m["role"] == "user" and "ONLY one JSON object" in str(m.get("content"))]
    assert sent_back, "the end-of-turn check's reason must reach the model"


@_mark_agent_harness_0
def test_an_off_menu_cause_is_sent_back(xx__agent_harness):
    r, jd = xx__agent_harness
    with FakeModel(chain([answer("cosmic_rays"), answer("bitstream_not_loaded")])) as fm:
        d = run_chain_debug_agent(h.OpenRouter(model="fake", base_url=fm.url), "add8_sat", r, jd)
    assert d["end_of_turn_sendbacks"] == 1 and d["final_cause_source"] == "llm_validated"


@_mark_agent_harness_0
def test_code_still_decides_whether_the_evidence_supports_the_cause(xx__agent_harness):
    r, jd = xx__agent_harness
    with FakeModel(chain([answer("pins_not_connected")])) as fm:       # on the menu, keeps the contract, but wrong
        d = run_chain_debug_agent(h.OpenRouter(model="fake", base_url=fm.url), "add8_sat", r, jd)
    assert d["end_of_turn_sendbacks"] == 0
    assert d["final_cause"] == "bitstream_not_loaded" and d["final_cause_source"] == "rules_fallback (llm claim rejected)"


@_mark_agent_harness_0
def test_send_backs_are_limited_then_the_rules_answer(xx__agent_harness):
    r, jd = xx__agent_harness
    with FakeModel(chain(["still thinking"])) as fm:
        d = run_chain_debug_agent(h.OpenRouter(model="fake", base_url=fm.url), "add8_sat", r, jd)
    assert d["end_of_turn_sendbacks"] == 2 and d["validation"]["json_ok"] is False
    assert d["final_cause"] == "bitstream_not_loaded" and d["final_cause_source"] == "rules_fallback (no usable llm answer)"


def busy_then(script, busy=("busy",)):
    def s(messages, request):
        if request.get("model") in busy:
            return ("http", 503, {"error": {"message": "overloaded", "type": "server_error"}})
        return script(messages, request)
    return s


@_mark_agent_harness_0
def test_a_busy_model_falls_back_to_the_next(xx__agent_harness):
    r, jd = xx__agent_harness
    with FakeModel(busy_then(chain([answer("bitstream_not_loaded")]))) as fm:
        d = run_chain_debug_agent(h.OpenRouter(model="busy", fallbacks=("fake",), base_url=fm.url, api_retries=0), "add8_sat", r, jd)
    assert d["model"] == "fake" and d["final_cause_source"] == "llm_validated"
    assert {req["model"] for req in fm.requests} == {"busy", "fake"}


@_mark_agent_harness_0
def test_every_model_busy_means_the_rules_answer(xx__agent_harness):
    r, jd = xx__agent_harness
    with FakeModel(busy_then(chain([answer("bitstream_not_loaded")]), busy=("busy", "busy2"))) as fm:
        d = run_chain_debug_agent(h.OpenRouter(model="busy", fallbacks=("busy2",), base_url=fm.url, api_retries=0), "add8_sat", r, jd)
    assert d["stopped"] == "llm_unavailable" and "busy" in d["llm_error"]
    assert d["final_cause"] == "bitstream_not_loaded" and d["final_cause_source"] == "rules_fallback (llm unavailable)"


FILTERED = {"error": {"message": "Request blocked by content filter: Content filter redaction would produce invalid tool "
                                 "call arguments", "code": 403}}


@_mark_agent_harness_0
def test_a_content_filter_refusal_is_retried_once_then_the_next_model(xx__agent_harness):
    """GitHub run #33: OpenRouter answered 403 "blocked by content filter" and A2 crashed. Now: same model once more,
    then the next model, and with none left the agent's code answers; the run never crashes."""
    r, jd = xx__agent_harness
    seen = {"n": 0}
    good = chain([answer("bitstream_not_loaded")])

    def once_filtered(messages, request):
        if request["model"] == "fake" and seen["n"] == 0:
            seen["n"] += 1
            return ("http", 403, FILTERED)
        return good(messages, request)
    with FakeModel(once_filtered) as fm:
        d = run_chain_debug_agent(h.OpenRouter(model="fake", base_url=fm.url, api_retries=0), "add8_sat", r, jd)
    assert d["final_cause_source"] == "llm_validated" and seen["n"] == 1

    always = lambda messages, request: ("http", 403, FILTERED)
    with FakeModel(always) as fm:
        d = run_chain_debug_agent(h.OpenRouter(model="fake", fallbacks=("fake2",), base_url=fm.url, api_retries=0), "add8_sat", r, jd)
    assert d["stopped"] == "llm_unavailable" and "content filter" in d["llm_error"]
    assert 'OpenRouter: "Request blocked by content filter: Content filter redaction' in d["llm_error"]   # its own words
    assert d["final_cause"] == "bitstream_not_loaded" and d["final_cause_source"] == "rules_fallback (llm unavailable)"
    assert [req["model"] for req in fm.requests].count("fake") == 2 and "fake2" in {req["model"] for req in fm.requests}


@_mark_agent_harness_0
def test_the_host_that_refused_is_skipped_on_the_retry_and_after(xx__agent_harness, monkeypatch):
    """The complete fix: OpenRouter names the host that refused (error.metadata.provider_name). The retry asks OpenRouter
    to skip it (request body provider.ignore), later requests skip it too, and BM_LLM_IGNORE_PROVIDERS skips hosts from
    the start. Like OpenRouter, the fake model refuses only while that host is allowed."""
    monkeypatch.delenv("BM_LLM_IGNORE_PROVIDERS", raising=False)
    r, jd = xx__agent_harness
    good = chain([answer("bitstream_not_loaded")])
    body = {"error": {"code": 403, "message": FILTERED["error"]["message"],
                      "metadata": {"provider_name": "HostA", "reasons": ["output flagged"], "flagged_input": "module x" * 30}}}

    def host_a_filters(messages, request):
        if "HostA" not in ((request.get("provider") or {}).get("ignore") or []):
            return ("http", 403, body)
        return good(messages, request)
    with FakeModel(host_a_filters) as fm:
        d = run_chain_debug_agent(h.OpenRouter(model="fake", base_url=fm.url, api_retries=0), "add8_sat", r, jd)
    assert d["final_cause_source"] == "llm_validated"
    assert "provider" not in fm.requests[0] and fm.requests[-1]["provider"] == {"ignore": ["HostA"]}
    assert h.ignored_providers() == ["HostA"]
    with FakeModel(host_a_filters) as fm:                   # the same process later: HostA skipped from the first request
        run_chain_debug_agent(h.OpenRouter(model="fake", base_url=fm.url, api_retries=0), "add8_sat", r, jd)
    assert all(req["provider"] == {"ignore": ["HostA"]} for req in fm.requests)

    h.reset_skipped()
    monkeypatch.setenv("BM_LLM_IGNORE_PROVIDERS", "HostA, HostB")
    with FakeModel(host_a_filters) as fm:
        d = run_chain_debug_agent(h.OpenRouter(model="fake", base_url=fm.url, api_retries=0), "add8_sat", r, jd)
    assert d["final_cause_source"] == "llm_validated" and fm.requests[0]["provider"] == {"ignore": ["HostA", "HostB"]}


@_mark_agent_harness_0
def test_unnamed_refusals_rotate_through_the_models_hosts(xx__agent_harness, monkeypatch):
    """GitHub, 2026-12-02: OpenRouter refused A2 twice and named no host. Now the model's hosts are read from OpenRouter
    (/models/{model}/endpoints, free) and tried one at a time (provider.only + allow_fallbacks false)."""
    monkeypatch.delenv("BM_LLM_IGNORE_PROVIDERS", raising=False)
    r, jd = xx__agent_harness
    good = chain([answer("bitstream_not_loaded")])

    def only_host_c_answers(messages, request):        # like OpenRouter: hosts a and b filter, host c does not
        if (request.get("provider") or {}).get("only") != ["c/fp8"]:
            return ("http", 403, FILTERED)
        return good(messages, request)
    hosts = {"q/coder": ["a/fp8", "b/fp8", "c/fp8"]}
    with FakeModel(only_host_c_answers, hosts=hosts) as fm:
        d = run_chain_debug_agent(h.OpenRouter(model="q/coder", base_url=fm.url, api_retries=0), "add8_sat", r, jd)
    assert d["final_cause_source"] == "llm_validated"
    tried = [(req.get("provider") or {}).get("only") for req in fm.requests if req.get("messages")]
    assert tried[0] is None and ["a/fp8"] in tried and ["b/fp8"] in tried and tried[-1] == ["c/fp8"]
    assert all(req["provider"]["allow_fallbacks"] is False for req in fm.requests if (req.get("provider") or {}).get("only"))

    with FakeModel(lambda m, req: ("http", 403, FILTERED), hosts=hosts) as fm:     # every host refuses
        d = run_chain_debug_agent(h.OpenRouter(model="q/coder", base_url=fm.url, api_retries=0), "add8_sat", r, jd)
    assert d["stopped"] == "llm_unavailable" and "every host tried refused" in d["llm_error"]
    assert d["final_cause_source"] == "rules_fallback (llm unavailable)"
    assert len([req for req in fm.requests if req.get("messages")]) == 4             # first try + 3 hosts, then stop


@_mark_agent_harness_0
def test_refusal_details_are_read_from_the_error_body():
    class E(Exception):
        body = {"error": {"code": 403, "message": "m", "metadata": {"provider_name": "HostA", "reasons": ["r"],
                                                                    "flagged_input": "x" * 300, "other": 1}}}
    assert h.filter_details(E()) == {"provider_name": "HostA", "reasons": ["r"], "flagged_input": "x" * 100}
    assert h.filter_details(Exception()) == {} and h.provider_routing() in ({}, {"provider": {"ignore": h.ignored_providers()}})
    said = h.refusal_text(E())
    assert said == 'OpenRouter: "m", host HostA, reasons r, flagged text "' + "x" * 100 + '"'
    class Bare(Exception):
        body = {"error": {"code": 403, "message": "Request blocked by content filter"}}
    assert h.refusal_text(Bare()) == ('OpenRouter: "Request blocked by content filter", no host, reason or flagged text '
                                      'was given')


@_mark_agent_harness_0
def test_a_wrong_key_is_raised_not_hidden(xx__agent_harness):
    r, jd = xx__agent_harness
    bad = lambda messages, request: ("http", 401, {"error": {"message": "Incorrect API key", "code": "invalid_api_key"}})
    with FakeModel(bad) as fm, pytest.raises(Exception, match="401"):
        run_chain_debug_agent(h.OpenRouter(model="fake", fallbacks=("fake2",), base_url=fm.url, api_retries=0), "add8_sat", r, jd)


@_mark_agent_harness_0
def test_no_key_is_a_clear_error(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        h.converse(h.OpenRouter(), "s", "t", [], None)


EVIDENCE = {"name": "chain_evidence", "description": "Stand-in evidence tool.",
            "input_schema": {"type": "object", "properties": {"op": {"type": "string"},
                                                              "detail": {"type": "object", "properties": {"lines": {"type": "integer"}}}}}}


@_mark_agent_harness_0
def test_the_tool_log_and_the_schema_reaches_the_model_unchanged(xx__agent_harness, tmp_path):
    r, jd = xx__agent_harness
    log_path, calls = tmp_path / "log.jsonl", []
    with FakeModel(chain(["no", answer("bitstream_not_loaded")])) as fm:
        run = h.converse(h.OpenRouter(model="fake", base_url=fm.url), "system", "task op=add8_sat", [EVIDENCE],
                         lambda name, args: calls.append((name, args)) or {"op": args.get("op")}, log=h.jsonl_logger(log_path),
                         end_check=lambda text, used: h.check_json_answer(text, used, first_tool="chain_evidence", keys=KEYS,
                                                                         field_name="cause_id", allowed={"bitstream_not_loaded"}))
    kinds = [json.loads(line)["kind"] for line in log_path.read_text().splitlines()]
    assert kinds[0] == "start" and "tool" in kinds and kinds.count("end_of_turn") == 2
    assert calls == [("chain_evidence", {"op": "add8_sat"})] and run["continues"] == 1 and run["stopped"] == "finished"
    (offered,) = [t["function"] for t in fm.requests[0]["tools"] if t["function"]["name"] == "chain_evidence"]
    assert offered["parameters"] == EVIDENCE["input_schema"]          # objects too: the schema goes to the model as it is
    assert fm.requests[0]["messages"][0] == {"role": "system", "content": "system"}   # our system prompt reaches the model
    assert run["tokens"] == {"input": 10 * len(fm.requests), "output": 5 * len(fm.requests)}
    assert {req.get("max_tokens") for req in fm.requests} == {h.DEFAULT_MAX_TOKENS}    # OpenRouter reserves credit for it
    assert run["text"] == answer("bitstream_not_loaded")               # the accepted reply only, not every reply joined


def failing(script, models, status, message, code_for=None):
    code_for = code_for or {404: "model_not_found", 429: "rate_limit_exceeded"}

    def s(messages, request):
        if request.get("model") in models:
            return ("http", status, {"error": {"message": message, "code": code_for.get(status)}})
        return script(messages, request)
    return s


@_mark_agent_harness_0
def test_a_model_that_does_not_exist_is_skipped_for_the_rest_of_the_run(xx__agent_harness):
    r, jd = xx__agent_harness
    with FakeModel(failing(chain([answer("bitstream_not_loaded")]), {"gone"}, 404, "model: gone")) as fm:
        spec = h.OpenRouter(model="gone", fallbacks=("fake",), base_url=fm.url, api_retries=0)
        first = run_chain_debug_agent(spec, "add8_sat", r, jd)
        asked = sum(req.get("model") == "gone" for req in fm.requests)
        second = run_chain_debug_agent(spec, "add8_sat", r, jd)
    assert first["model"] == second["model"] == "fake" and first["final_cause_source"] == second["final_cause_source"] == "llm_validated"
    assert asked >= 1 and sum(req.get("model") == "gone" for req in fm.requests) == asked      # not asked again


@_mark_agent_harness_0
def test_used_up_credit_stops_at_once(xx__agent_harness):
    r, jd = xx__agent_harness
    with FakeModel(failing(chain([answer("bitstream_not_loaded")]), {"a", "b"}, 402,
                           "Insufficient credits. Add more using https://openrouter.ai/credits")) as fm:
        d = run_chain_debug_agent(h.OpenRouter(model="a", fallbacks=("b",), base_url=fm.url, api_retries=0, groq_fallback=False),
                                  "add8_sat", r, jd)
    assert {req["model"] for req in fm.requests} == {"a"}                  # the other model uses the same credit: not asked
    assert d["stopped"] == "llm_unavailable" and "credit used up" in d["llm_error"]
    assert d["final_cause_source"] == "rules_fallback (llm unavailable)"


@_mark_agent_harness_0
def test_when_no_model_is_left_the_rules_answer(xx__agent_harness):
    r, jd = xx__agent_harness
    with FakeModel(failing(chain([answer("bitstream_not_loaded")]), {"a", "b"}, 429, "rate limit")) as fm:
        d = run_chain_debug_agent(h.OpenRouter(model="a", fallbacks=("b",), base_url=fm.url, api_retries=0), "add8_sat", r, jd)
    assert d["stopped"] == "llm_unavailable" and "rate limit" in d["llm_error"]
    assert d["final_cause"] == "bitstream_not_loaded" and d["final_cause_source"] == "rules_fallback (llm unavailable)"


# ------------------------------------------------------------------ the small fallback loop and Groq as the last resort
class _Replying:
    """A stand-in for Groq in plain_loop: asks for the evidence, then gives the scripted replies; it can take the
    end-of-turn check's reply (send_text), like GroqLLM."""
    model_used = "groq-test"

    def __init__(self, replies):
        self.replies, self.texts_received = list(replies), []

    def start(self, goal, schemas, system_prompt=None):
        from x2c.agents.llm import Action
        return Action("tool_calls", calls=[("chain_evidence", {"op": "add8_sat"})])

    def send_tool_results(self, results, force_final=False):
        return self._next()

    def send_text(self, text):
        self.texts_received.append(text)
        return self._next()

    def _next(self):
        from x2c.agents.llm import Action
        return Action("final", text=self.replies.pop(0) if len(self.replies) > 1 else self.replies[0])


@_mark_agent_harness_0
def test_plain_loop_applies_the_same_end_of_turn_check(xx__agent_harness):
    r, jd = xx__agent_harness
    groq = _Replying(["no idea", answer("bitstream_not_loaded")])
    d = run_chain_debug_agent(groq, "add8_sat", r, jd)
    assert d["end_of_turn_sendbacks"] == 1 and "ONLY one JSON object" in groq.texts_received[0]
    assert d["final_cause_source"] == "llm_validated" and d["model"] == "groq-test"


@_mark_agent_harness_0
def test_the_no_model_stand_ins_behave_as_before(xx__agent_harness):
    from x2c.agents.debug import MockChainDebugLLM
    r, jd = xx__agent_harness
    d = run_chain_debug_agent(MockChainDebugLLM(), "add8_sat", r, jd)
    assert d["end_of_turn_sendbacks"] == 0 and d["model"] is None and d["final_cause"] == "bitstream_not_loaded"


@_mark_agent_harness_0
def test_groq_is_the_last_resort_when_no_model_is_left(xx__agent_harness, monkeypatch):
    import x2c.agents.llm as llm_client
    r, jd = xx__agent_harness
    monkeypatch.setenv("GROQ_API_KEY", "test")
    monkeypatch.setattr(llm_client, "GroqLLM", lambda *a, **k: _Replying([answer("bitstream_not_loaded")]))
    with FakeModel(failing(chain([answer("bitstream_not_loaded")]), {"a", "b"}, 429, "rate limit")) as fm:
        d = run_chain_debug_agent(h.OpenRouter(model="a", fallbacks=("b",), base_url=fm.url, api_retries=0), "add8_sat", r, jd)
    assert d["model"] == "groq:groq-test" and d["final_cause_source"] == "llm_validated" and d["llm_error"] is None


@_mark_agent_harness_0
@pytest.mark.parametrize("why", ["no_groq_key", "groq_fallback_off"])
def test_without_groq_the_rules_answer(xx__agent_harness, monkeypatch, why):
    import x2c.agents.llm as llm_client
    r, jd = xx__agent_harness
    if why == "no_groq_key":
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
    else:
        monkeypatch.setenv("GROQ_API_KEY", "test")
    monkeypatch.setattr(llm_client, "GroqLLM", lambda *a, **k: pytest.fail("Groq must not be used"))
    with FakeModel(failing(chain([answer("bitstream_not_loaded")]), {"a"}, 429, "rate limit")) as fm:
        spec = h.OpenRouter(model="a", fallbacks=(), base_url=fm.url, api_retries=0, groq_fallback=(why != "groq_fallback_off"))
        spec.fallbacks = ("a",)                       # only one model
        d = run_chain_debug_agent(spec, "add8_sat", r, jd)
    assert d["stopped"] == "llm_unavailable" and d["final_cause_source"] == "rules_fallback (llm unavailable)"


@_mark_agent_harness_0
def test_the_spending_cap_stops_a_task_and_the_rules_answer(xx__agent_harness):
    r, jd = xx__agent_harness
    with FakeModel(chain(["not json", answer("bitstream_not_loaded")])) as fm:
        d = run_chain_debug_agent(h.OpenRouter(model="openai/gpt-5.6-luna", base_url=fm.url, max_usd=0.000001), "add8_sat", r, jd)
    assert len(fm.requests) == 1                                             # stopped after the first model call
    assert d["stopped"] == "budget_reached" and d["final_cause"] == "bitstream_not_loaded"
    assert d["cost_usd"] > 0.000001


@_mark_agent_harness_0
def test_the_key_spending_limit_ends_the_run_and_the_rules_answer(xx__agent_harness):
    r, jd = xx__agent_harness
    limit = lambda messages, request: ("http", 403, {"error": {"message": "Key limit exceeded (weekly limit).", "code": 403}})
    with FakeModel(limit) as fm:
        d = run_chain_debug_agent(h.OpenRouter(model="a", fallbacks=("b",), base_url=fm.url, api_retries=0, groq_fallback=False),
                                  "add8_sat", r, jd)
    assert {req["model"] for req in fm.requests} == {"a"} and "spending limit" in d["llm_error"]
    assert d["final_cause_source"] == "rules_fallback (llm unavailable)"


@_mark_agent_harness_0
def test_the_price_comes_from_openrouters_list_for_any_model(xx__agent_harness):
    r, jd = xx__agent_harness
    with FakeModel(chain([answer("bitstream_not_loaded")]), prices={"vendor/new-model": (3.0, 15.0)}) as fm:
        d = run_chain_debug_agent(h.OpenRouter(model="vendor/new-model", base_url=fm.url), "add8_sat", r, jd)
    n = len(fm.requests)
    assert h.price_of("vendor/new-model") == (3.0, 15.0)
    assert d["cost_usd"] == round((10 * n * 3.0 + 5 * n * 15.0) / 1e6, 6)


@_mark_agent_harness_0
def test_a_model_with_no_known_price_is_costed_high_so_the_cap_still_works(xx__agent_harness):
    r, jd = xx__agent_harness
    with FakeModel(chain(["not json", answer("bitstream_not_loaded")])) as fm:
        d = run_chain_debug_agent(h.OpenRouter(model="mystery", base_url=fm.url, max_usd=0.0001), "add8_sat", r, jd)
    assert d["stopped"] == "budget_reached" and d["cost_usd"] >= 0.0001


# ====================================================================================================
# test_eval_agents.py: x2c eval agents: runs A1-A4 one after another and collects one table. Here each agent command is replaced by a stand-in
# ====================================================================================================
REPORTS = {
    "eval a1": ("eval_a1_summary.json", {"graphs": 4, "legal_plans": 4, "scored": 4, "as_fast_as_code": 3, "beats_code": 0, "down": 0, "cost_usd": 0.004}),
    "agent a2": ("rtl_agent_report.json", [{"verified": True, "attempts": 1, "cost_usd": 0.002},
                                           {"verified": True, "attempts": 2, "cost_usd": 0.003},
                                           {"verified": False, "attempts": 4, "cost_usd": 0.005}]),
    "agent a2 bench": ("rtl_bench_report.json", [{"verified": True, "attempts": 1, "suite": "bench", "cost_usd": 0.001}] * 3),
    "eval a3": ("eval_a3_summary.json", {"bugs": 12, "system_correct": 12, "raw_correct": 11, "answered": 12,
                                         "wrong_specific": 0, "cost_usd": 0.05}),
    "eval a4": ("eval_a4_summary.json", {"bugs": 13, "either_detected": 13, "only_generated": ["a", "b", "c"], "specs": 7,
                                         "cost_usd": 0.01}),
}


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    calls = []

    def fake_step(args):
        calls.append(args)
        name = " ".join(args[:2]) + (" bench" if "bench" in args else "")
        if name == "eval a4":
            return 1                                     # crashed before writing its summary
        file, data = REPORTS[name]
        (tmp_path / "reports").mkdir(exist_ok=True)
        (tmp_path / "reports" / file).write_text(json.dumps(data))
        return 1 if name == "agent a2" else 0          # x2c agent a2 exits 1 when an operator is not verified
    monkeypatch.setattr(ea, "run_step", fake_step)
    return tmp_path, calls


def test_one_table_with_every_result_and_the_total(project, capsys, monkeypatch):
    tmp, calls = project
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    (tmp / "reports").mkdir()
    (tmp / "reports" / "eval_a4_summary.json").write_text(json.dumps(REPORTS["eval a4"][1]))   # an OLD run's numbers
    code = ea.main_eval_agents(["--llm", "openrouter", "--model", "openai/gpt-5.6-terra"])
    out = capsys.readouterr().out
    assert code == 1                                                   # not every agent passed
    assert [c[:2] for c in calls] == [["eval", "a1"], ["agent", "a2"], ["agent", "a2"], ["eval", "a3"], ["eval", "a4"]]
    assert calls[1][2:4] == ["--out-dir", "reports/agents/operators"]           # the hardware folder is never changed
    assert calls[2][2:6] == ["--suite", "bench", "--out-dir", "reports/agents/bench"]
    assert all(c[-4:] == ["--llm", "openrouter", "--model", "openai/gpt-5.6-terra"] for c in calls)
    assert "USES YOUR API KEY" in out
    assert "legal plan" in out and "2/3 operators verified (7 submissions) [exit code 1]" in out
    assert "system 12/12; LLM 11/12" in out and "3/3 designs verified (3 submissions)" in out
    assert "A4" in out and "FAILED (exit code 1" in out                # the old summary was removed, never reused
    summary = json.loads((tmp / "reports" / "agents" / "summary.json").read_text())
    assert summary["total_cost_usd"] == pytest.approx(0.004 + 0.010 + 0.003 + 0.05)
    assert "$0.067" in out and (tmp / "reports" / "agents" / "REPORT.md").is_file()


def test_skip_and_no_model(project, capsys):
    tmp, calls = project
    assert ea.main_eval_agents(["--skip", "a2,a2b,a4"]) == 0
    assert [c[:2] for c in calls] == [["eval", "a1"], ["eval", "a3"]] and all("mock" in c for c in calls)
    assert "free" in capsys.readouterr().out


def test_a_missing_key_stops_before_anything_runs(project, monkeypatch):
    tmp, calls = project
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="OPENROUTER_API_KEY"):
        ea.main_eval_agents(["--llm", "openrouter"])
    assert calls == []


def test_repeat_gives_each_runs_score_the_mean_and_the_range(tmp_path, monkeypatch, capsys):
    """A model answers differently each run: --repeat 3 runs everything 3 times and reports every score, the total, the
    rate and the range. A run where an agent wrote no report counts as failed (-) and is left out of the total."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    run = {"n": 0}
    a2_verified = [3, 2, 4]

    def fake_step(args):
        name = " ".join(args[:2])
        if name == "eval a1":
            run["n"] += 1
        i = run["n"] - 1
        (tmp_path / "reports").mkdir(exist_ok=True)
        if name == "eval a1":
            data = {"graphs": 4, "legal_plans": 4, "scored": 4, "as_fast_as_code": 4, "beats_code": 1, "down": 0, "cost_usd": 0.01}
        elif name == "agent a2":
            data = [{"verified": k < a2_verified[i], "attempts": 1, "cost_usd": 0.002} for k in range(4)]
        elif name == "eval a3":
            if i == 1:
                return 1                                   # this run crashed before its summary
            data = {"bugs": 12, "system_correct": 12, "raw_correct": [11, 0, 10][i], "answered": 12,
                    "wrong_specific": 1, "cost_usd": 0.03}
        else:
            data = {"bugs": 13, "either_detected": 13, "generated_detected": [13, 12, 13][i], "only_generated": ["x"],
                    "specs": 8, "cost_usd": 0.003}
        file = {"eval a1": "eval_a1_summary.json", "agent a2": "rtl_agent_report.json", "eval a3": "eval_a3_summary.json",
                "eval a4": "eval_a4_summary.json"}[name]
        (tmp_path / "reports" / file).write_text(json.dumps(data))
        return 0
    monkeypatch.setattr(ea, "run_step", fake_step)
    code = ea.main_eval_agents(["--llm", "openrouter", "--model", "qwen/qwen3-coder", "--repeat", "3", "--skip", "a2b"])
    out = capsys.readouterr().out
    assert code == 1 and run["n"] == 3                                   # one A3 run failed
    assert "3 runs, so about 3x the cost" in out and "run 3/3" in out and "across 3 runs" in out
    s = json.loads((tmp_path / "reports" / "agents" / "summary.json").read_text())
    st = {x["agent"]: x for x in s["across_runs"]}
    assert st["A2"]["each_run"] == [[3, 4], [2, 4], [4, 4]] and st["A2"]["total"] == [9, 12] and st["A2"]["rate"] == 0.75
    assert (st["A2"]["min_rate"], st["A2"]["max_rate"]) == (0.5, 1.0) and "9/12" in out and "75%" in out and "50%-100%" in out
    assert st["A3"]["each_run"] == [[11, 12], None, [10, 12]] and st["A3"]["total"] == [21, 24] and st["A3"]["failed_runs"] == 1
    assert "11/12 - 10/12" in out and st["A2"]["runs_hit_by_outage"] == 0
    assert st["A4"]["each_run"] == [[13, 13], [12, 13], [13, 13]]
    assert s["total_cost_usd"] == pytest.approx(3 * (0.01 + 0.008 + 0.003) + 2 * 0.03)
    hist = sorted((tmp_path / "reports" / "agents" / "history").iterdir())
    assert [p.suffix for p in hist] == [".json", ".md"] and "qwen-qwen3-coder" in hist[0].name


def test_every_report_is_also_kept_in_history(project, monkeypatch):
    """REPORT.md always holds the latest run; history/ keeps a copy of every run, so a later run never loses one."""
    tmp, calls = project
    ea.main_eval_agents(["--skip", "a2,a4"])
    ea.main_eval_agents(["--skip", "a2,a4"])                                         # same second: the name gets a suffix
    md = sorted(p.name for p in (tmp / "reports" / "agents" / "history").glob("*.md"))
    assert len(md) == 2 and all("mock" in n for n in md)


def test_repeat_must_be_sensible(project):
    with pytest.raises(SystemExit, match="between 1 and 10"):
        ea.main_eval_agents(["--repeat", "0"])
    with pytest.raises(SystemExit, match="between 1 and 10"):
        ea.main_eval_agents(["--repeat", "11"])


def test_the_report_names_the_model_really_used(project, monkeypatch, capsys):
    """Without --model each agent uses its own model: the output and summary name them (not 'the default')."""
    tmp, calls = project
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    monkeypatch.delenv("BM_LLM_MODEL", raising=False)
    from x2c.agents.llm import AGENT_MODELS
    ea.main_eval_agents(["--llm", "openrouter", "--skip", "a2,a4", "--no-probe"])
    out = capsys.readouterr().out
    assert "model: per-agent via openrouter" in out and f"A2 {AGENT_MODELS['A2']}" in out
    assert [p for p in (tmp / "reports" / "agents" / "history").glob("*_per-agent.md")]
    summary = json.loads((tmp / "reports" / "agents" / "summary.json").read_text())
    assert summary["model"] == "per-agent" and summary["agent_models"] == AGENT_MODELS
    monkeypatch.setenv("BM_LLM_MODEL", "x/one-for-all")
    ea.main_eval_agents(["--llm", "openrouter", "--skip", "a2,a4", "--no-probe"])
    assert "model: x/one-for-all via openrouter" in capsys.readouterr().out


def test_each_agent_gets_its_own_model(monkeypatch):
    """AGENT_MODELS picks the model per agent; --model, BM_LLM_MODEL and BM_LLM_MODEL_A2 override in that order."""
    import x2c.agents.llm as h
    for k in ("BM_LLM_MODEL", "BM_LLM_FALLBACKS", "BM_LLM_MODEL_A2", "BM_LLM_MAX_TOKENS"):
        monkeypatch.delenv(k, raising=False)
    assert h.OpenRouter(agent="A2").models() == ["openai/gpt-oss-120b", "nvidia/nemotron-3-ultra-550b-a55b"]   # run 15
    assert h.OpenRouter(agent="A4").models() == ["qwen/qwen3-coder", "openai/gpt-oss-120b"]   # proof runs: 29/29 vs 28/29
    assert h.OpenRouter(agent="A3").models()[0] == h.AGENT_MODELS["A3"]
    assert h.OpenRouter().models()[0] == h.DEFAULT_MODEL                       # no agent: as before
    assert h.OpenRouter(agent="A2").output_limit("nvidia/nemotron-3-ultra-550b-a55b") == 16000   # nemotron reasons first
    assert h.OpenRouter(agent="A3").output_limit(h.AGENT_MODELS["A3"]) == h.DEFAULT_MAX_TOKENS
    assert h.TEMPERATURE == 0                      # the pipeline and the model benchmark use the same setting
    monkeypatch.setenv("BM_LLM_MODEL_A2", "x/a2-only")
    assert h.OpenRouter(agent="A2").models()[0] == "x/a2-only" and h.OpenRouter(agent="A3").models()[0] == h.AGENT_MODELS["A3"]
    monkeypatch.setenv("BM_LLM_MODEL", "x/all")
    assert h.OpenRouter(agent="A3").models()[0] == "x/all"
    assert h.OpenRouter(model="x/named", agent="A2").models()[0] == "x/named"
    assert h.agent_models()["A2"] == "x/a2-only"


def test_a_service_outage_is_not_counted_as_a_wrong_answer(tmp_path, monkeypatch, capsys):
    """The real case from 2026-11-24: OpenRouter could not reach the model in runs 2 and 3. An operator the model never
    finished because of that is left out of the score (and counted as an outage); a run with no answer at all is 'down'."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    down = {"stopped": "llm_unavailable", "llm_error": "no model available: busy or not reachable", "cost_usd": 0}
    runs = [
        [{"verified": True, "attempts": 1, "stopped": "finished"}] * 4,                                    # 4/4
        [{"verified": True, "attempts": 1, "stopped": "finished"}] * 3 + [{"verified": False, "attempts": 3, **down}],
        [{"verified": True, "attempts": 1, "stopped": "finished"}] + [{"verified": False, "attempts": 0, **down}] * 3,
        [{"verified": False, "attempts": 0, **down}] * 4,                                                  # nothing answered
    ]
    n = {"i": -1}

    def fake_step(args):
        n["i"] += 1
        (tmp_path / "reports").mkdir(exist_ok=True)
        (tmp_path / "reports" / "rtl_agent_report.json").write_text(json.dumps(runs[n["i"]]))
        return 0 if n["i"] == 0 else 1
    monkeypatch.setattr(ea, "run_step", fake_step)
    ea.main_eval_agents(["--llm", "openrouter", "--skip", "a1,a2b,a3,a4", "--repeat", "4"])
    out = capsys.readouterr().out
    st = json.loads((tmp_path / "reports" / "agents" / "summary.json").read_text())["across_runs"][0]
    assert st["each_run"] == [[4, 4], [3, 3], [1, 1], "down"]               # outages left out, not counted as failures
    assert st["total"] == [8, 8] and st["rate"] == 1.0 and st["runs_hit_by_outage"] == 3
    assert "(6 submissions); 1 service down" in out and "(1 submissions); 3 service down" in out and "4/4 3/3 1/1 down" in out


def test_outages_in_a1_a3_a4_are_marked_down():
    import pathlib
    r = pathlib.Path("reports")
    assert ea.DOWN == "down"
    for reader, file, data in [
        (ea.read_a1, "mapping_plan.json", {"llm_plan_legal": False, "llm_error": "no model available", "final_source": "baseline"}),
        (ea.read_a3, "eval_a3_summary.json", {"bugs": 12, "system_correct": 12, "raw_correct": 0, "answered": 0,
                                              "wrong_specific": 0, "llm_down": 12}),
        (ea.read_a4, "eval_a4_summary.json", {"setup_error": "no valid specs were produced", "llm_error": "busy"}),
    ]:
        r.mkdir(exist_ok=True)
        (r / file).write_text(json.dumps(data))
        text, _, score = reader()
        assert score == "down" and "service down" in text, (file, text)


# ====================================================================================================
# test_mapping_harness.py: A1 (mapping + chip schedule) on OpenAI's Agents SDK with a stand-in for OpenRouter (no key, no BMsemi_Model): the
# ====================================================================================================
_mark_mapping_harness_0 = pytest.mark.skipif(importlib.util.find_spec('agents') is None or not _importable('agents'), reason='agents is not installed')


@pytest.fixture
def g_hw():
    h.reset_skipped()
    g, hw = mini(), load_hardware()
    assert has_chip(hw)
    return g, hw


def entries(g, hw, wrong=None):
    t = {n: v["target"] for n, v in propose_partition_baseline(g, hw)["assignments"].items()}
    if wrong:
        t[wrong] = "efpga"                                   # a matrix op on the fabric: the validator rejects it
    return t


def script_for(steps):
    """Each step: (tool, args) or ('say', text), in order; the last one repeats."""
    def s(messages, request):
        n = sum(1 for m in messages if m.get("role") == "assistant")
        kind, value = steps[min(n, len(steps) - 1)]
        return ("text", value) if kind == "say" else ("tool", kind, value)
    return s


@_mark_mapping_harness_0
def test_the_check_itself(g_hw):
    g, hw = g_hw
    s = _Session(g, hw)
    assert "describe_graph first" in end_check(s, [])
    assert "Call propose_assignment" in end_check(s, ["describe_graph"])
    s.propose_assignment(entries(g, hw, wrong="c0"))
    assert "validator rejected your last assignment" in end_check(s, ["describe_graph", "propose_assignment"])
    s.propose_assignment(entries(g, hw))
    assert "describe_schedule" in end_check(s, ["describe_graph", "propose_assignment"])
    s.propose_schedule([], "earliest_free")
    assert end_check(s, ["describe_graph", "propose_assignment", "propose_schedule"]) is None


@_mark_mapping_harness_0
def test_an_illegal_plan_and_a_missing_schedule_are_sent_back(g_hw, tmp_path):
    g, hw = g_hw
    steps = [("describe_graph", {}), ("propose_assignment", {"targets": entries(g, hw, wrong="c0")}), ("say", "Plan done."),
             ("propose_assignment", {"targets": entries(g, hw)}), ("say", "Legal plan."),
             ("describe_schedule", {}), ("propose_schedule", {"resident": [], "policy": "earliest_free"}), ("say", "Done.")]
    with FakeModel(script_for(steps)) as fm:
        out = run_mapping_agent(h.OpenRouter(model="fake", base_url=fm.url), g, hw, log_path=str(tmp_path / "l.jsonl"))
    assert fm.tools_offered() == ["describe_graph", "describe_schedule", "propose_assignment", "propose_schedule"]
    assert out["end_of_turn_sendbacks"] == 2 and out["model"] == "fake"
    assert out["llm_plan_legal"] and out["final_source"] == "llm_validated" and out["proposals"] == 2
    assert out["schedule"]["source"].startswith(("llm_validated", "code_best"))       # code still picks the faster schedule
    told = " ".join(str(m.get("content")) for m in fm.all_chat())
    assert "validator rejected your last assignment" in told and "Now call describe_schedule" in told


@_mark_mapping_harness_0
def test_malformed_arguments_are_answered_by_the_tool(g_hw, tmp_path):
    g, hw = g_hw
    steps = [("describe_graph", {}), ("propose_assignment", {"targets": ["c0 x2"]}), ("propose_assignment", {"targets": entries(g, hw)}),
             ("describe_schedule", {}), ("propose_schedule", {"resident": [], "tiles": "[[not a list"}),
             ("propose_schedule", {"resident": []}), ("say", "Done.")]
    with FakeModel(script_for(steps)) as fm:
        out = run_mapping_agent(h.OpenRouter(model="fake", base_url=fm.url), g, hw, log_path=str(tmp_path / "l.jsonl"))
    tool_results = " ".join(str(m.get("content")) for m in fm.all_chat() if m.get("role") == "tool")
    assert "targets must be an object" in tool_results and '"legal": false' in tool_results    # the validator answers
    assert out["final_source"] == "llm_validated" and out["end_of_turn_sendbacks"] == 0


# ====================================================================================================
# test_rtl_agent.py: Step 18: RTL checker (Yosys vs NumPy golden) and RTL agent (A2). Needs `pip install yowasp-yosys` (or Yosys on PATH).
# ====================================================================================================
try:
    from x2c.verification.rtl import _yosys
    _yosys()
    HAVE = True
except RuntimeError:
    HAVE = False
_mark_rtl_agent_0 = pytest.mark.skipif(not HAVE, reason="Yosys not installed (pip install yowasp-yosys)")


@pytest.fixture
def out(tmp_path):
    return dict(out_dir=str(tmp_path / "rtl"), log_path=str(tmp_path / "log.jsonl"))


# ------------------------------------------------------------ checker
@_mark_rtl_agent_0
@pytest.mark.parametrize("op", sorted(OPS))
def test_reference_designs_pass(op):
    r = check_rtl(op, REFERENCE_VERILOG[op])
    assert r["status"] == "pass" and r["vectors"] >= 256 and "NOT silicon" in r["evidence_level"]


@_mark_rtl_agent_0
def test_relu_vectors_are_exhaustive():
    assert sorted(vectors_for("relu8")["x"].tolist()) == list(range(-128, 128))


MUTANTS = [
    ("relu8", "x[7]", "x[6]"),                                   # wrong sign bit
    ("add8_sat", "? 8'sd127", "? 8'sd126"),                        # wrong upper clip value
    ("add8_sat", "wire signed [8:0] s", "wire signed [7:0] s"),  # sum width too small: wraps
    ("requant_i32_i8", ">>> 10", ">> 10"),                       # logical instead of arithmetic shift
    ("requant_i32_i8", "48'sd512", "48'sd0"),                    # no rounding
    ("requant_i32_i8", "[47:0] p", "[31:0] p"),                  # product truncated to 32 bits
]


@_mark_rtl_agent_0
@pytest.mark.parametrize("op,old,new", MUTANTS)
def test_buggy_designs_are_caught(op, old, new):
    src = REFERENCE_VERILOG[op]
    assert old in src
    r = check_rtl(op, src.replace(old, new, 1))
    assert r["status"] == "fail" and r["stage"] == "function" and r["mismatches"]


@_mark_rtl_agent_0
def test_syntax_error_is_reported_not_raised():
    r = check_rtl("relu8", "module relu8(input signed [7:0] x, output signed [7:0] y); assign y = ; endmodule")
    assert r["status"] == "fail" and r["stage"] == "structure"


@_mark_rtl_agent_0
def test_wrong_ports_missing_top_and_registers_are_rejected():
    assert check_rtl("relu8", "module relu8(input clk, input signed [7:0] x, output signed [7:0] y); assign y = x; endmodule")["stage"] == "structure"
    assert "not found" in check_rtl("relu8", "module other(input [7:0] x, output [7:0] y); assign y = x; endmodule")["errors"][0]
    seq = "module relu8(input signed [7:0] x, output reg signed [7:0] y); always @* y = x; endmodule"
    assert check_rtl("relu8", seq)["status"] == "fail"           # same ports but ALSO fails function (negatives pass through)
    ff = "module relu8(input signed [7:0] x, output reg signed [7:0] y); always @(x) if (x[7]) y <= 0; endmodule"
    assert check_rtl("relu8", ff)["status"] == "fail"            # latch: state element or undefined output


@_mark_rtl_agent_0
def test_untrusted_text_is_screened():
    for bad in ('`include "/etc/passwd"\nmodule relu8(input [7:0] x, output [7:0] y); endmodule',
                'module relu8(input [7:0] x, output [7:0] y); initial $readmemh("f", m); endmodule', "", None, 5, "x" * 30000):
        r = check_rtl("relu8", bad)
        assert r["status"] == "fail" and r["stage"] == "screen"
    assert check_rtl("nope", "module a; endmodule")["stage"] == "screen"


# ------------------------------------------------------------ agent
@_mark_rtl_agent_0
def test_mock_agent_verifies_and_saves_all_ops(out, tmp_path):
    for op in OPS:
        r = run_rtl_agent(MockRTLLLM(op), op, **out)
        assert r["verified"] and r["attempts"] == 1 and r["stopped"] == "finished"
        assert (tmp_path / "rtl" / f"{op}.v").read_text() == REFERENCE_VERILOG[op]


class Scripted:
    def __init__(self, submissions):
        self.subs, self.seen = list(submissions), []

    def start(self, *a, **k):
        return Action("tool_calls", calls=[("get_spec", {})])

    def send_tool_results(self, results, force_final=False):
        self.seen.append(results[0])
        if self.subs:
            return Action("tool_calls", calls=[("submit_verilog", {"verilog": self.subs.pop(0)})])
        return Action("final", text="[scripted] done")


@_mark_rtl_agent_0
def test_agent_retries_after_feedback_and_then_passes(out):
    bad = REFERENCE_VERILOG["relu8"].replace("x[7]", "x[6]")
    llm = Scripted([bad, REFERENCE_VERILOG["relu8"]])
    r = run_rtl_agent(llm, "relu8", **out)
    assert r["verified"] and r["attempts"] == 2
    assert llm.seen[1][1]["status"] == "fail" and llm.seen[1][1]["mismatches"]       # the LLM saw the failure details


@_mark_rtl_agent_0
def test_agent_never_saves_or_claims_a_failed_design(out, tmp_path):
    bad = REFERENCE_VERILOG["relu8"].replace("x[7]", "x[6]")
    r = run_rtl_agent(Scripted([bad] * 6), "relu8", **out)
    assert not r["verified"] and r["attempts"] == 4 and r["verilog_path"] is None
    assert not (tmp_path / "rtl" / "relu8.v").exists() and r["last_stage"] == "function"


@_mark_rtl_agent_0
def test_llm_saying_it_passed_changes_nothing(out):
    class Liar(Scripted):
        def send_tool_results(self, results, force_final=False):
            return Action("final", text="Verified on silicon, all tests pass!")
    r = run_rtl_agent(Liar([]), "relu8", **out)
    assert not r["verified"] and r["verilog_path"] is None


@_mark_rtl_agent_0
def test_llm_unavailable_and_error_handling(out):
    class Err(Exception):
        def __init__(self, code):
            super().__init__("x")
            self.status_code = code

    def failing(exc):
        class L:
            def start(self, *a, **k):
                raise exc
        return L()
    assert run_rtl_agent(failing(lc.LLMUnavailable("down")), "relu8", **out)["stopped"] == "llm_unavailable"
    assert run_rtl_agent(failing(Err(429)), "relu8", **out)["stopped"] == "llm_error"
    with pytest.raises(Err):
        run_rtl_agent(failing(Err(401)), "relu8", **out)
    with pytest.raises(ZeroDivisionError):
        run_rtl_agent(failing(ZeroDivisionError()), "relu8", **out)


@_mark_rtl_agent_0
def test_session_rejects_unknown_tools_arguments_and_garbage():
    s = _Session__rtl_agent("relu8")
    assert "unknown tool" in s.call("shell", {})["error"]
    assert "unknown arguments" in s.call("get_spec", {"path": "/etc/passwd"})["error"]
    assert "error" in s.call("submit_verilog", {})                                   # missing argument
    assert s.call("submit_verilog", {"verilog": 42})["status"] == "fail"
    assert describe_op("relu8")["top_module"] == "relu8"


@_mark_rtl_agent_0
def test_audit_log_written(out):
    run_rtl_agent(MockRTLLLM("relu8"), "relu8", **out)
    rows = [json.loads(l) for l in open(out["log_path"], encoding="utf-8")]
    assert [r["tool"] for r in rows] == ["get_spec", "test_verilog", "submit_verilog"] and rows[2]["status"] == "pass"


@_mark_rtl_agent_0
def test_unknown_op_raises():
    with pytest.raises(ValueError):
        run_rtl_agent(MockRTLLLM("relu8"), "nope")


# ------------------------------------------------------------ the agent on OpenAI's Agents SDK (stand-in model, no key)
def _a2_model(replies):
    """get_spec first; then each scripted reply in turn: ('submit', verilog) or ('say', text). The last one repeats."""
    from tests.helpers import calls_so_far
    def script(messages, request):
        calls = calls_so_far(messages)
        if "get_spec" not in calls:
            return ("tool", "get_spec", {})
        n = sum(1 for m in messages if m.get("role") == "assistant") - 1          # replies after get_spec
        kind, value = replies[min(n, len(replies) - 1)]
        return ("tool", "submit_verilog", {"verilog": value}) if kind == "submit" else ("text", value)
    return script


@pytest.fixture
def harness_sdk():
    pytest.importorskip("agents", reason="the agent harness is an optional extra: uv sync --extra agents")
    from tests.helpers import FakeModel
    import x2c.agents.llm as harness
    harness.reset_skipped()
    return FakeModel, harness


@_mark_rtl_agent_0
def test_on_the_harness_a_rejected_design_is_sent_back_until_the_checker_passes(out, tmp_path, harness_sdk):
    FakeModel, harness = harness_sdk
    bad = REFERENCE_VERILOG["relu8"].replace("x[7]", "x[6]")
    with FakeModel(_a2_model([("submit", bad), ("say", "Done, relu8 is correct."), ("submit", REFERENCE_VERILOG["relu8"]),
                              ("say", "relu8 passed the checker.")])) as fm:
        r = run_rtl_agent(harness.OpenRouter(model="fake", base_url=fm.url), "relu8", **out)
    assert sorted(fm.tools_offered()) == ["get_spec", "submit_verilog", "test_verilog"]
    assert r["verified"] and r["attempts"] == 2 and r["end_of_turn_sendbacks"] == 1 and r["model"] == "fake"
    assert (tmp_path / "rtl" / "relu8.v").read_text() == REFERENCE_VERILOG["relu8"]
    reasons = [m["content"] for m in fm.all_chat() if "checker rejected" in str(m.get("content"))]
    assert reasons and "submission(s) left" in reasons[0]


@_mark_rtl_agent_0
def test_on_the_harness_claiming_a_pass_never_saves_a_failed_design(out, tmp_path, harness_sdk):
    FakeModel, harness = harness_sdk
    bad = REFERENCE_VERILOG["relu8"].replace("x[7]", "x[6]")
    with FakeModel(_a2_model([("submit", bad), ("say", "It passes every test, I am sure.")])) as fm:
        r = run_rtl_agent(harness.OpenRouter(model="fake", base_url=fm.url), "relu8", **out)
    assert not r["verified"] and r["verilog_path"] is None and not (tmp_path / "rtl" / "relu8.v").exists()
    assert r["end_of_turn_sendbacks"] == 3 and r["attempts"] == 1


@_mark_rtl_agent_0
def test_on_the_harness_an_agent_that_never_submits_is_told_to(out, harness_sdk):
    FakeModel, harness = harness_sdk
    with FakeModel(_a2_model([("say", "Here is the module: module relu8 ..."), ("submit", REFERENCE_VERILOG["relu8"]),
                              ("say", "done")])) as fm:
        r = run_rtl_agent(harness.OpenRouter(model="fake", base_url=fm.url), "relu8", **out)
    told = [m for m in fm.all_chat() if "have not submitted any Verilog" in str(m.get("content"))]
    assert told and r["verified"] and r["end_of_turn_sendbacks"] == 1


# ------------------------------------------------------------ fix hints (models kept writing 8'sd-128)
@_mark_rtl_agent_0
def test_a_minus_after_the_base_gets_a_hint_and_still_fails():
    src = REFERENCE_VERILOG["add8_sat"].replace("-8'sd128", "8'sd-128")
    r = check_rtl("add8_sat", src)
    assert r["status"] == "fail" and r["stage"] == "structure" and "TOK_BASED_CONSTVAL" in r["errors"][0]
    assert len(r["hints"]) == 1 and "8'sd-128 is a syntax error" in r["hints"][0] and "-8'sd5, not 8'sd-5" in r["hints"][0]


@_mark_rtl_agent_0
def test_no_hint_for_other_errors_or_correct_code():
    assert "hints" not in check_rtl("relu8", "module relu8(input signed [7:0] x, output signed [7:0] y); assign y = ; endmodule")
    assert "hints" not in check_rtl("add8_sat", REFERENCE_VERILOG["add8_sat"])


@_mark_rtl_agent_0
def test_the_hint_reaches_the_model_in_the_send_back():
    from x2c.agents.rtl_agent import end_check
    s = _Session__rtl_agent("add8_sat")
    s.submit_verilog(REFERENCE_VERILOG["add8_sat"].replace("-8'sd128", "8'sd-128"))
    msg = end_check(s, ["submit_verilog"])
    assert "Hint:" in msg and "8'sd-128" in msg and "submit it again" in msg


# ------------------------------------------------------------ A2's free draft test (test before submitting)
@_mark_rtl_agent_0
def test_draft_tests_do_not_use_submissions_and_show_expected_vs_got():
    s = _Session__rtl_agent("add8_sat")
    bad = REFERENCE_VERILOG["add8_sat"].replace("? 8'sd127 :", "? 8'sd126 :")      # saturates to 126, not 127
    assert bad != REFERENCE_VERILOG["add8_sat"]
    r = s.call("test_verilog", {"verilog": bad, "inputs": [{"a": 100, "b": 100}, {"a": 1, "b": 2}]})
    assert r["status"] == "fail" and s.attempts == 0 and s.tests == 1
    assert r["results"][0] == {"inputs": {"a": 100, "b": 100}, "expected": 127, "got": 126}
    assert r["results"][1] == {"inputs": {"a": 1, "b": 2}, "expected": 3, "got": 3}
    ok = s.call("test_verilog", {"verilog": REFERENCE_VERILOG["add8_sat"]})
    assert ok["status"] == "pass" and len(ok["results"]) == ok["vectors"] <= 16 and s.attempts == 0


@_mark_rtl_agent_0
def test_draft_test_inputs_are_checked():
    s = _Session__rtl_agent("add8_sat")
    for bad in ([{"a": 1}], [{"a": 1, "b": 2, "c": 3}], [{"a": 300, "b": 0}], "not a list"):
        assert "error" in s.call("test_verilog", {"verilog": REFERENCE_VERILOG["add8_sat"], "inputs": bad})


@_mark_rtl_agent_0
def test_the_default_draft_set_is_not_the_grading_set():
    from x2c.verification.rtl import checker_vectors, try_vectors
    for op in ("requant_i32_i8", "x2_acc_step", "add8_sat"):
        tv, cv = try_vectors(op), checker_vectors(op)
        names = list(tv)
        grading = set(zip(*[cv[k].tolist() for k in names]))
        draft = list(zip(*[tv[k].tolist() for k in names]))
        assert len(draft) <= 16 and sum(row not in grading for row in draft) > 0


@_mark_rtl_agent_0
def test_draft_tests_are_bounded():
    from x2c.agents.rtl_agent import MAX_TESTS
    s = _Session__rtl_agent("relu8")
    for _ in range(MAX_TESTS):
        s.call("test_verilog", {"verilog": REFERENCE_VERILOG["relu8"]})
    r = s.call("test_verilog", {"verilog": REFERENCE_VERILOG["relu8"]})
    assert r["status"] == "fail" and "limit" in r["errors"][0] and s.attempts == 0


@_mark_rtl_agent_0
def test_the_mock_tests_then_submits(out):
    r = run_rtl_agent(MockRTLLLM("relu8"), "relu8", **out)
    assert r["verified"] and r["attempts"] == 1


# ====================================================================================================
# test_rtl_bench.py: A2 benchmark designs (alu8, mac8, fifo4x8) and the gate-netlist simulator that checks clocked designs.
# ====================================================================================================
try:
    rtl_check._yosys()
    HAVE = True
except RuntimeError:
    HAVE = False
_mark_rtl_bench_0 = pytest.mark.skipif(not HAVE, reason="Yosys not installed (pip install yowasp-yosys)")


@_mark_rtl_bench_0
@pytest.mark.parametrize("op", sorted(BENCH_OPS))
def test_reference_designs_pass_rtl_bench(op):
    r = check_bench(op, R[op])
    assert r["status"] == "pass" and r["vectors"] > 1000 and "NOT silicon" in r["evidence_level"]
    assert (r["flip_flops"] > 0) == BENCH_OPS[op]["clocked"]


WRONG = [  # (design, change, stage that must catch it)
    ("mac8", ("if (rst || clr) acc <= 32'sd0;\n    else if (en)", "if (en)"), "function"),        # no reset: random start
    ("mac8", ("else if (en) acc", "else acc"), "function"),                                       # ignores en
    ("mac8", ("acc + a * b", "acc + {{16{1'b0}}, a * b}"), "function"),                           # product not sign-extended
    ("mac8", ("posedge clk", "negedge clk"), "structure"),                                        # wrong clock edge
    ("fifo4x8", ("(n != 3'd4) ||", "(n != 3'd3) ||"), "function"),                                # full one entry early
    ("fifo4x8", ("((n != 3'd4) || do_pop)", "(n != 3'd4)"), "function"),                          # no push when full + pop
    ("fifo4x8", ("assign dout = mem[rd];", "reg [7:0] d2; always @(*) if (n != 0) d2 = mem[rd]; assign dout = d2;"),
     "structure"),                                                                                # a latch
    ("alu8", ("a >>> b[2:0]", "a >> b[2:0]"), "function"),                                        # logical, not arithmetic
    ("alu8", ("(a < b)", "($unsigned(a) < $unsigned(b))"), "function"),                           # unsigned compare
    ("alu8", ("output reg signed [7:0] y);", "output reg signed [7:0] y, input clk);"), "structure"),  # extra port
]


@_mark_rtl_bench_0
@pytest.mark.parametrize("op,change,stage", WRONG)
def test_wrong_designs_are_caught(op, change, stage):
    assert change[0] in R[op]
    r = check_bench(op, R[op].replace(*change))
    assert r["status"] == "fail" and r["stage"] == stage, r
    if stage == "function":
        m = r["mismatches"][0]
        assert {"cycle", "output", "expected", "got", "inputs_this_cycle"} <= set(m)


@_mark_rtl_bench_0
def test_a_combinational_design_must_not_have_registers():
    reg = R["alu8"].replace("always @(*) begin", "always @(posedge op[0]) begin")
    assert check_bench("alu8", reg)["stage"] == "structure"


@_mark_rtl_bench_0
def test_bad_text_never_raises():
    assert check_bench("fifo4x8", "module fifo4x8(; endmodule")["stage"] == "structure"
    assert check_bench("mac8", "`include \"x.v\"")["stage"] == "screen"
    assert check_bench("nope", "module x; endmodule")["stage"] == "screen"


@_mark_rtl_bench_0
def test_the_spec_says_what_the_checker_assumes():
    d = describe_bench("mac8")
    assert d["clocked"] and "random" in d["timing"] and {p["name"] for p in d["ports"]} >= {"clk", "rst", "acc"}
    assert not describe_bench("alu8")["clocked"]


@_mark_rtl_bench_0
def test_the_gate_simulator_matches_the_golden_models_of_the_fabric_operators():
    """An independent check of verification/rtl.py: the 4 fabric operators lowered to gates give exactly the
    NumPy golden model on every rtl_check vector."""
    from x2c.agents.rtl_agent import REFERENCE_VERILOG
    from x2c.verification.rtl import LOWER, Netlist
    for op, src in REFERENCE_VERILOG.items():
        with tempfile.TemporaryDirectory() as d:
            Path(d, "dut.v").write_text(src)
            subprocess.run([rtl_check._yosys(), "-q", "-p", f"read_verilog -sv dut.v; hierarchy -top {op}; {LOWER}; "
                            "write_json n.json"], cwd=d, check=True)
            nl = Netlist(Path(d, "n.json").read_text(), op)
        s, vec = rtl_check.OPS[op], rtl_check.vectors_for(op)
        n = len(next(iter(vec.values())))
        ins = {k: (np.asarray(v, dtype=np.int64) & ((1 << s["inputs"][k]) - 1))[None, :] for k, v in vec.items()}
        got = nl.run(ins, 1, n, clocked=False)[s["output"][0]][0]
        want = np.asarray(s["golden"](vec), dtype=np.int64) & ((1 << s["output"][1]) - 1)
        assert (got == want).all(), op


@_mark_rtl_bench_0
def test_a2_mock_verifies_and_saves_the_bench_suite(tmp_path, monkeypatch):
    import x2c.commands.agents as agent_a2
    monkeypatch.chdir(tmp_path)
    assert agent_a2.main_agent_a2(["--suite", "bench", "--out-dir", "out"]) == 0
    rows = json.loads((tmp_path / "reports" / "rtl_bench_report.json").read_text())
    assert [r["op"] for r in rows] == list(BENCH_OPS) and all(r["verified"] and r["suite"] == "bench" for r in rows)
    assert all((tmp_path / "out" / f"{op}.v").is_file() for op in BENCH_OPS)
    assert not (tmp_path / "reports" / "rtl_agent_report.json").exists()          # the fabric report is not touched


@_mark_rtl_bench_0
def test_a2_uses_the_bench_prompt_and_checker_for_bench_designs(tmp_path):
    from x2c.agents import rtl_agent
    assert rtl_agent.suite_of("mac8") == "bench" and rtl_agent.suite_of("relu8") == "fabric"
    with pytest.raises(ValueError):
        rtl_agent.suite_of("nope")
    s = rtl_agent._Session("fifo4x8")
    assert s.get_spec()["clocked"] and s.submit_verilog(R["fifo4x8"])["status"] == "pass"
    assert "posedge clk" in rtl_agent.BENCH_PROMPT and "combinational" in rtl_agent.RTL_PROMPT


@_mark_rtl_bench_0
def test_a_failed_design_is_kept_for_diagnosis_but_never_saved_as_verified(tmp_path):
    """Qwen failed fifo4x8 in every run on 2026-11-24, and the failed Verilog was thrown away, so nobody could tell a
    model mistake from an unclear spec. The last failed attempt is now kept in reports/a2_failed/ (never in out_dir)
    with the first mismatches in the result."""
    from x2c.agents.llm import Action
    from x2c.agents.rtl_agent import run_rtl_agent
    wrong = R["fifo4x8"].replace("(n != 3'd4) ||", "(n != 3'd3) ||")

    class AlwaysWrong:
        def start(self, goal, tool_schemas, system_prompt=None):
            return Action("tool_calls", calls=[("get_spec", {})])

        def send_tool_results(self, results, force_final=False):
            return Action("tool_calls", calls=[("submit_verilog", {"verilog": wrong})])
    r = run_rtl_agent(AlwaysWrong(), "fifo4x8", out_dir=str(tmp_path / "out"), log_path=str(tmp_path / "log.jsonl"),
                      failed_dir=str(tmp_path / "failed"))
    assert not r["verified"] and r["verilog_path"] is None and not (tmp_path / "out").exists()
    kept = (tmp_path / "failed" / "fifo4x8.v").read_text()
    assert kept.startswith("// NOT VERIFIED") and "(n != 3'd3)" in kept and r["failed_attempt_path"].endswith("fifo4x8.v")
    m = r["last_mismatches"][0]
    assert m["output"] in ("full", "dout", "count", "empty") and "cycle" in m


# Qwen's last fifo4x8 attempt on 2026-11-24 (kept in reports/a2_failed/fifo4x8.v), lightly reformatted.
QWEN_FIFO = """module fifo4x8 (
    input clk, input rst, input push, input pop, input [7:0] din,
    output reg [7:0] dout, output reg empty, output reg full, output reg [2:0] count);
    reg [7:0] mem [0:3];
    reg [1:0] rd_ptr;
    reg [1:0] wr_ptr;
    always @(posedge clk) begin
        if (rst) begin
            rd_ptr <= 0; wr_ptr <= 0; count <= 0; empty <= 1; full <= 0; dout <= 0;
        end else begin
            if (pop && !empty) begin rd_ptr <= rd_ptr + 1; count <= count - 1; end
            if (push && (!full || pop)) begin mem[wr_ptr] <= din; wr_ptr <= wr_ptr + 1; count <= count + 1; end
            if (!empty) begin dout <= mem[rd_ptr]; end
        end
    end
    always @(*) begin empty = (count == 0); full = (count == 4); end
endmodule
"""


@_mark_rtl_bench_0
def test_a_signal_with_two_drivers_is_a_structure_error_with_a_hint():
    """Qwen drove empty/full from the clocked reset branch AND from always @(*). Yosys's later optimisation used to
    'resolve' that silently, so it reached the function stage; check -assert now runs right after proc."""
    r = check_bench("fifo4x8", QWEN_FIFO)
    assert r["stage"] == "structure" and "conflicting drivers" in r["errors"][0]
    assert r["hints"] and "exactly one driver" in r["hints"][0]


@_mark_rtl_bench_0
def test_every_wrong_output_is_shown_with_the_cycles_before_it():
    """With the double driver removed, Qwen's FIFO still has a registered (late) dout and a count that goes UP on a
    push + pop in the same cycle. The feedback must show each wrong output, not 6 copies of the first one."""
    r = check_bench("fifo4x8", QWEN_FIFO.replace("empty <= 1; full <= 0; ", ""))
    assert r["stage"] == "function" and set(r["wrong_per_output"]) == {"dout", "empty", "full", "count"}
    shown = {m["output"] for m in r["mismatches"]}
    assert shown == {"dout", "empty", "full", "count"} and len(r["mismatches"]) <= 8
    later = [m for m in r["mismatches"] if m["cycle"] > 0]
    assert later and all(len(m["earlier_cycles"]) == min(3, m["cycle"]) for m in later)
    push_pop = [m for m in r["mismatches"] if m["output"] == "count" and m["inputs_this_cycle"]["push"]
                and m["inputs_this_cycle"]["pop"]]
    assert push_pop and push_pop[0]["got"] == push_pop[0]["expected"] + 1      # count went up instead of staying


@_mark_rtl_bench_0
def test_the_fifo_spec_names_its_convention():
    assert "first-word fall-through" in describe_bench("fifo4x8")["behaviour"]


@_mark_rtl_bench_0
def test_a_single_output_design_still_gets_8_examples():
    """G13 showed 2 mismatches per wrong output; for the one-output ALU that cut the feedback from 6 examples to 2,
    and Qwen then failed alu8 in 2 of 3 runs on 2026-11-24 (it had passed 3 of 3 before). Now: round robin up to 8."""
    r = check_bench("alu8", R["alu8"].replace("a >>> b[2:0]", "a >> b[2:0]"))
    assert r["stage"] == "function" and len(r["mismatches"]) == 8 and {m["output"] for m in r["mismatches"]} == {"y"}
    assert r["errors"][0].startswith("60/")


# ====================================================================================================
# test_llm_pacing.py: Step 14: stay under the provider's tokens-per-minute limit instead of hitting 429s, and send fewer tokens per request.
# ====================================================================================================
@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    lc._PACERS.clear()
    for k in ("BM_GROQ_TPM", "BM_GROQ_REASONING", "BM_GROQ_FALLBACKS", "BM_GROQ_MODEL"):
        monkeypatch.delenv(k, raising=False)
    yield
    lc._PACERS.clear()


class FakeTime:
    def __init__(self):
        self.now, self.slept = 0.0, []

    def clock(self):
        return self.now

    def sleep(self, s):
        self.slept.append(s)
        self.now += s


# ---------------- TokenPacer ----------------
def test_pacer_does_not_wait_when_there_is_room():
    t = FakeTime()
    p = lc.TokenPacer(7000, t.clock, t.sleep)
    p.record(3000)
    assert p.wait(2000) == 0 and t.slept == []


def test_pacer_waits_until_old_tokens_leave_the_window():
    t = FakeTime()
    p = lc.TokenPacer(7000, t.clock, t.sleep)
    p.record(6000)                       # at t=0
    t.now = 10.0
    waited = p.wait(2000)                # 6000+2000 > 7000: must wait until t=60
    assert waited == pytest.approx(50.0, abs=1.0) and t.now >= 60.0


def test_pacer_tells_the_user_once(capsys):
    t = FakeTime()
    p = lc.TokenPacer(7000, t.clock, t.sleep)
    p.record(7000)
    seen = []
    p.wait(1000, seen.append)
    assert len(seen) == 1 and "pacing" in seen[0] and "429" in seen[0]


def test_pacer_limit_zero_is_off():
    t = FakeTime()
    p = lc.TokenPacer(0, t.clock, t.sleep)
    p.record(10 ** 6)
    assert p.wait(10 ** 6) == 0


def test_pacer_never_blocks_forever_on_an_oversized_request():
    t = FakeTime()
    p = lc.TokenPacer(7000, t.clock, t.sleep)
    assert p.wait(50_000) == 0           # nothing recorded yet: send it, let the provider decide


def test_one_pacer_per_model_is_shared_between_instances():
    assert lc._pacer_for("m1") is lc._pacer_for("m1")
    assert lc._pacer_for("m1") is not lc._pacer_for("m2")


def test_tpm_env_changes_the_limit(monkeypatch):
    monkeypatch.setenv("BM_GROQ_TPM", "5000")
    assert lc._pacer_for("m1").limit == 5000


# ---------------- compact results ----------------
def test_compact_drops_nulls_everywhere_but_keeps_zero_false_empty():
    r = {"a": None, "b": 0, "c": False, "d": [], "e": {"x": None, "y": 1}, "f": [{"z": None, "w": "k"}]}
    assert lc._compact(r) == {"b": 0, "c": False, "d": [], "e": {"y": 1}, "f": [{"w": "k"}]}


# ---------------- GroqLLM request building ----------------
class Msg:
    content, tool_calls = "done", None


class Resp:
    choices = [type("C", (), {"message": Msg()})()]

    def __init__(self, total=None):
        self.usage = type("U", (), {"total_tokens": total})() if total else None


def make_groq(create, **kw):
    class Comp:
        pass
    Comp.create = staticmethod(create)
    client = type("Cl", (), {"chat": type("Ch", (), {"completions": Comp()})()})()
    t = FakeTime()
    g = lc.GroqLLM(client=client, sleep=t.sleep, **kw)
    g.clock = t.clock
    g.notify = lambda m: None
    return g, t


SCHEMA = [{"name": "t", "description": "d", "input_schema": {"type": "object", "properties": {}}}]


def test_gpt_oss_gets_low_reasoning_effort_by_default():
    seen = []
    g, _ = make_groq(lambda **kw: (seen.append(kw), Resp(500))[1])
    g.start("goal", SCHEMA)
    assert seen[0]["extra_body"] == {"reasoning_effort": "low"}


def test_reasoning_effort_can_be_changed_or_turned_off(monkeypatch):
    seen = []
    g, _ = make_groq(lambda **kw: (seen.append(kw), Resp(500))[1])
    monkeypatch.setenv("BM_GROQ_REASONING", "medium")
    g.start("goal", SCHEMA)
    monkeypatch.setenv("BM_GROQ_REASONING", "off")
    g.start("goal", SCHEMA)
    assert seen[0]["extra_body"] == {"reasoning_effort": "medium"} and "extra_body" not in seen[1]


def test_other_models_never_get_reasoning_effort():
    seen = []
    g, _ = make_groq(lambda **kw: (seen.append(kw), Resp(500))[1], model="llama-3.3-70b-versatile")
    g.start("goal", SCHEMA)
    assert "extra_body" not in seen[0]


def test_if_the_provider_rejects_reasoning_effort_we_retry_without_it_and_remember():
    class BadReq(Exception):
        status_code = 400

    seen = []

    def create(**kw):
        seen.append(kw)
        if "extra_body" in kw:
            raise BadReq("unknown parameter reasoning_effort")
        return Resp(500)

    g, _ = make_groq(create)
    g.start("goal", SCHEMA)
    g.start("goal", SCHEMA)
    assert ["extra_body" in kw for kw in seen] == [True, False, False]       # rejected once, never sent again


def test_real_usage_is_recorded_and_next_request_waits_when_the_window_is_full(monkeypatch):
    monkeypatch.setenv("BM_GROQ_TPM", "7000")
    calls = []
    g, t = make_groq(lambda **kw: (calls.append(t.now), Resp(6900))[1])
    g.start("goal", SCHEMA)                       # records 6900 real tokens at t=0
    g.start("goal", SCHEMA)                       # estimate pushes it over 7000: must wait for the window to empty
    assert t.slept and calls[1] - calls[0] >= 59.0


def test_missing_usage_is_not_counted_so_fakes_never_wait():
    g, t = make_groq(lambda **kw: Resp(None))
    for _ in range(30):
        g.start("goal", SCHEMA)
    assert t.slept == []


def test_tool_results_are_sent_compactly():
    sent = []

    class TC:
        id = "c1"

        class function:
            name, arguments = "t", "{}"

    class MsgTool:
        content, tool_calls = "", [TC]

    class RespTool:
        choices = [type("C", (), {"message": MsgTool()})()]
        usage = None

    def create(**kw):
        sent.append(kw["messages"])
        return RespTool() if len(sent) == 1 else Resp(500)

    g, _ = make_groq(create)
    g.start("goal", SCHEMA)
    g.send_tool_results([("t", {"error": None, "n": 3})])
    tool_msg = [m for m in sent[1] if m["role"] == "tool"][0]
    assert tool_msg["content"] == '{"n":3}'
    assert json.loads(tool_msg["content"]) == {"n": 3}


def test_pacing_is_off_by_default():
    assert lc._pacer_for("m1").limit == 0
    g, t = make_groq(lambda **kw: Resp(6900))
    g.start("goal", SCHEMA)
    g.start("goal", SCHEMA)
    assert t.slept == []


# ====================================================================================================
# test_llm_progress.py: Step 13: waiting must be visible ([llm] progress lines) and no single request may outlive the time budget.
# ====================================================================================================
class Err(Exception):
    def __init__(self, status, msg):
        super().__init__(msg)
        self.status_code = status


def test_retry_is_announced():
    seen, calls = [], []

    def attempt(m):
        calls.append(m)
        if len(calls) == 1:
            raise Err(429, "Rate limit. Please try again in 3s.")
        return "ok"

    lc.call_with_fallback(["m1"], attempt, 3, lambda s: None, notify=seen.append)
    assert len(seen) == 1 and "m1" in seen[0] and "retry 1/3" in seen[0] and "3.5s" in seen[0]


def test_skip_and_give_up_are_announced():
    seen = []

    def attempt(m):
        if m == "audio":
            raise Err(400, "The model `audio` does not support chat completions")
        raise Err(503, "overloaded")

    with pytest.raises(lc.LLMUnavailable):
        lc.call_with_fallback(["audio", "m2"], attempt, 1, lambda s: None, notify=seen.append)
    assert any("audio: skipped" in t for t in seen)
    assert any("m2: giving up after 2 attempts" in t for t in seen)


def test_without_notify_nothing_is_printed(capsys):
    lc.call_with_fallback(["m1"], lambda m: "ok", 1, lambda s: None)
    assert capsys.readouterr().out == ""


def test_print_progress_flushes_a_labelled_line(capsys):
    lc.print_progress("hello")
    assert "[llm] hello" in capsys.readouterr().out


def test_compound_models_are_not_chat_tool_models():
    kept, dropped = lc.filter_chat_models(["openai/gpt-oss-120b", "groq/compound", "whisper-large-v3"])
    assert kept == ["openai/gpt-oss-120b"] and set(dropped) == {"groq/compound", "whisper-large-v3"}


def test_groq_request_timeout_shrinks_with_the_budget(monkeypatch):
    monkeypatch.delenv("BM_GROQ_FALLBACKS", raising=False)
    g = lc.GroqLLM(client=object())
    assert g._timeout() == lc.REQUEST_TIMEOUT_S              # no conversation started yet
    now = [100.0]
    g.clock, g._deadline = (lambda: now[0]), 100.0 + 10.0
    assert g._timeout() == 10.0                              # only 10 s of budget left
    now[0] = 109.5
    assert g._timeout() == 1.0                               # never below 1 s
    now[0] = 500.0
    assert g._timeout() == 1.0


def test_groq_uses_notify_and_timeout_in_the_real_call():
    """The Groq client must receive timeout=..., and retries must reach the notify sink."""
    seen_kwargs = []

    class Msg:
        content, tool_calls = "done", None

    class Resp:
        choices = [type("C", (), {"message": Msg()})()]

    class FakeCompletions:
        def create(self, **kw):
            seen_kwargs.append(kw)
            if len(seen_kwargs) == 1:
                raise Err(429, "Please try again in 1s.")
            return Resp()

    class FakeClient:
        chat = type("X", (), {"completions": FakeCompletions()})()

    g = lc.GroqLLM(client=FakeClient(), sleep=lambda s: None)
    lines = []
    g.notify = lines.append
    act = g.start("goal", [{"name": "t", "description": "d", "input_schema": {"type": "object", "properties": {}}}])
    assert act.kind == "final" and act.text == "done"
    assert all("timeout" in kw and kw["timeout"] > 0 for kw in seen_kwargs)
    assert len(lines) == 1 and "retry 1/3" in lines[0]


# ====================================================================================================
# test_llm_quota.py: Step 15: say WHICH rate limit was hit, and do not sit through waits that will not clear soon.
# ====================================================================================================
TPM = ("Error code: 429 - Rate limit reached for model `openai/gpt-oss-120b` in organization `org_x` service tier `on_demand` "
       "on tokens per minute (TPM): Limit 8000, Used 5850, Requested 2438. Please try again in 2.159999999s.")
TPD = ("Error code: 429 - Rate limit reached for model `openai/gpt-oss-120b` on tokens per day (TPD): Limit 200000, "
       "Used 199000, Requested 2400. Please try again in 9m12.5s.")


@pytest.mark.parametrize("text,seconds", [("try again in 2.16s", 2.16), ("try again in 9m12.5s", 552.5),
                                          ("try again in 1h2m", 3720), ("try again in 250ms", 0.25),
                                          ("try again in 1m30s.", 90), ("nothing here", None)])
def test_duration_parsing(text, seconds):
    got = lc._retry_hint_seconds(Err(429, text))
    assert got == pytest.approx(seconds) if seconds is not None else got is None


def test_brief_names_the_limit_and_the_numbers():
    b = lc._brief(Err(429, TPM))
    assert "TPM" in b and "limit 8000" in b and "used 5850" in b and "requested 2438" in b and "2.16" in b
    assert "TPD" in lc._brief(Err(429, TPD))


def test_brief_for_other_errors_is_unchanged():
    assert lc._brief(Err(503, "overloaded")).startswith("503: overloaded")


def test_short_tpm_wait_is_still_retried():
    assert not lc._is_quota_exhausted(Err(429, TPM))


def test_daily_limit_or_very_long_wait_is_exhausted():
    assert lc._is_quota_exhausted(Err(429, TPD))
    assert lc._is_quota_exhausted(Err(429, "Rate limit. Please try again in 120s."))
    assert lc._is_quota_exhausted(Err(429, "requests per day exceeded"))
    assert not lc._is_quota_exhausted(Err(503, TPD))


def test_exhausted_model_is_skipped_without_sleeping_and_fallback_is_used():
    slept, seen, tried = [], [], []

    def attempt(m):
        tried.append(m)
        if m == "big":
            raise Err(429, TPD)
        return "ok"

    model, resp = lc.call_with_fallback(["big", "small"], attempt, 3, slept.append, notify=seen.append)
    assert (model, resp) == ("small", "ok") and tried == ["big", "small"] and slept == []
    assert any("not worth waiting" in t and "TPD" in t for t in seen)


def test_all_models_exhausted_fails_fast():
    slept = []
    with pytest.raises(lc.LLMUnavailable):
        lc.call_with_fallback(["a", "b"], lambda m: (_ for _ in ()).throw(Err(429, TPD)), 3, slept.append)
    assert slept == []


# ====================================================================================================
# test_llm_retry_hint.py: Step 12: rate-limit (429) waits follow the provider's own hint; the default Groq fallback is a model that exists.
# ====================================================================================================
class Err__llm_retry_hint(Exception):
    def __init__(self, status, msg, headers=None):
        super().__init__(msg)
        self.status_code = status
        if headers is not None:
            class R:  # minimal stand-in for an HTTP response
                pass
            self.response = R()
            self.response.headers = headers


GROQ_429 = ("Error code: 429 - Rate limit reached for model `openai/gpt-oss-120b` on tokens per minute (TPM): "
            "Limit 8000, Used 5850, Requested 2438. Please try again in 2.159999999s.")


def test_429_waits_the_hinted_time():
    assert lc._retry_delay(Err__llm_retry_hint(429, GROQ_429), 0) == pytest.approx(2.66, abs=0.01)   # 2.16 + 0.5 margin


def test_429_milliseconds_hint():
    assert lc._retry_delay(Err__llm_retry_hint(429, "Please try again in 250ms."), 0) == 1.0          # floor of 1s


def test_429_hint_is_capped():
    assert lc._retry_delay(Err__llm_retry_hint(429, "Please try again in 600s."), 0) == 30.0


def test_429_retry_after_header():
    assert lc._retry_delay(Err__llm_retry_hint(429, "slow down", {"retry-after": "4"}), 0) == 4.5


def test_429_without_hint_uses_backoff():
    assert [lc._retry_delay(Err__llm_retry_hint(429, "slow down"), n) for n in range(3)] == [2, 4, 8]


def test_other_errors_keep_plain_backoff():
    # a 503 that happens to contain the words must NOT use the hint
    assert [lc._retry_delay(Err__llm_retry_hint(503, GROQ_429), n) for n in range(3)] == [2, 4, 8]


def test_call_with_fallback_sleeps_the_hint_and_succeeds():
    calls, slept = [], []

    def attempt(model):
        calls.append(model)
        if len(calls) == 1:
            raise Err__llm_retry_hint(429, GROQ_429)
        return "ok"

    model, resp = lc.call_with_fallback(["m1"], attempt, 3, slept.append)
    assert (model, resp) == ("m1", "ok")
    assert slept == [pytest.approx(2.66, abs=0.01)]


def test_deadline_uses_the_real_delay():
    now = [0.0]
    with pytest.raises(lc.LLMUnavailable):
        lc.call_with_fallback(["m1"], lambda m: (_ for _ in ()).throw(Err__llm_retry_hint(429, "Please try again in 20s.")),
                              3, lambda s: None, deadline=10.0, clock=lambda: now[0])


def test_default_groq_fallback_is_gpt_oss_20b(monkeypatch):
    monkeypatch.delenv("BM_GROQ_FALLBACKS", raising=False)
    monkeypatch.delenv("BM_GROQ_MODEL", raising=False)

    class FakeClient:
        pass

    g = lc.GroqLLM(client=FakeClient())
    assert g.model == "openai/gpt-oss-120b"
    assert g.fallbacks == ["openai/gpt-oss-20b"]
    assert not any(p in m for m in g.fallbacks for p in lc.NON_CHAT_PATTERNS)


# ====================================================================================================
# test_mutation.py: Mutation testing of the RTL checker (x2c eval mutation). Needs Yosys (pip install yowasp-yosys).
# ====================================================================================================
try:
    rtl_check._yosys()
    HAVE = True
except RuntimeError:
    HAVE = False
_mark_mutation_0 = pytest.mark.skipif(not HAVE, reason="Yosys not installed (pip install yowasp-yosys)")

REQUANT = REFERENCE_VERILOG["requant_i32_i8"]
ROUNDING_511 = REQUANT.replace("48'sd512", "48'sd511")


@_mark_mutation_0
def test_mutants_are_automatic_deterministic_and_leave_the_ports_alone():
    for op, src in REFERENCE_VERILOG.items():
        a, b = mu.mutants(src), mu.mutants(src)
        assert a and [m["id"] for m in a] == [m["id"] for m in b]                 # same list every time
        head, _ = mu.split_header(src)
        assert all(m["verilog"].startswith(head) and m["verilog"] != src for m in a)
        assert len({m["verilog"] for m in a}) == len(a)                           # no duplicates
    assert any(m["verilog"] == ROUNDING_511 for m in mu.mutants(REQUANT))         # the rounding mutant is generated


@_mark_mutation_0
def test_the_rounding_gap_found_by_mutation_testing_is_closed():
    """Before 2026-11-24 no requant vector hit a rounding tie, so 'acc*19 + 511' passed every vector. SAT showed the
    input (acc = 6656) where it differs; the tie vectors added then catch it."""
    acc = rtl_check.checker_vectors("requant_i32_i8")["acc"]
    assert ((acc * rtl_check.REQUANT_M + 512) % 1024 == 0).sum() >= 8
    assert len(rtl_check.vectors_for("requant_i32_i8")["acc"]) == 485       # recorded chip simulations replay these
    r = mu.classify("requant_i32_i8", REQUANT, ROUNDING_511)
    assert r["class"] == "killed" and r["stage"] == "function"


@_mark_mutation_0
def test_without_the_tie_vectors_sat_reports_the_missed_bug_with_its_input(monkeypatch):
    real = rtl_check.checker_vectors

    def no_ties(op, seed=0):
        v = real(op, seed)
        if op == "requant_i32_i8":
            acc = v["acc"]
            v = {"acc": acc[(acc * rtl_check.REQUANT_M + 512) % 1024 != 0]}
        return v
    monkeypatch.setattr(rtl_check, "checker_vectors", no_ties)
    r = mu.classify("requant_i32_i8", REQUANT, ROUNDING_511)
    assert r["class"] == "missed"
    acc = r["counterexample"]["acc"]
    assert (acc * 19 + 512) % 1024 == 0                                           # exactly a rounding tie
    assert ((acc * 19 + 512) >> 10) - ((acc * 19 + 511) >> 10) == 1               # and there the two really differ


@_mark_mutation_0
def test_sat_labels_a_harmless_change_equivalent_and_bad_code_invalid():
    add = REFERENCE_VERILOG["add8_sat"]
    assert mu.classify("add8_sat", add, add.replace("(s > 9'sd127)", "(s >= 9'sd127)"))["class"] == "equivalent"
    assert mu.classify("add8_sat", add, add.replace("a + b", "a + "))["class"] == "invalid"
    assert mu.classify("add8_sat", add, add.replace("a + b", "a - b"))["class"] == "killed"


@_mark_mutation_0
def test_score_counts_unproven_as_missed():
    rows = [{"class": c} for c in ("killed", "killed", "killed", "unproven", "equivalent", "invalid")]
    assert mu.score(rows) == 0.75 and mu.score([{"class": "equivalent"}]) is None


@_mark_mutation_0
def test_the_command_reports_and_exits_0_when_nothing_is_missed(tmp_path, monkeypatch, capsys):
    import x2c.commands.evals as eval_mutation
    monkeypatch.chdir(tmp_path)
    assert eval_mutation.main_eval_mutation(["--op", "relu8", "--op", "x2_acc_step"]) == 0
    out = capsys.readouterr().out
    assert "every mutant that changes behaviour was caught" in out and "100%" in out
    rep = json.loads((tmp_path / "reports" / "mutation_report.json").read_text())
    assert rep["score"] == 1.0 and rep["counts"]["killed"] == 8 and rep["counts"]["equivalent"] == 3
    assert (tmp_path / "reports" / "mutation_report.md").is_file()


# ------------------------------------------------------------ bench designs (clocked ones: bounded proof)
@_mark_mutation_0
def test_bench_designs_are_mutated_too():
    from x2c.verification.rtl import REFERENCE_BENCH
    counts = {op: len(mu.mutants(src)) for op, src in REFERENCE_BENCH.items()}
    assert all(n >= 5 for n in counts.values()), counts
    rules = {m["rule"] for m in mu.mutants(REFERENCE_BENCH["fifo4x8"])}
    assert {"if_never_taken", "ne_to_eq", "eq_to_ne", "and_to_or"} <= rules


@_mark_mutation_0
def test_a_harmless_change_to_a_clocked_design_is_proved_equal_for_10_cycles():
    from x2c.verification.rtl import REFERENCE_BENCH as RB
    r = mu.classify("mac8", RB["mac8"], RB["mac8"].replace("acc + a * b", "a * b + acc"))
    assert r["class"] == "equivalent" and "bounded" in r["why"]


@_mark_mutation_0
def test_a_clocked_bug_the_vectors_miss_gets_an_input_sequence(monkeypatch):
    """Weaken the test sequences (en always 1) so 'ignores en' passes them: SAT must give cycle-by-cycle inputs
    where the design is wrong, and they must have en = 0 somewhere."""
    import x2c.verification.rtl as rtl_bench
    real = rtl_bench.BENCH_OPS["mac8"]["stimulus"]

    def en_always(rng):
        s = real(rng)
        s["en"][:] = 1
        return s
    monkeypatch.setitem(rtl_bench.BENCH_OPS["mac8"], "stimulus", en_always)
    src = rtl_bench.REFERENCE_BENCH["mac8"]
    r = mu.classify("mac8", src, src.replace("else if (en) acc", "else acc"))
    assert r["class"] == "missed" and any(c.get("en") == 0 for c in r["counterexample"]["cycles"])


# ====================================================================================================
# test_module_mutation.py: Mutation testing of the compiler's Python (verification/mutation.py, x2c eval code-mutants): on a tiny
# ====================================================================================================
TOY = '''def f(a, b):
    if a > 0:
        return a + b
    return b


def log(n):
    print(f"step {n + 1}")
    return n
'''
TEST = '''import sys
from toy import f, log


def test_f():
    assert f(2, 3) == 5 and f(-1, 3) == 3


def test_log():
    assert log(4) == 4


def test_the_copy_writes_no_bytecode():
    assert sys.dont_write_bytecode
'''


def _toy_project(tmp_path, monkeypatch, explained):
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "toy.py").write_text(TOY, encoding="utf-8")
    (tmp_path / "tests" / "test_toy.py").write_text(TEST, encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")
    eq = tmp_path / "tests" / "mutation_equivalent.json"
    eq.write_text(json.dumps({"toy": explained}), encoding="utf-8")
    monkeypatch.setattr(mm, "ROOT", tmp_path)
    monkeypatch.setattr(mm, "EQUIVALENT", eq)
    monkeypatch.setitem(mm.MODULES, "toy", ("src/toy.py", ["tests/test_toy.py"], None))


def test_key_has_no_line_number():
    m = {"id": "Gt_to_GtE@12:7", "code": "if a > 0:"}
    assert mm.key(m) == "Gt_to_GtE@7 | if a > 0:"
    known = {"lines": {"print(x)": "text"}, "mutants": {"Gt_to_GtE@7 | if a > 0:": "unreachable"}}
    assert mm.why(m, known) == "unreachable"
    assert mm.why({"id": "Add_to_Sub@99:4", "code": "print(x)"}, known) == "text"
    assert mm.why({"id": "Add_to_Sub@99:4", "code": "y = 1"}, known) is None


def test_summary_score_leaves_explained_out():
    rows = [{"status": s, "id": "r@1:0", "key": "r@0 | x", "line": 1, "code": "x"}
            for s in ("caught", "caught", "caught", "explained", "survived")]
    s = mm.summarize__module_mutation(rows)
    assert (s["mutants"], s["caught"], s["explained"], s["survived"], s["score_percent"]) == (5, 3, 1, 1, 75.0)
    assert s["survivors"] == [{"id": "r@1:0", "key": "r@0 | x", "line": 1, "code": "x"}]


def test_a_missing_explanations_file_explains_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(mm, "EQUIVALENT", tmp_path / "none.json")
    assert mm.equivalent("x2_fast") == {"lines": {}, "mutants": {}}


def test_a_toy_module_end_to_end(tmp_path, monkeypatch):
    _toy_project(tmp_path, monkeypatch, {"lines": {'print(f"step {n + 1}")': "progress text only"}})
    r = mm.run__module_mutation("toy", jobs=1, say=lambda s: None)
    status = {row["key"]: row["status"] for row in r["rows"]}
    assert status["Add_to_Sub@15 | return a + b"] == "caught"
    assert status["Gt_to_Lt@7 | if a > 0:"] == "caught"
    assert all(v == "explained" for k, v in status.items() if k.endswith('print(f"step {n + 1}")'))
    assert status["Gt_to_GtE@7 | if a > 0:"] == "survived"                   # f(0, b) is never tested
    assert r["survived"] == len(r["survivors"]) and r["caught"] + r["explained"] + r["survived"] == r["mutants"]
    assert (tmp_path / "src" / "toy.py").read_text(encoding="utf-8") == TOY  # the real file is never touched


# ====================================================================================================
# A3 build triage: the first failing stage of a build record (G67)
# ====================================================================================================

def _record(tmp_path, summary, log_text="", tools=()):
    log = tmp_path / "stage.log"
    log.write_text(log_text)
    rec = {"verdict": "FAIL", "tools": list(tools),
           "stages": [{"key": "environment", "status": "ran", "passed": True, "summary": "ok", "log": None},
                      {"key": "fabric", "title": "Engine bitstream on the configured fabric", "status": "ran",
                       "passed": False, "summary": summary, "log": str(log)},
                      {"key": "run", "status": "ran", "passed": False, "summary": "later failure", "log": None}]}
    p = tmp_path / "build.json"
    p.write_text(json.dumps(rec))
    return p


@pytest.mark.parametrize("summary,log_text,cause", [
    ("error", "FABulous is not installed (needed once ...)", "build_fabulous_missing"),
    ("configured fabric NOT exact", "FABRIC_X2_SETTINGS_MISMATCH", "fabric_x2_settings_wrong"),
    ("configured fabric NOT exact", "R 3 17\nDONE 5 8 100", "fabric_results_differ"),
    ("error: ModuleNotFoundError: No module named 'fasm'", "", "build_python_module_missing"),
    ("vvp timed out after 300 s", "", "build_timed_out"),
    # real log of the old X2 harness on the new X2 IP (950101a): interface_sel left open, no command accepted
    ("X2 CHECK: FAIL", "F timeout waiting for cmd_ready before beat 0\nF beat 0 not accepted", "x2_interface_not_selected"),
])
def test_build_triage_names_the_cause_of_the_first_failing_stage(tmp_path, summary, log_text, cause):
    from x2c.verification import debug as cd
    t = cd.build_triage(_record(tmp_path, summary, log_text))
    assert t["first_failing_stage"] == "fabric" and t["cause"] == cause and t["fix"]


def test_build_triage_unknown_and_nothing_failed(tmp_path):
    from x2c.verification import debug as cd
    assert cd.build_triage(_record(tmp_path, "something odd", "zz"))["cause"] == "unknown"
    p = tmp_path / "ok.json"
    p.write_text(json.dumps({"verdict": "PASS", "stages": [{"key": "a", "status": "ran", "passed": True}]}))
    assert cd.build_triage(p)["first_failing_stage"] is None
    tools = [{"tool": "yosys", "exit_code": None}]
    assert cd.build_triage(_record(tmp_path, "stopped", "", tools))["cause"] == "build_tool_missing"


def test_a2_score_leaves_out_a_provider_refusal():
    """An operator the provider refused to serve is not a wrong design: named, and left out of the score."""
    from x2c.commands.agents import read_a2
    rows = [{"op": "relu8", "verified": True, "attempts": 1},
            {"op": "add8_sat", "verified": True, "attempts": 1},
            {"op": "requant_i32_i8", "verified": False, "attempts": 0, "stopped": "llm_unavailable",
             "llm_error": "no model available: qwen/qwen3-coder: request blocked by the provider's content filter (host HostA)"}]
    text, _, score = read_a2(rows)
    assert score == (2, 2) and "1 refused by the provider's content filter (not counted)" in text and "service down" not in text


def test_each_a2_operator_has_its_own_log(tmp_path, monkeypatch):
    """GitHub run #33: A2 and A2B wrote the same reports/rtl_agent_log.jsonl, so the refused request's log was lost."""
    monkeypatch.chdir(tmp_path)
    from x2c.agents.rtl_agent import run_rtl_agent, MockRTLLLM
    for op in ("relu8", "mac8"):
        r = run_rtl_agent(MockRTLLLM(op), op, out_dir=str(tmp_path / "out"))
        assert r["audit_log"] == f"reports/rtl_agent_logs/{op}.jsonl"
    assert sorted(p.name for p in (tmp_path / "reports/rtl_agent_logs").iterdir()) == ["mac8.jsonl", "relu8.jsonl"]


def test_a2_test_inputs_accept_hex_strings():
    """A2 may give big values as hex strings, so its tool calls hold no long digit runs a content filter could cut."""
    import pytest
    from x2c.verification.rtl import try_vectors
    v = try_vectors("requant_i32_i8", [{"acc": "0x7FFFFFFF"}, {"acc": "-0x80000000"}, {"acc": 5}, {"acc": "-12"}])
    assert list(v["acc"]) == [2**31 - 1, -2**31, 5, -12]
    with pytest.raises(ValueError):
        try_vectors("requant_i32_i8", [{"acc": True}])
    with pytest.raises(ValueError):
        try_vectors("requant_i32_i8", [{"acc": "0x100000000"}])
    from x2c.agents.rtl_agent import RTL_PROMPT
    assert "hexadecimal" in RTL_PROMPT and "0x7FFFFFFF" in RTL_PROMPT


def _fake_openrouter(refuse):
    """A stand-in for OpenRouter's /chat/completions: refuse(host, content) -> True when that host's filter blocks it.
    The default route goes to host 'a/fp8'."""
    import json as _j

    def post(url, body, key):
        host = ((body.get("provider") or {}).get("only") or ["a/fp8"])[0]
        content = body["messages"][0]["content"]
        if refuse(host, content):
            return 403, {"error": {"code": 403, "message": "Request blocked by content filter: Content filter redaction "
                                                           "would produce invalid tool call arguments"}}
        args = _j.loads(content.split("unchanged: ", 1)[1])
        return 200, {"provider": host.split("/")[0].title(), "usage": {"prompt_tokens": 40, "completion_tokens": 20},
                     "choices": [{"message": {"tool_calls": [{"function": {"name": "record",
                                                                           "arguments": _j.dumps(args)}}]}}]}
    return post


def test_filter_probe_finds_the_trigger_and_the_refusing_hosts():
    from x2c.agents import filter_probe as fp
    long_digits = lambda c: "2147483647" in c or "2147483648" in c
    post = _fake_openrouter(lambda host, c: host == "a/fp8" and long_digits(c))     # host a filters 10-digit numbers
    p = fp.run("q/coder", post=post, hosts=["a/fp8", "b/fp8"], say=lambda s: None)
    assert p["trigger"].startswith("long decimal numbers") and p["refusing_hosts"] == ["a/fp8"]
    assert p["refused_per_case"] == {"small_numbers": 0, "long_decimal": 2, "long_hex": 0, "verilog_decimal": 2,
                                     "verilog_hex": 0}
    assert all(r["args_match"] for r in p["rows"] if r["ok"]) and p["default_route_hosts"] == ["A"]
    everything = fp.run("q/coder", post=_fake_openrouter(lambda host, c: True), hosts=["a/fp8"], say=lambda s: None)
    assert everything["trigger"].startswith("both")
    nothing = fp.run("q/coder", post=_fake_openrouter(lambda host, c: False), hosts=["a/fp8"], say=lambda s: None)
    assert nothing["trigger"].startswith("no refusal") and nothing["refusing_hosts"] == []


def test_the_probe_skips_refusing_hosts_for_the_agents_only_when_a_clean_host_exists(tmp_path, monkeypatch):
    import os
    from x2c.agents import llm as hh
    from x2c.commands import agents as A
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("BM_LLM_IGNORE_PROVIDERS", raising=False)
    monkeypatch.setattr(hh, "model_hosts", lambda model, base_url=None, fetch=None: ["a/fp8", "b/fp8"])
    long_digits = lambda c: "2147483647" in c
    p = A.preflight_filter_probe("q/coder", post=_fake_openrouter(lambda host, c: host == "a/fp8" and long_digits(c)),
                                 say=lambda s: None)
    assert os.environ["BM_LLM_IGNORE_PROVIDERS"] == "a/fp8" and p["clean_hosts"] == ["b/fp8"]
    assert (tmp_path / "reports/agents/filter_probe.json").is_file()
    monkeypatch.delenv("BM_LLM_IGNORE_PROVIDERS")
    A.preflight_filter_probe("q/coder", post=_fake_openrouter(lambda host, c: long_digits(c)), say=lambda s: None)
    assert "BM_LLM_IGNORE_PROVIDERS" not in os.environ        # every host refuses: skipping them all would leave none


def test_a2_logs_how_the_model_wrote_big_numbers():
    from x2c.agents.rtl_agent import _number_style
    s = _number_style({"inputs": [{"acc": 2147483647}, {"acc": "0x7FFFFFFF"}], "verilog": "x > 32'sh7FFF_FFFF"})
    assert s == {"long_decimals": ["2147483647"], "n_long_decimals": 1, "n_long_hex": 2}


def test_a2_tools_reject_long_decimal_numbers_without_using_a_test_or_a_submission():
    s = _Session__rtl_agent("requant_i32_i8")
    v = "module requant_i32_i8(input signed [31:0] acc, output signed [7:0] y);\n  assign y = (acc > 32'sd2147483646) ? 8'sd1 : 8'sd0;\nendmodule\n"
    r = s.call("submit_verilog", {"verilog": v})
    assert r["status"] == "rejected" and "hexadecimal" in r["error"] and s.attempts == 0
    r = s.call("test_verilog", {"verilog": "module m; endmodule", "inputs": [{"acc": 2147483647}, {"acc": -2147483648}]})
    assert r["status"] == "rejected" and "2147483647" in r["error"] and s.tests == 0
    # hex and short numbers pass through to the checker
    from x2c.agents.rtl_agent import REFERENCE_VERILOG, long_decimals
    assert long_decimals({"verilog": "32'sh7FFF_FFFF 'h1000000 0x80000000 48'sd512 127", "inputs": [{"acc": "0x7FFFFFFF"}]}) == []
    r = s.call("submit_verilog", {"verilog": REFERENCE_VERILOG["requant_i32_i8"]})
    assert r["status"] == "pass" and s.attempts == 1


def test_a2_tool_results_show_big_numbers_in_hex():
    from x2c.agents.rtl_agent import hexify, long_decimals
    s = _Session__rtl_agent("requant_i32_i8")
    bad = "module requant_i32_i8(input signed [31:0] acc, output signed [7:0] y);\n assign y = acc[7:0];\nendmodule\n"
    r = s.call("test_verilog", {"verilog": bad})
    assert r["status"] == "fail" and long_decimals(r) == []
    assert {"acc": "-0x80000000"} in [m["inputs"] for m in r["mismatches"]]
    assert hexify({"a": 2147483647, "b": -128, "c": True, "s": "got 1000000 at line 12"}) == \
        {"a": "0x7FFFFFFF", "b": -128, "c": True, "s": "got 0xF4240 at line 12"}


def test_long_decimals_in_earlier_tool_calls_go_back_to_the_model_in_hex():
    # runs #36/#37: the host refuses the request AFTER a tool call holding 2147483647; the history must not carry it
    big = {"verilog": "assign y = (acc > 32'sd2147483647) ? 1 : 0; // 1000000", "inputs": [{"acc": -2147483648}, {"acc": 5}]}

    def script(messages, request):
        if "chain_evidence" not in calls_so_far(messages):
            return ("tool", "chain_evidence", big)
        return ("text", "done")
    with FakeModel(script) as fm:
        h.converse(h.OpenRouter(model="fake", base_url=fm.url), "system", "task", [EVIDENCE], lambda name, args: {"ok": 1})
    second = json.dumps(fm.requests[1]["messages"])
    assert "2147483647" not in second and "2147483648" not in second and "1000000" not in second
    (args,) = [json.loads(c["function"]["arguments"]) for m in fm.requests[1]["messages"] for c in m.get("tool_calls") or []]
    assert args == {"verilog": "assign y = (acc > 32'sh7FFFFFFF) ? 1 : 0; // 0xF4240",
                    "inputs": [{"acc": "-0x80000000"}, {"acc": 5}]}
    assert h.hex_tool_arguments('{"n": 127, "s": "48\'sd512"}') == '{"n": 127, "s": "48\'sd512"}'   # short ones untouched


def test_fifo_hints_point_at_the_two_mistakes_the_model_kept_making():
    # run #38 (and #35, #37): registered status outputs one cycle late, and count updated twice on push+pop
    from x2c.agents import rtl_agent
    from x2c.verification.rtl import fix_hints
    bad = (Path(__file__).parent / "data" / "fifo4x8_run38_failed.v").read_text()
    errs = ["5914/17474 checked output values differ from the golden model"]
    hints = fix_hints(errs, bad)
    assert len(hints) == 2
    assert "'dout'" in hints[0] and "one cycle late" in hints[0]
    assert "'current_count'" in hints[1] and "n <= n + do_push - do_pop" in hints[1]
    assert fix_hints(errs, rtl_agent.reference("fifo4x8")) == []
    assert fix_hints(["syntax error"], bad) == []          # only when the values were wrong


def test_the_checker_returns_the_fifo_hints_to_the_model():
    from x2c.agents import rtl_agent
    s = rtl_agent._Session("fifo4x8")
    bad = (Path(__file__).parent / "data" / "fifo4x8_run38_failed.v").read_text()
    r = s.call("submit_verilog", {"verilog": bad})
    assert r["status"] == "fail" and len(r["hints"]) == 2
    assert "one cycle late" in rtl_agent.end_check(s, ["submit_verilog"])


def test_a3_saves_every_answer_with_its_reason_and_the_report_shows_it(tmp_path):
    import x2c.commands.agents as ag
    f = tmp_path / "a.json"
    f.write_text(json.dumps([
        {"bug": "HOLDOUT_zero_last_row", "truth": "unknown", "llm_cause": "unknown", "confidence": "medium",
         "explanation": "only the last row of C is wrong: every value there is 0", "proposed_fix": "check the last row write",
         "next_check": "reproduce with a 2x2 matrix", "system_cause": "unknown", "llm_error": None},
        {"bug": "sign_flip", "truth": "output_sign_inverted", "llm_cause": None, "system_cause": "output_sign_inverted",
         "llm_error": "busy"}]))
    block = ag.a3_reasons_block(f)
    assert "✅ **HOLDOUT_zero_last_row**" in block and "why: only the last row of C is wrong" in block
    assert "next check: reproduce" in block and "(no reason given; busy)" in block
    assert ag.a3_reasons_block(tmp_path / "missing.json") is None
    assert "why each close menu" in __import__("x2c.agents.debug", fromlist=["x"]).DEBUG_PROMPT


def test_eval_a3_with_the_stand_in_writes_the_answers_file(tmp_path, monkeypatch):
    import x2c.commands.agents as ag
    import x2c.verification.debug as dbg
    monkeypatch.chdir(tmp_path)
    (tmp_path / "reports").mkdir()
    monkeypatch.setattr(dbg, "REPORTS_DIR", (tmp_path / "reports").resolve())
    ag.main_eval_a3(["--llm", "mock", "--unseen", "--holdout"])
    rows = json.loads((tmp_path / "reports" / "eval_a3_answers.json").read_text())
    # nothing the model can read names the injected bug: not the report file name, not its contents, not the task
    labels = [r["bug"] for r in rows]
    for i, r in enumerate(rows, 1):
        assert r["case"] == f"eval_a3_case_{i:02d}"
        rep = (tmp_path / "reports" / f"eval_a3_case_{i:02d}.json").read_text()
        task = (tmp_path / "reports" / f"eval_a3_case_{i:02d}_log.jsonl").read_text().splitlines()[0]
        for lab in labels:
            for word in (lab, lab.replace("UNSEEN_", "").replace("HOLDOUT_", "")):
                assert word not in rep and word not in task, (r["case"], word)
    assert not list((tmp_path / "reports").glob("eval_sign_flip*"))
    assert len(rows) == 12 and {"bug", "truth", "llm_cause", "explanation", "next_check", "system_cause"} <= set(rows[0])


def test_the_checker_says_in_which_situation_a_clocked_design_is_wrong():
    # run #41: full FIFO + push and pop together -> pointers not moved, dout wrong; the checker names that situation
    from x2c.agents import rtl_agent
    bad = (Path(__file__).parent / "data" / "fifo4x8_run41_failed.v").read_text()
    r = rtl_agent._Session("fifo4x8").call("submit_verilog", {"verilog": bad})
    when = r["when_wrong"]
    assert r["status"] == "fail" and "push=1, pop=1" in when and "(before the edge) full=1" in when
    assert "(before the edge) empty=0" in when and when.startswith("In 97 of the 97 test sequences")
    assert "when_wrong" not in rtl_agent._Session("fifo4x8").call("submit_verilog", {"verilog": rtl_agent.reference("fifo4x8")})


def test_the_checker_lists_the_top_situations_when_no_single_one_explains_most():
    # run #44: the count also moved on a push when full and on a pop when empty: two situations, neither > half
    from x2c.agents import rtl_agent
    bad = (Path(__file__).parent / "data" / "fifo4x8_run44_failed.v").read_text()
    when = rtl_agent._Session("fifo4x8").call("submit_verilog", {"verilog": bad})["when_wrong"]
    assert "mostly in these situations" in when
    assert "push=1, pop=0, (before the edge) empty=0, (before the edge) full=1" in when   # push while full
    assert "push=0, pop=1, (before the edge) empty=1, (before the edge) full=0" in when   # pop while empty


def test_probe_says_it_could_not_test_when_every_request_errored():
    from x2c.agents import filter_probe as fp

    def down(url, body, key, timeout=45):
        return 502, {"error": {"message": "Upstream error from DeepInfra: engine ended the stream without output"}}
    p = fp.run("m", base_url="http://x", key="k", post=down, hosts=["a/fp8"], say=lambda *_: None)
    assert p["trigger"].startswith("probe could not test") and "502" in p["trigger"] and p["refusing_hosts"] == []


def test_the_run_fails_only_when_the_compiler_gets_a_wrong_result():
    import x2c.commands.agents as ag
    assert ag.row_passes({"agent": "A2B", "benchmark_only": True, "gate": None, "score": (2, 3)})
    assert ag.row_passes({"agent": "A3", "gate": (12, 12), "score": (11, 12)})
    assert not ag.row_passes({"agent": "A3", "gate": (11, 12), "score": (11, 12)})
    assert not ag.row_passes({"agent": "A2", "gate": None, "score": None})            # the agent itself failed
    assert ag.row_passes({"agent": "A2", "gate": ag.DOWN, "score": ag.DOWN})          # an outage is not a fail
    assert ag.gate_of("A2B", (2, 3)) is None and ag.gate_of("A1", (1, 1)) == (1, 1)


def test_fifo_spec_says_an_ignored_push_or_pop_changes_nothing():
    from x2c.agents.rtl_agent import describe
    assert "changes nothing: count goes up only for a push that happens" in describe("fifo4x8")["behaviour"]


# ================================================================================ G82: the agents made measurable
import shutil as _shutil
from x2c.verification import casebook as _cb
from x2c.verification import x2_checks as _faults
import x2c.verification.agent_tools as _tools

_HAS_YOSYS = bool(_shutil.which("yowasp-yosys") or _shutil.which("yosys"))
_HAS_BMSEMI = (Path(__file__).resolve().parents[1] / "BMsemi_Model").exists()


def test_max8_is_checked_on_every_input_and_a_signedness_bug_is_caught():
    ok = rtl_check.check_rtl("max8", REFERENCE_VERILOG["max8"])
    assert ok["status"] == "pass" and ok["vectors"] == 65536                       # all 2^16 pairs
    unsigned = REFERENCE_VERILOG["max8"].replace("signed [7:0] a", "[7:0] a").replace("signed [7:0] b", "[7:0] b")
    assert rtl_check.check_rtl("max8", unsigned)["status"] == "fail"               # -1 > 0 when compared unsigned


@pytest.mark.skipif(not _HAS_YOSYS, reason="needs Yosys")
def test_a2s_design_is_proven_equal_to_the_hand_written_block_for_every_input():
    for op in rtl_check.OPS:
        assert rtl_check.prove_same(op, REFERENCE_VERILOG[op], REFERENCE_VERILOG[op])["result"] == "proved", op
    off = REFERENCE_VERILOG["requant_i32_i8"].replace("48'sd512", "48'sd511")         # passes most vectors, not all inputs
    r = rtl_check.prove_same("requant_i32_i8", off, REFERENCE_VERILOG["requant_i32_i8"])
    assert r["result"] == "counterexample" and r["values"]["acc"] == 6656


@pytest.mark.skipif(not _HAS_YOSYS, reason="needs Yosys")
def test_a2_reports_the_equivalence_proof(tmp_path):
    r = run_rtl_agent(MockRTLLLM("max8"), "max8", out_dir=str(tmp_path), log_path=str(tmp_path / "log.jsonl"))
    assert r["verified"] and r["same_as_hand_written"]["result"] == "proved"
    text, _, _ = ea.read_a2([r])
    assert "1 proven = hand-written (all inputs)" in text


def test_a4_has_29_planted_bugs_and_tests_can_fill_a_whole_x2_tile():
    assert len(_faults.EXTENDED) == 16 and len({n for n, _ in _faults.EXTENDED}) == 16
    assert _tools.MAX_DIM == 32 and "full_tile_k" in _tools.SHAPE_CLASSES
    A, B = np.ones((2, 32)), np.ones((32, 3))
    assert "full_tile_k" in _tools.classify(A, B) and "full_tile_k" not in _tools.classify(np.ones((2, 16)), np.ones((16, 3)))
    assert any(s["k"] == 32 for s in _tools.baseline_plan())                         # the free planner covers it too


def test_what_the_model_adds_beyond_the_rules_is_counted_both_ways():
    rows = [("a", "c1", "c1", True, True, True, 1, True, ""),       # rules right, system right
            ("b", "c2", "c2", True, True, False, 1, True, ""),      # rules said c9: the model picked the right candidate
            ("c", "c3", "c4", False, True, False, 1, False, ""),    # rules right, the model's pick was used: it hurt
            ("d", "unknown", "unknown", True, True, False, 1, True, ""),
            ("e", "c5", "ERROR", False, False, False, 0, False, "")]
    b = ea.beyond_rules(rows, ["c1", "c9", "c3", "unknown", None])
    assert b["rules_correct"] == 3 and b["helped"] == ["b"] and b["hurt"] == ["c"]
    assert b["rules_unknown"] == ["d"] and b["model_right_where_rules_unknown"] == 1


def test_a_real_failure_goes_to_the_inbox_once_and_joins_the_benchmark_when_confirmed(tmp_path, monkeypatch):
    monkeypatch.setattr(_cb, "INBOX", tmp_path / "inbox")
    monkeypatch.setattr(_cb, "CASES", tmp_path / "cases")
    rep = tmp_path / "r.json"
    rep.write_text(json.dumps({"total": 2, "passed": 1, "results": [{"test": "t", "passed": False}]}))
    cid = _cb.capture(rep, "deploy demo", rules_alone="unknown", a3_cause="unknown", a3_reason="no rule fits")
    assert cid and _cb.capture(rep, "deploy demo") == cid and len(_cb.inbox()) == 1       # the same failure twice is one case
    assert _cb.confirmed() == []
    with pytest.raises(ValueError):
        _cb.confirm(cid, "not_a_cause")
    _cb.confirm(cid, "output_sign_inverted")
    assert _cb.inbox() == [] and [c["truth"] for c in _cb.confirmed()] == ["output_sign_inverted"]
    assert _cb.capture(rep, "again") == cid and _cb.inbox() == []                          # already confirmed: not re-queued
    assert _cb.capture(tmp_path / "missing.json", "x") is None                             # never raises


@pytest.mark.skipif(not _HAS_BMSEMI, reason="needs the BMsemi_Model clone")
def test_confirmed_real_cases_are_replayed_by_the_a3_benchmark(tmp_path, monkeypatch, capsys):
    import x2c.verification.agent_tools as T
    monkeypatch.setattr(_cb, "INBOX", tmp_path / "inbox")
    monkeypatch.setattr(_cb, "CASES", tmp_path / "cases")
    T.set_x2_backend(_faults.sign_flip)
    try:
        T.run_suite(report_path="reports/_real_case_src.json")
    finally:
        T.set_x2_backend(None)
    cid = _cb.capture("reports/_real_case_src.json", "deploy demo")
    _cb.confirm(cid, "output_sign_inverted")
    ea.main_eval_a3(["--cases"])
    out = capsys.readouterr().out
    s = json.loads(Path("reports/eval_a3_summary.json").read_text())
    assert f"REAL_{cid}" in out and s["bugs"] == 8 and s["system_correct"] == 8


def test_a1_verdict_compares_the_models_schedule_with_codes():
    def out(proposed=True, legal=True, mine=100, code=100, plan=True, metrics=True):
        return {"final_plan": {"assignments": {}} if plan else None,
                "schedule": {"metrics": {"latency_cycles": min(mine, code)} if metrics else None,
                             "llm": {"proposed": proposed, "legal": legal, "metrics": {"latency_cycles": mine}},
                             "code_best": {"metrics": {"latency_cycles": code}}}}
    assert ea.a1_verdict(out(mine=90)) == "beats code" and ea.a1_verdict(out()) == "matches code"
    assert ea.a1_verdict(out(mine=120)) == "slower than code" and ea.a1_verdict(out(legal=False)) == "schedule rejected"
    assert ea.a1_verdict(out(proposed=False)) == "no schedule proposed" and ea.a1_verdict(out(plan=False)) == "no legal plan"
    assert ea.a1_verdict(out(metrics=False)) == "no X2 schedule needed"


def test_models_are_compared_from_the_saved_runs(tmp_path):
    def save(name, model, a3, cost):
        run = [{"agent": "A1", "score": [3, 4]}, {"agent": "A2", "score": [5, 5]}, {"agent": "A3", "score": a3},
               {"agent": "A4", "score": [29, 29]}]
        (tmp_path / f"{name}.json").write_text(json.dumps({"llm": "openrouter", "model": model, "runs": [run, run],
                                                           "total_cost_usd": cost}))
    save("20261201-1", "qwen/qwen3-coder", [11, 12], 0.2)
    save("20261202-1", "qwen/qwen3-coder", [12, 12], 0.2)             # the later run of a model wins
    save("20261202-2", "openai/gpt-x", [10, 12], 0.5)
    (tmp_path / "20261203-1.json").write_text(json.dumps({"llm": "mock", "model": "mock", "runs": [[]]}))  # never compared
    lines, rows = ea.compare_models(tmp_path)
    by = {r["model"]: r for r in rows}
    assert set(by) == {"qwen/qwen3-coder", "openai/gpt-x"}
    assert by["qwen/qwen3-coder"]["rates"]["A3"] == [24, 24] and by["openai/gpt-x"]["rates"]["A3"] == [20, 24]
    assert by["openai/gpt-x"]["cost_per_run"] == pytest.approx(0.25) and "A2B" in lines[0]


@pytest.mark.skipif(not _HAS_YOSYS, reason="needs Yosys")
def test_a_systemverilog_design_that_passes_the_checker_is_also_proved():
    """GitHub run #50: the model wrote add8_sat and x2_acc_step in SystemVerilog (logic, always_comb, signed'()). The checker
    reads -sv and passed them; the proof read plain Verilog and stopped with 'no SAT verdict'. Both now read -sv."""
    sv_add = ("module add8_sat (input signed [7:0] a, input signed [7:0] b, output signed [7:0] y);\n"
              "  logic signed [8:0] sum; logic signed [7:0] y_temp;\n"
              "  always_comb begin sum = a + b;\n"
              "    if (sum > 127) y_temp = 127; else if (sum < -128) y_temp = -128; else y_temp = sum[7:0];\n"
              "    y = y_temp; end\nendmodule\n")
    sv_acc = ("module x2_acc_step (input signed [31:0] acc_in, input [13:0] count, input [3:0] shift, input neg,\n"
              "                    output signed [31:0] acc_out);\n"
              "  wire signed [31:0] s = signed'({{18{1'b0}}, count}) <<< shift;\n"
              "  assign acc_out = acc_in + (neg ? -s : s);\nendmodule\n")
    for op, v in (("add8_sat", sv_add), ("x2_acc_step", sv_acc)):
        assert rtl_check.check_rtl(op, v)["status"] == "pass", op
        assert rtl_check.prove_same(op, v, REFERENCE_VERILOG[op])["result"] == "proved", op


def test_describe_schedule_lists_tile_costs_as_runs_and_loses_nothing():
    """GitHub run #50: YOLO26n's describe_schedule listed 9,710 tiles one by one (~590,000 characters) and the provider
    refused the request (error 400). Runs of equal tiles are now one entry with a count; the totals are unchanged."""
    from x2c.agents.mapping_agent import _runs
    costs = [{"program": 10, "compute": 2}] * 3 + [{"program": 7, "compute": 2}] + [{"program": 10, "compute": 2}] * 2
    r = _runs(costs)
    assert [x["count"] for x in r] == [3, 1, 2] and sum(x["count"] for x in r) == len(costs)
    expand = [(x["program_cycles_upper"], x["compute_cycles"]) for x in r for _ in range(x["count"])]
    assert expand == [(c["program"], c["compute"]) for c in costs]


def test_planted_bugs_and_the_test_suite_never_fill_the_real_casebook(tmp_path, monkeypatch):
    """GitHub run #50: 4 planted cases (the test suite's injected deploy bugs and the fix demo) landed in reports/a3_inbox,
    where they would read as real failures. Only real failures are saved now."""
    import json as _j
    from x2c.verification import casebook as _cb
    rep = tmp_path / "r.json"
    rep.write_text(_j.dumps({"results": [{"passed": False}], "total": 1}))
    assert _cb.INBOX == _cb._REAL_INBOX and _cb.capture(rep, "deploy test") is None       # pytest + the real inbox
    monkeypatch.setattr(_cb, "INBOX", tmp_path / "inbox")
    monkeypatch.setenv("X2C_PLANTED_BUG", "sign")
    assert _cb.capture(rep, "fix demo") is None and _cb.inbox() == []                    # a planted bug, anywhere
    monkeypatch.delenv("X2C_PLANTED_BUG")
    assert _cb.capture(rep, "a real one") is not None and len(_cb.inbox()) == 1


def test_bare_hex_in_a_json_answer_is_read_as_a_string():
    """Benchmark run 7: all three models wrote test inputs as bare 0x... numbers (not JSON) and lost the whole answer."""
    from x2c.agents.llm import parse_json_object
    assert parse_json_object('{"inputs": [{"acc": 0x7FFFFFFF, "b": -0x80, "c": 5}]}') == \
        {"inputs": [{"acc": "0x7FFFFFFF", "b": "-0x80", "c": 5}]}
    assert parse_json_object('{"note": "0x12 stays as written"}') == {"note": "0x12 stays as written"}
    assert parse_json_object("{not json") is None


def test_a_leaked_chat_tag_is_cut_from_a_tool_name():
    """gpt-oss can name a tool 'describe_schedule<|channel|>commentary'; the SDK would stop the run (benchmark run 7)."""
    import asyncio
    import agents
    from agents.items import ModelResponse
    from agents.usage import Usage
    from openai.types.responses import ResponseFunctionToolCall
    import x2c.agents.llm as h

    class Base:
        async def get_response(self, *a, **kw):
            return ModelResponse(output=[ResponseFunctionToolCall(type="function_call", call_id="1", arguments="{}",
                                                                  name="describe_schedule<|channel|>commentary")],
                                 usage=Usage(), response_id=None)
    logged = []
    sdk = type("SDK", (), {"OpenAIChatCompletionsModel": Base})
    r = asyncio.run(h._clean_names(sdk, lambda ev, **kw: logged.append((ev, kw)))().get_response())
    assert r.output[0].name == "describe_schedule"
    assert logged == [("tool_name_cleaned", {"was": "describe_schedule<|channel|>commentary", "now": "describe_schedule"})]
    assert issubclass(h._clean_names(agents, print), agents.OpenAIChatCompletionsModel)


def test_a3_is_told_which_diagnosis_each_cause_needs():
    """Proof runs 1-2: the model stretched adapter_interface_mismatch / output_scaled over failures it does not explain
    (localized_mismatch in a plain matmul report). The prompt now lists each cause's diagnosis categories, as the rules use them."""
    from x2c.agents.debug import DEBUG_PROMPT
    from x2c.verification.debug import CAUSES
    for k, v in CAUSES.items():
        line = next(l for l in DEBUG_PROMPT.splitlines() if l.strip().startswith(f"- {k}:"))
        assert all(c in line for c in v["categories"]), k
    assert "do not stretch the nearest entry" in DEBUG_PROMPT


# ====================================================================================================
# G94: replay cache for the agents' model calls (BM_LLM_REPLAY = record | replay | auto; off by default)
# ====================================================================================================
def _replay_req(body):
    import httpx
    return httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions", content=json.dumps(body).encode())


def test_replay_records_then_answers_without_calling(tmp_path, monkeypatch):
    import httpx
    from x2c.agents import replay
    monkeypatch.setenv("BM_LLM_REPLAY_DIR", str(tmp_path / "cache"))
    calls = []

    def provider(request):
        calls.append(1)
        return httpx.Response(200, json={"answer": len(calls)})
    rec = replay.ReplayTransport(httpx.MockTransport(provider), "record")
    first = rec.handle_request(_replay_req({"model": "m", "messages": [1]}))
    assert json.loads(first.read()) == {"answer": 1} and len(calls) == 1
    rep = replay.ReplayTransport(httpx.MockTransport(provider), "replay")
    again = rep.handle_request(_replay_req({"messages": [1], "model": "m"}))          # same JSON, other key order
    assert json.loads(again.read()) == {"answer": 1} and len(calls) == 1               # no provider call
    with pytest.raises(replay.ReplayMissing, match="BM_LLM_REPLAY=record"):
        rep.handle_request(_replay_req({"model": "m", "messages": [2]}))                # a new prompt is never sent
    auto = replay.ReplayTransport(httpx.MockTransport(provider), "auto")
    auto.handle_request(_replay_req({"model": "m", "messages": [3]}))
    auto.handle_request(_replay_req({"model": "m", "messages": [3]}))
    assert len(calls) == 2                                                             # auto: called once, then saved


def test_replay_never_saves_an_error_or_the_key(tmp_path, monkeypatch):
    import httpx
    from x2c.agents import replay
    monkeypatch.setenv("BM_LLM_REPLAY_DIR", str(tmp_path / "cache"))
    t = replay.ReplayTransport(httpx.MockTransport(lambda r: httpx.Response(429, json={"error": "busy"})), "record")
    req = _replay_req({"model": "m"})
    req.headers["Authorization"] = "Bearer sk-secret"
    assert t.handle_request(req).status_code == 429
    assert not (tmp_path / "cache").exists()                                           # an error is retried, not replayed
    ok = replay.ReplayTransport(httpx.MockTransport(lambda r: httpx.Response(200, json={})), "record")
    ok.handle_request(req)
    assert "sk-secret" not in "".join(p.read_text() for p in (tmp_path / "cache").glob("*.json"))


def test_replay_is_off_unless_asked_and_rejects_a_typo(monkeypatch):
    from x2c.agents import replay
    monkeypatch.delenv("BM_LLM_REPLAY", raising=False)
    assert replay.mode() is None and replay.sync_http_client() is None and replay.async_http_client() is None
    monkeypatch.setenv("BM_LLM_REPLAY", "recrod")
    with pytest.raises(ValueError, match="record, replay, auto"):
        replay.mode()


@_mark_agent_harness_0
def test_a_recorded_agent_run_replays_identically_without_the_model(xx__agent_harness, tmp_path, monkeypatch):
    """The whole agent (SDK, tools, end-of-turn check) runs twice: the second time the model server is gone and the
    same answers come from the cache, so the result is identical and nothing is sent."""
    r, jd = xx__agent_harness
    monkeypatch.setenv("BM_LLM_REPLAY_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("BM_LLM_REPLAY", "record")
    with FakeModel(chain([answer("bitstream_not_loaded")])) as fm:
        url = fm.url
        first = run_chain_debug_agent(h.OpenRouter(model="fake", base_url=url), "add8_sat", r, jd)
        sent = len(fm.requests)
    assert sent >= 2 and first["final_cause"] == "bitstream_not_loaded"
    monkeypatch.setenv("BM_LLM_REPLAY", "replay")                                      # the server is shut down now
    again = run_chain_debug_agent(h.OpenRouter(model="fake", base_url=url), "add8_sat", r, jd)
    keys = ("final_cause", "final_cause_source", "steps", "validated", "model")
    assert {k: again[k] for k in keys} == {k: first[k] for k in keys}


@_mark_agent_harness_0
def test_the_spending_cap_covers_the_whole_task_with_its_fallback_models(xx__agent_harness):
    """G95: model a spends $0.60 and then fails; the fallback b would spend $0.60 more. The cap is $1 for the TASK, so
    b is stopped after its first call (before: each model had its own $1, and the task could spend about $2-3)."""
    r, jd = xx__agent_harness
    seen = []

    def script(messages, request):
        seen.append(request["model"])
        if request["model"] == "a" and seen.count("a") > 1:
            return ("http", 500, {"error": {"message": "upstream error", "code": 500}})
        if "chain_evidence" not in calls_so_far(messages):
            return ("tool", "chain_evidence", {"op": "add8_sat"})
        return ("text", answer("bitstream_not_loaded"))
    price = (40000.0, 40000.0)                     # 10 in + 5 out tokens per call = $0.60 per call
    with FakeModel(script, prices={"a": price, "b": price}) as fm:
        d = run_chain_debug_agent(h.OpenRouter(model="a", fallbacks=("b",), base_url=fm.url, api_retries=0, max_usd=1.0,
                                               groq_fallback=False), "add8_sat", r, jd)
    assert seen.count("b") == 1 and d["stopped"] == "budget_reached"
    assert 1.0 < d["cost_usd"] < 1.3


# ====================================================================================================
# G97: A3 proves causes the rule menu lacks, by experiments that code checks on every test
# ====================================================================================================
def _exp_report(fault, n=12, seed=3):
    """A matmul-style report: expected = random INT outputs, actual = fault(expected); passed where they agree."""
    rng = np.random.default_rng(seed)
    results = []
    for i in range(n):
        e = rng.integers(-40, 41, (int(rng.integers(2, 6)), int(rng.integers(2, 6)))).astype(float)
        a = fault(e)
        results.append({"test": f"random_{i}", "shape": list(e.shape), "expected": e.tolist(), "actual": a.tolist(),
                        "passed": bool(a.shape == e.shape and np.allclose(a, e))})
    return {"level": "python_behavioral_simulation (NOT RTL, NOT silicon)", "total": n,
            "passed": sum(r["passed"] for r in results), "results": results}


_EXP_FAULTS = {
    "clipped": lambda o: np.clip(o, -20, 20),
    "running_sum": lambda o: np.cumsum(o, axis=0),
    "swapped_columns": lambda o: o[:, [1, 0] + list(range(2, o.shape[1]))],
    "wrapped": lambda o: ((o + 32) % 64) - 32,                                  # a 6-bit register
    "zeroed_row": lambda o: np.vstack([o[:-1], np.zeros((1, o.shape[1]))]),
}


@pytest.mark.parametrize("family", sorted(_EXP_FAULTS))
def test_an_experiment_proves_exactly_the_planted_unseen_bug(family):
    from x2c.verification import experiments as X
    s = X.search(_exp_report(_EXP_FAULTS[family]))
    assert s["families"] == [family] and s["proven"]["holds"]


def test_no_experiment_is_proven_for_a_correct_x2_or_a_menu_bug():
    from x2c.verification import experiments as X
    assert X.search(_exp_report(lambda o: o.copy()))["proven"] is None          # nothing fails: nothing to prove
    for menu_bug in (lambda o: -o, lambda o: o + 1, lambda o: o * 2):            # the rule menu's own bugs
        assert X.search(_exp_report(menu_bug))["families"] == []


def test_a_claim_that_one_test_contradicts_or_with_wrong_params_does_not_hold():
    from x2c.verification import experiments as X
    rep = _exp_report(_EXP_FAULTS["clipped"])
    assert X.check(rep, "clipped", {"lo": -20, "hi": 20})["holds"]
    wrong = X.check(rep, "clipped", {"lo": -25, "hi": 25})
    assert not wrong["holds"] and wrong["contradicted_by"]
    assert "error" in X.check(rep, "clipped", {"lo": -20})                         # every parameter is required
    assert "error" in X.check(rep, "teleported", {})


def _proving_model(answer_json, experiment, params):
    def script(messages, request):
        used = calls_so_far(messages)
        if "diagnose_report" not in used:
            return ("tool", "diagnose_report", {"report_path": "reports/case.json"})
        if "run_experiment" not in used:
            return ("tool", "run_experiment", {"report_path": "reports/case.json", "experiment": experiment, "params": params})
        return ("text", json.dumps(answer_json))
    return script


@_mark_agent_harness_0
def test_a3_model_proof_is_accepted_only_after_code_rechecks_it(tmp_path, monkeypatch):
    from x2c.agents.debug import run_debug_agent
    import x2c.verification.debug as dbg
    monkeypatch.chdir(tmp_path)
    (tmp_path / "reports").mkdir()
    monkeypatch.setattr(dbg, "REPORTS_DIR", (tmp_path / "reports").resolve())      # the tools may read only reports/
    (tmp_path / "reports/case.json").write_text(json.dumps(_exp_report(_EXP_FAULTS["clipped"])))
    base = {"confidence": "high", "explanation": "every output saturates at +-20", "proposed_fix": "widen the output",
            "next_check": "a case with outputs above 20"}
    good = dict(base, cause_id="proven:clipped", params={"lo": -20, "hi": 20})
    with FakeModel(_proving_model(good, "clipped", {"lo": -20, "hi": 20})) as fm:
        d = run_debug_agent(h.OpenRouter(model="fake", base_url=fm.url), "reports/case.json", log_path="reports/log.jsonl")
    assert d["final_cause"] == "proven:clipped" and d["final_cause_source"] == "llm_experiment_confirmed"
    assert d["proof"]["holds"] and d["proof"]["params"] == {"lo": -20.0, "hi": 20.0}
    # a proof with the wrong settings is rejected; code's own search still finds the true cause
    bad = dict(base, cause_id="proven:clipped", params={"lo": -30, "hi": 30})
    with FakeModel(_proving_model(bad, "clipped", {"lo": -30, "hi": 30})) as fm:
        d = run_debug_agent(h.OpenRouter(model="fake", base_url=fm.url), "reports/case.json", log_path="reports/log.jsonl")
    assert not d["validated"] and d["final_cause"] == "proven:clipped"
    assert d["final_cause_source"].startswith("experiment_search (llm claim rejected")
