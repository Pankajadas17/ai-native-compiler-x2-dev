"""Tests: the team's models and inputs (BMsemi_Model read-only), the X2 checks and their fault injection, A1's mapping, A4's
tools, and mutation testing of the X2 simulator code."""
import importlib
import importlib.util
import BMsemi_Model.bm_models.core.pe as pe
import copy
import importlib
import json
import numpy as np
import os
import pytest
import shutil
import types as _t
from pathlib import Path
import x2c.agents.llm as lc
from x2c.agents.debug import run_debug_agent
from x2c.agents.llm import Action
from x2c.agents.llm import GroqLLM as _GroqLLM
from x2c.agents.llm import MockDebugLLM
from x2c.agents.llm import MockLLM
from x2c.agents.llm import MockMappingLLM
from x2c.agents.llm import MockPlannerLLM
from x2c.agents.mapping_agent import _Session
from x2c.agents.mapping_agent import run_mapping_agent
from x2c.agents.verification_agent import plan_tests
from x2c.agents.verification_agent import run_agent
from x2c.verification.x2_checks import naive_core_mapper_tiles
from x2c.verification.x2_checks import reproduce_compiler_tiles
from x2c.verification.x2_checks import run_benchmark
from x2c.verification.x2_checks import STAGE_STATUS
from x2c.frontend.bmsemi_models import energy_estimate
from x2c.frontend.bmsemi_models import map_layer
from x2c.frontend.bmsemi_models import schedule_layer
from x2c.verification.x2_checks import x2_matmul
from x2c.verification.x2_checks import x2_matmul_report__x2_adapter as x2_matmul_report
from x2c.verification.x2_checks import x2_vecmat
from x2c.compiler.ir import IRGraph
from x2c.compiler.ir import TensorType
from x2c.compiler.ir import build_ir_from_chain_workload
from x2c.compiler.ir import build_ir_from_compiler_graph
from x2c.compiler.ir import validate_ir
from x2c.compiler.partition import allowed_targets
from x2c.compiler.partition import load_hardware
from x2c.compiler.partition import plan_from_targets
from x2c.compiler.partition import propose_partition_baseline
from x2c.compiler.partition import search_space_size
from x2c.compiler.partition import validate_partition
from x2c.frontend.sources import ReadOnlyRepo
from x2c.frontend.sources import RepoAccessError
from x2c.frontend.sources import discover
from x2c.frontend.bmsemi_models import GRAPH
from x2c.verification.x2_checks import LAYERS
from x2c.verification.x2_checks import validate_compiler_graph
from x2c.frontend.bmsemi_models import all_workloads
from x2c.frontend.bmsemi_models import compiler_v2_workload
from x2c.frontend.bmsemi_models import deepgate_workload
from x2c.frontend.bmsemi_models import mnist_workload
from x2c.frontend.sources import validate_workload
from x2c.frontend.sources import WorkloadSpec
import x2c.verification.debug as debug_tools
import x2c.verification.x2_checks as faults
import x2c.verification.x2_checks as mw
import x2c.verification.mutation as pm
import x2c.verification.agent_tools as tp
import x2c.verification.agent_tools as tools
import x2c.verification.x2_checks as workloads
from x2c.verification.debug import classify_failure
from x2c.verification.x2_checks import grouped_conv_golden__layer_exec as grouped_conv_golden
from x2c.verification.x2_checks import grouped_conv_on_x2__layer_exec as grouped_conv_on_x2
from x2c.verification.x2_checks import input_hw__layer_exec as input_hw
from x2c.verification.x2_checks import compare
from x2c.verification.x2_checks import golden_matmul
from x2c.verification.x2_checks import run_all


def _importable(name):
    try:
        importlib.import_module(name)
        return True
    except ImportError:
        return False


# ====================================================================================================
# test_agent.py
# ====================================================================================================
class _GroqAdapter(_GroqLLM):
    """GroqLLM's own mechanics (protocol, retries, fallbacks) without the end-of-turn check's replies;
    those are tested in test_groq_end_of_turn_reply and tests/test_agent_harness.py."""
    send_text = None


@pytest.fixture(autouse=True)
def _reset_backend():
    yield
    tools.set_x2_backend(None)


def test_agent_healthy_run(tmp_path):
    out = run_agent(MockLLM(), "verify", log_path=str(tmp_path / "log.jsonl"))
    assert out["stopped"] == "finished" and out["steps"] == 1
    assert out["verified_facts_from_report"]["failed"] == 0


def test_agent_investigates_failures(tmp_path):
    tools.set_x2_backend(faults.sign_flip)
    out = run_agent(MockLLM(), "verify", log_path=str(tmp_path / "log.jsonl"))
    assert out["steps"] == 2                                   # run_suite, then get_failures
    facts = out["verified_facts_from_report"]
    assert facts["failed"] > 0 and "sign_inverted" in facts["failure_categories"]
    lines = (tmp_path / "log.jsonl").read_text().splitlines()
    assert [json.loads(l)["tool"] for l in lines] == ["run_suite", "get_failures"]


class _Rogue:
    """An LLM that misbehaves: invents a tool, passes bad args, then loops forever."""
    def start(self, goal, schemas): return Action("tool_calls", calls=[("delete_everything", {})])
    def send_tool_results(self, results): return Action("tool_calls", calls=[("run_suite", {"n_random": 10**9})])


def test_rogue_llm_is_contained(tmp_path):
    out = run_agent(_Rogue(), "verify", max_steps=3, log_path=str(tmp_path / "log.jsonl"))
    assert out["stopped"] == "step_limit_reached"
    entries = [json.loads(l) for l in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert all(e["ok"] is False for e in entries)               # every bad call was rejected


def test_call_tool_blocks_path_escape_and_unknown_args():
    assert "error" in tools.call_tool("get_failures", {"report_path": "../../etc/passwd"})
    assert "error" in tools.call_tool("get_failures", {"report_path": "C:/Windows/x.json"})
    assert "error" in tools.call_tool("run_suite", {"x2_fn": "evil"})
    assert "error" in tools.call_tool("run_suite", {"n_random": 99999})


# ---------------- Groq adapter (fake client; real tool-call message shapes) ----------------


def _gmsg(content=None, calls=None):
    m = _t.SimpleNamespace(content=content, tool_calls=[
        _t.SimpleNamespace(id=cid, function=_t.SimpleNamespace(name=n, arguments=a)) for cid, n, a in (calls or [])] or None)
    return _t.SimpleNamespace(choices=[_t.SimpleNamespace(message=m)])


class _GroqClient:
    def __init__(self, seq):
        self.seq, self.requests = list(seq), []
        self.chat = _t.SimpleNamespace(completions=_t.SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.requests.append({**kw, "messages": list(kw["messages"])})   # snapshot, not a live reference
        x = self.seq.pop(0)
        if isinstance(x, Exception): raise x
        return x


class _HttpErr(Exception):
    def __init__(self, status): super().__init__(f"http {status}"); self.status_code = status


def test_groq_full_loop_and_message_protocol(tmp_path):
    GroqLLM = _GroqAdapter
    c = _GroqClient([_gmsg(calls=[("call_1", "run_suite", '{"n_random": 3}')]), _gmsg(content="All good.")])
    out = run_agent(GroqLLM(model="m", client=c), "verify", log_path=str(tmp_path / "l.jsonl"))
    assert out["llm_summary"] == "All good." and out["verified_facts_from_report"]["total"] == 8
    second = c.requests[1]["messages"]                                   # protocol check
    assert second[-2]["role"] == "assistant" and second[-2]["tool_calls"][0]["id"] == "call_1"
    assert second[-1]["role"] == "tool" and second[-1]["tool_call_id"] == "call_1"
    assert c.requests[0]["tools"][0]["type"] == "function" and c.requests[0]["tool_choice"] == "auto"


def test_groq_bad_json_arguments_are_rejected_safely(tmp_path):
    GroqLLM = _GroqAdapter
    c = _GroqClient([_gmsg(calls=[("c1", "run_suite", "{not json")]), _gmsg(content="gave up")])
    out = run_agent(GroqLLM(model="m", client=c), "verify", log_path=str(tmp_path / "l.jsonl"))
    entries = [json.loads(l) for l in (tmp_path / "l.jsonl").read_text().splitlines()]
    assert entries[0]["ok"] is False and out["llm_summary"] == "gave up"


def test_groq_retry_and_fallback(tmp_path):
    GroqLLM = _GroqAdapter
    c = _GroqClient([_HttpErr(503), _HttpErr(429), _gmsg(content="ok")])
    naps = []
    llm = GroqLLM(model="p", client=c, fallback_models=[], sleep=naps.append)
    assert run_agent(llm, "v", log_path=str(tmp_path / "l.jsonl"))["llm_summary"] == "ok" and naps == [2, 4]
    c2 = _GroqClient([_HttpErr(503), _gmsg(content="fb")])
    llm2 = GroqLLM(model="p", client=c2, fallback_models=["b"], retries=0, sleep=lambda s: None)
    run_agent(llm2, "v", log_path=str(tmp_path / "l2.jsonl"))
    assert llm2.model_used == "b" and c2.requests[-1]["model"] == "b"


def test_groq_auth_error_not_retried(tmp_path):
    GroqLLM = _GroqAdapter
    c = _GroqClient([_HttpErr(401), _gmsg(content="never")])
    with pytest.raises(_HttpErr):
        run_agent(GroqLLM(model="p", client=c, fallback_models=["b"], sleep=lambda s: None), "v",
                  log_path=str(tmp_path / "l.jsonl"))
    assert len(c.requests) == 1


def test_reduced_coverage_is_flagged(tmp_path):
    class Lazy:                                   # an LLM that quietly runs only the 5 fixed cases
        def start(self, g, sch): return Action("tool_calls", calls=[("run_suite", {"n_random": 0})])
        def send_tool_results(self, r): return Action("final", text="all 5 passed")
    out = run_agent(Lazy(), "verify", log_path=str(tmp_path / "l.jsonl"))
    assert out["verified_facts_from_report"]["coverage"] == {"tests_run": 5, "full_suite_size": 25}
    assert any("REDUCED COVERAGE" in w for w in out["warnings"])


def test_full_coverage_has_no_warning(tmp_path):
    out = run_agent(MockLLM(), "verify", log_path=str(tmp_path / "l.jsonl"))
    assert out["warnings"] == []


def test_groq_retired_model_404_falls_through_to_next_model(tmp_path):
    GroqLLM = _GroqAdapter
    c = _GroqClient([_HttpErr(404), _gmsg(content="ok via fallback")])
    naps = []
    llm = GroqLLM(model="retired-model", client=c, fallback_models=["good-model"], sleep=naps.append)
    out = run_agent(llm, "v", log_path=str(tmp_path / "l.jsonl"))
    assert out["llm_summary"] == "ok via fallback" and llm.model_used == "good-model" and naps == []   # no retries on 404


def test_agent_reports_workload_facts(tmp_path):
    class Two:
        def start(self, g, sch): return Action("tool_calls", calls=[("run_suite", {})])
        def send_tool_results(self, r):
            if r[0][0] == "run_suite": return Action("tool_calls", calls=[("run_workloads", {})])
            return Action("final", text="done")
    out = run_agent(Two(), "verify", log_path=str(tmp_path / "l.jsonl"))
    assert out["steps"] == 2 and out["verified_workload_facts"]["total"] == 5
    assert out["verified_workload_facts"]["failed"] == 0 and out["warnings"] == []


# ------------------------------------------------------------ the agent on OpenAI's Agents SDK (stand-in model, no key)
def _scripted(steps):
    def s(messages, request):
        n = sum(1 for m in messages if m.get("role") == "assistant")
        kind, value = steps[min(n, len(steps) - 1)]
        return ("text", value) if kind == "say" else ("tool", kind, value)
    return s


@pytest.fixture
def harness_sdk():
    pytest.importorskip("agents", reason="the agent harness is an optional extra: uv sync --extra agents")
    from tests.helpers import FakeModel
    import x2c.agents.llm as harness
    harness.reset_skipped()
    return FakeModel, harness


def test_on_the_harness_nothing_verified_and_reduced_coverage_are_sent_back(tmp_path, harness_sdk):
    FakeModel, harness = harness_sdk
    steps = [("say", "Everything passes."), ("run_suite", {"n_random": 1}), ("say", "Suite passed."),
             ("run_suite", {}), ("say", "The full suite passed.")]
    with FakeModel(_scripted(steps)) as fm:
        out = run_agent(harness.OpenRouter(model="fake", base_url=fm.url), "verify", log_path=str(tmp_path / "log.jsonl"))
    told = " ".join(str(m.get("content")) for m in fm.all_chat())
    assert "Nothing has been verified yet" in told and "standard tests" in told
    assert out["end_of_turn_sendbacks"] == 2 and out["model"] == "fake" and not out["warnings"]
    facts = out["verified_facts_from_report"]
    assert facts["failed"] == 0 and facts["coverage"]["tests_run"] == facts["coverage"]["full_suite_size"]
    assert "run_suite" in fm.tools_offered() and "get_failures" in fm.tools_offered()


def test_on_the_harness_a_failing_suite_must_be_diagnosed(tmp_path, harness_sdk):
    FakeModel, harness = harness_sdk
    tools.set_x2_backend(faults.sign_flip)
    steps = [("run_suite", {}), ("say", "Some tests failed."), ("get_failures", {}), ("say", "The output sign is inverted.")]
    with FakeModel(_scripted(steps)) as fm:
        out = run_agent(harness.OpenRouter(model="fake", base_url=fm.url), "verify", log_path=str(tmp_path / "log.jsonl"))
    assert out["end_of_turn_sendbacks"] == 1
    assert out["verified_facts_from_report"]["failed"] > 0 and "sign_inverted" in out["verified_facts_from_report"]["failure_categories"]


def test_groq_end_of_turn_reply(tmp_path):
    """The real Groq adapter in the small fallback loop gets the same end-of-turn check as OpenAI's Agents SDK:
    a reduced suite is sent back, and the reply reaches the model as a user message."""
    from x2c.agents.llm import GroqLLM
    c = _GroqClient([_gmsg(calls=[("c1", "run_suite", '{"n_random": 3}')]), _gmsg(content="All good."),
                     _gmsg(calls=[("c2", "run_suite", "{}")]), _gmsg(content="All good, full suite.")])
    out = run_agent(GroqLLM(model="m", client=c, fallback_models=[]), "verify", log_path=str(tmp_path / "l.jsonl"))
    assert out["end_of_turn_sendbacks"] == 1 and out["llm_summary"] == "All good, full suite." and not out["warnings"]
    third = c.requests[2]["messages"]
    assert third[-1]["role"] == "user" and "standard tests" in third[-1]["content"]


# ====================================================================================================
# test_benchmark.py
# ====================================================================================================
CV2 = "bm_compiler_v2_tiny_mobilenetv2"


@pytest.fixture(scope="module")
def good_report(tmp_path_factory):
    return run_benchmark(workload_ids=[CV2], report_path=str(tmp_path_factory.mktemp("b") / "r.json"))


def test_compiler_workload_passes_all_stages_it_covers(good_report):
    r = good_report
    assert r["passed"] == r["total"] == 37                         # graph + IR + partition + 17 tile checks + 17 layers on X2
    assert {x["stage"] for x in r["results"]} == {"S02", "S03", "S04"}
    assert r["repo_read_only_check"] == {"consumed_files_unchanged": True, "no_new_pycache_in_repo": True}
    assert [f["id"] for f in r["findings"]] == ["F2_boundary_traffic_baseline", "F1_naive_core_mapper_vs_compiler"] and len(r["findings"][1]["layers"]) == 9
    assert r["plans"][CV2]["totals"]["x2_tiles"] == 24 and r["plans"][CV2]["totals"]["boundary_bytes"] == 2480


def test_stage_table_is_honest():
    st = {s["id"]: s["status"] for s in STAGE_STATUS}
    assert st["S01"] == st["S02"] == st["S10"] == "implemented"         # S10: every chip-flow bitstream is audited
    assert all(st[k] == "partial" for k in ("S03", "S04", "S05", "S06", "S07-S09", "S11"))
    assert st["S12"] == "not_implemented"
    assert set(st.values()) <= {"implemented", "partial", "not_implemented"}


def test_stage_table_points_at_code_that_exists_and_says_what_is_missing():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    for s in STAGE_STATUS:
        if s["status"] != "not_implemented":
            assert s.get("where"), s["id"]
            for p in s["where"]:
                assert (root / p).is_file(), (s["id"], p)
        if s["status"] != "implemented":
            assert s.get("missing"), s["id"]                            # a partial stage must say what it lacks


def test_report_is_deterministic_and_auditable(good_report, tmp_path):
    again = run_benchmark(workload_ids=[CV2], report_path=str(tmp_path / "r2.json"))
    assert again["result_digest_sha256"] == good_report["result_digest_sha256"]
    src = good_report["source"]
    assert src["repo_commit"] and all(f["path"] and f["size"] > 0 for f in src["consumed_files"])
    assert any(f["sha256_lf"] for f in src["consumed_files"])
    assert good_report["level"].endswith("NOT silicon)")


def test_run_never_modifies_the_repository(tmp_path):
    repo = ReadOnlyRepo()
    def state():
        return {p: (repo.path(p).stat().st_size, repo.path(p).stat().st_mtime_ns)
                for d in ("projects/2_building_blocks/Neuromorphic_compiler_V2", "projects/3_example_models/Deep_gate") for p in repo.walk(d)}
    before, caches = state(), repo.pycache_dirs()
    run_benchmark(repo, workload_ids=[CV2], report_path=str(tmp_path / "r.json"))
    assert state() == before and repo.pycache_dirs() == caches


def test_unknown_workload_is_rejected():
    with pytest.raises(ValueError, match="unknown workload ids"):
        run_benchmark(workload_ids=["nope"], report_path=None)


# ---------------------------------------------------------------- failures flow into the existing agents
def test_wrong_x2_is_detected_and_the_debug_agent_diagnoses_it():
    flipped = lambda W, v: (-x2_vecmat(W, v)[0], 0)
    rep = run_benchmark(workload_ids=[CV2], vecmat=flipped, report_path="reports/_bench_flip.json")
    try:
        assert rep["passed"] < rep["total"] and any(not r["passed"] for r in rep["results"] if r["stage"] == "S02")
        d = debug_tools.diagnose_report("reports/_bench_flip.json")
        assert d["report_kind"].startswith("workload_report") and "sign_inverted" in d["failure_categories"]
        out = run_debug_agent(MockDebugLLM(), "reports/_bench_flip.json", log_path="reports/_bench_flip_log.jsonl")
        assert out["final_cause"] == "output_sign_inverted"
    finally:
        for p in ("reports/_bench_flip.json", "reports/_bench_flip_log.jsonl"):
            if os.path.exists(p): os.remove(p)


def test_wrong_mapping_is_detected_as_a_dropped_fold():
    rep = run_benchmark(workload_ids=[CV2], mapping_transform=faults.drop_last_fold, report_path="reports/_bench_fold.json")
    try:
        assert rep["passed"] < rep["total"]
        assert "mapper_dropped_fold" in debug_tools.diagnose_report("reports/_bench_fold.json")["rule_based_candidates"]
    finally:
        os.remove("reports/_bench_fold.json")


def test_compiler_tile_mismatch_would_be_reported(monkeypatch, tmp_path):
    import x2c.verification.x2_checks as b
    monkeypatch.setattr(b, "reproduce_compiler_tiles", lambda L, rows=64: 99)
    rep = b.run_benchmark(workload_ids=[CV2], report_path=str(tmp_path / "r.json"))
    bad = [r for r in rep["results"] if r["stage"] == "S04" and not r["passed"]]
    assert len(bad) == 17 and bad[0]["reason"] == "tile_count_mismatch"


# ---------------------------------------------------------------- tools for the agents
def test_list_workloads_tool():
    out = tools.call_tool("list_workloads", {})
    assert {w["id"] for w in out["workloads"]} == {CV2, "bm_deepgate_ad01_int8", "bm_mnist_edge_filter"}
    assert out["repo_commit"] and {s["id"]: s["status"] for s in out["stage_status"]}["S05"] == "partial"


def test_run_benchmark_tool_is_safe_and_works(tmp_path):
    assert "error" in tools.call_tool("run_benchmark", {"workload_id": "../../etc"})
    assert "error" in tools.call_tool("run_benchmark", {"report_path": "../x.json"})
    assert "error" in tools.call_tool("run_benchmark", {"vecmat": "evil"})
    assert "error" in tools.call_tool("run_benchmark", {"mapping_transform": "evil"})
    out = tools.call_tool("run_benchmark", {"workload_id": CV2, "report_path": "reports/_bench_tool.json"})
    try:
        assert out["total"] == out["passed"] == 37 and out["failed"] == [] and out["findings"] == ["F2_boundary_traffic_baseline", "F1_naive_core_mapper_vs_compiler"]
    finally:
        os.remove("reports/_bench_tool.json")


def test_verification_agent_reports_benchmark_facts(tmp_path):
    class L:
        def start(self, g, s, system_prompt=None): return Action("tool_calls", calls=[("run_benchmark", {"workload_id": CV2, "report_path": "reports/_bench_agent.json"})])
        def send_tool_results(self, r): return Action("final", text="done")
    try:
        out = run_agent(L(), "verify", log_path=str(tmp_path / "l.jsonl"))
        assert out["verified_benchmark_facts"]["total"] == 37 and out["verified_benchmark_facts"]["failed"] == 0
    finally:
        if os.path.exists("reports/_bench_agent.json"): os.remove("reports/_bench_agent.json")


@pytest.mark.slow
def test_full_benchmark_all_three_workloads(tmp_path):
    rep = run_benchmark(report_path=str(tmp_path / "full.json"))
    assert rep["passed"] == rep["total"] == 44 and len(rep["workloads"]) == 3


# ---------------------------------------------------------------- digest must not depend on the OS line endings
def _mini_repo(tmp_path, crlf, mutate=None):
    from x2c.frontend.bmsemi_models import GRAPH
    from x2c.verification.x2_checks import LAYERS
    from x2c.frontend.sources import COMPILER_V2
    real = ReadOnlyRepo()
    for rel in ("catalog.json", GRAPH, LAYERS, f"{COMPILER_V2}/artifacts/maestro_schedule.json"):
        data = real.path(rel).read_bytes().replace(b"\r\n", b"\n")
        if mutate and rel == LAYERS:
            data = mutate(data)
        dst = tmp_path / rel; dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data.replace(b"\n", b"\r\n") if crlf else data)
    return ReadOnlyRepo(tmp_path)


def test_digest_is_identical_for_lf_and_crlf_checkouts(tmp_path):
    (tmp_path / "lf").mkdir(); (tmp_path / "crlf").mkdir()
    a = run_benchmark(_mini_repo(tmp_path / "lf", False), [CV2], report_path=None)
    b = run_benchmark(_mini_repo(tmp_path / "crlf", True), [CV2], report_path=None)
    sizes = lambda r: [f["size"] for f in r["source"]["consumed_files"]]
    assert sizes(a) != sizes(b)                                         # the on-disk bytes really differ ...
    assert a["results"] == b["results"] and a["result_digest_sha256"] == b["result_digest_sha256"]   # ... the audit identity does not


def test_digest_changes_when_the_source_content_changes(tmp_path):
    (tmp_path / "a").mkdir(); (tmp_path / "b").mkdir()
    base = run_benchmark(_mini_repo(tmp_path / "a", False), [CV2], report_path=None)
    changed = run_benchmark(_mini_repo(tmp_path / "b", False, mutate=lambda d: d.replace(b'"expected_tile_count": 1', b'"expected_tile_count": 1 ', 1)),
                            [CV2], report_path=None)
    assert changed["result_digest_sha256"] != base["result_digest_sha256"]


# ====================================================================================================
# test_debug_agent.py
# ====================================================================================================
BENCH = [("sign_flip", "matmul", faults.sign_flip, "output_sign_inverted"),
         ("off_by_one", "matmul", faults.off_by_one, "constant_offset"),
         ("doubled", "matmul", faults.doubled, "output_scaled"),
         ("transposed_output", "matmul", faults.transposed_output, "output_transposed"),
         ("transposed_weights", "matmul", faults.transposed_weights, "weight_orientation_transposed"),
         ("drop_fold", "workload", faults.drop_last_fold, "mapper_dropped_fold"),
         ("drop_channel", "workload", faults.drop_last_output_channel, "mapper_dropped_output_channel")]


@pytest.fixture
def make_report():
    made = []
    debug_tools.set_blind_mode(False)
    def make(label, kind, fault):
        path = f"reports/_t_{label}.json"; made.append(path)
        if kind == "matmul":
            tools.run_suite(report_path=path, x2_fn=fault)
        else:
            tools.run_workloads(report_path=path, mapping_transform=fault)
        return path
    yield make
    tools.set_x2_backend(None); workloads.set_mapping_transform(None)
    for p in made:
        if os.path.exists(p): os.remove(p)


@pytest.mark.parametrize("label,kind,fault,truth", BENCH)
def test_agent_finds_each_injected_bug(label, kind, fault, truth, make_report, tmp_path):
    path = make_report(label, kind, fault)
    out = run_debug_agent(MockDebugLLM(), path, log_path=str(tmp_path / "l.jsonl"))
    assert out["diagnosis"]["cause_id"] == truth, out
    assert out["validated"] and out["agrees_with_rules"]


class Scripted:
    def __init__(self, answer): self.answer = answer
    def start(self, goal, schemas, system_prompt=None):
        self.path = goal.split("report_path=")[1]
        return Action("tool_calls", calls=[("diagnose_report", {"report_path": self.path})])
    def send_tool_results(self, r): return Action("final", text=self.answer)


def test_cause_inconsistent_with_evidence_is_flagged(make_report, tmp_path):
    path = make_report("off_by_one", "matmul", faults.off_by_one)
    wrong = json.dumps({"cause_id": "output_sign_inverted", "confidence": "high", "explanation": "x",
                        "proposed_fix": "y", "next_check": "z"})
    out = run_debug_agent(Scripted(wrong), path, log_path=str(tmp_path / "l.jsonl"))
    assert out["validation"]["cause_known"] and not out["validation"]["supported_by_evidence"] and not out["validated"]
    assert out["agrees_with_rules"] is False


def test_invented_cause_and_non_json_are_rejected(make_report, tmp_path):
    path = make_report("sign_flip", "matmul", faults.sign_flip)
    inv = run_debug_agent(Scripted('{"cause_id": "gremlins_in_the_chip"}'), path, log_path=str(tmp_path / "a.jsonl"))
    assert not inv["validation"]["cause_known"] and not inv["validated"]
    nj = run_debug_agent(Scripted("it is probably the sign"), path, log_path=str(tmp_path / "b.jsonl"))
    assert nj["diagnosis"] is None and not nj["validated"] and nj["raw_answer"]


def test_unknown_is_an_allowed_honest_answer(make_report, tmp_path):
    path = make_report("sign_flip", "matmul", faults.sign_flip)
    out = run_debug_agent(Scripted('{"cause_id": "unknown", "confidence": "low"}'), path, log_path=str(tmp_path / "l.jsonl"))
    assert out["validated"] is True and out["agrees_with_rules"] is False


def test_debug_tools_reject_bad_calls():
    assert "error" in debug_tools.call_debug_tool("diagnose_report", {"report_path": "../../etc/passwd"})
    assert "error" in debug_tools.call_debug_tool("diagnose_report", {"report_path": "C:/x.json"})
    assert "error" in debug_tools.call_debug_tool("rm_rf", {})
    assert "error" in debug_tools.call_debug_tool("check_hypothesis", {"report_path": "reports/x.json", "evil": 1})


def test_hypothesis_and_reproduce_tools(make_report):
    path = make_report("sign_flip", "matmul", faults.sign_flip)
    ok = debug_tools.check_hypothesis(path, "fixed_2x2", "negated")
    assert ok["explains_failure"] is True
    assert debug_tools.check_hypothesis(path, "fixed_2x2", "transposed")["explains_failure"] is False
    assert "error" in debug_tools.check_hypothesis(path, "fixed_2x2", "magic")
    tools.set_x2_backend(faults.sign_flip)                           # same bug active -> reproducible
    assert debug_tools.reproduce_failure(path, "fixed_2x2")["reproduced"] is True
    tools.set_x2_backend(None)                                       # bug "fixed" -> no longer reproduces
    assert debug_tools.reproduce_failure(path, "fixed_2x2")["reproduced"] is False
    assert "error" in debug_tools.reproduce_failure(path, "no_such_test")


# ---------- Groq "final answer as a fake tool call" recovery ----------


class GroqLLM(_GroqLLM):
    """GroqLLM's own mechanics (protocol, retries, fallbacks, recoveries) without the end-of-turn check's replies;
    those are tested in test_agent.py::test_groq_end_of_turn_reply and tests/test_agent_harness.py."""
    send_text = None


class _ToolUseFailed(Exception):
    def __init__(self, failed_generation):
        super().__init__("Error code: 400 - tool_use_failed")
        self.status_code = 400
        self.body = {"error": {"code": "tool_use_failed", "message": "bad", "failed_generation": failed_generation}}


def _debug_client(path, failure):
    return _GroqClient([_gmsg(calls=[("c1", "diagnose_report", json.dumps({"report_path": path}))]), failure])


def test_groq_pseudo_tool_answer_is_recovered_and_still_validated(make_report, tmp_path):
    path = make_report("sign_flip", "matmul", faults.sign_flip)
    answer = {"cause_id": "output_sign_inverted", "confidence": "high", "explanation": "e", "proposed_fix": "f", "next_check": "n"}
    fail = _ToolUseFailed(json.dumps({"name": "json", "arguments": answer}))
    llm = GroqLLM(model="m", client=_debug_client(path, fail), fallback_models=[], sleep=lambda s: None)
    out = run_debug_agent(llm, path, log_path=str(tmp_path / "l.jsonl"))
    assert out["diagnosis"]["cause_id"] == "output_sign_inverted" and out["validated"] and out["llm_recovered_answers"] == 1


def test_recovered_wrong_answer_is_still_rejected_by_validator(make_report, tmp_path):
    path = make_report("off_by_one", "matmul", faults.off_by_one)
    fail = _ToolUseFailed(json.dumps({"name": "json", "arguments": {"cause_id": "output_sign_inverted"}}))
    llm = GroqLLM(model="m", client=_debug_client(path, fail), fallback_models=[], sleep=lambda s: None)
    out = run_debug_agent(llm, path, log_path=str(tmp_path / "l.jsonl"))
    assert out["llm_recovered_answers"] == 1 and not out["validated"]


def test_unrecoverable_tool_use_failures_are_recorded_not_guessed(make_report, tmp_path):
    path = make_report("sf_unrec", "matmul", faults.sign_flip)
    for fg in (json.dumps({"name": "diagnose_report", "arguments": "garbage"}),   # a REAL tool, malformed: we do not guess its answer
               "not json at all"):
        llm = GroqLLM(model="m", client=_debug_client(path, _ToolUseFailed(fg)), fallback_models=[], sleep=lambda s: None)
        out = run_debug_agent(llm, path, log_path=str(tmp_path / "l.jsonl"))
        assert out["diagnosis"] is None and out["stopped"] == "llm_error"        # nothing was invented from the bad text
        assert out["final_cause"] == "output_sign_inverted" and "llm unavailable" in out["final_cause_source"]


def test_recovery_works_on_a_real_groq_sdk_error_object():
    httpx = pytest.importorskip("httpx"); groq = pytest.importorskip("groq")
    fg = json.dumps({"name": "json", "arguments": {"cause_id": "constant_offset", "confidence": "high"}})
    payload = {"error": {"message": "Tool call validation failed", "type": "invalid_request_error",
                         "code": "tool_use_failed", "failed_generation": fg}}
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    err = groq.Groq(api_key="x")._make_status_error_from_response(httpx.Response(400, json=payload, request=req))
    llm = GroqLLM(model="m", client=_GroqClient([]), fallback_models=[])
    llm._tools = [{"type": "function", "function": {"name": "diagnose_report"}}]
    assert json.loads(llm._recover_answer(err))["cause_id"] == "constant_offset"


# ---------- stricter rules, blind mode, unseen bugs ----------
UNSEEN = [("clipped_output", faults.clipped_output), ("stale_accumulator", faults.stale_accumulator)]


@pytest.mark.parametrize("label,fault", UNSEEN)
def test_rules_say_unknown_for_unseen_bugs(label, fault, make_report):
    path = make_report("u_" + label, "matmul", fault)
    assert debug_tools.diagnose_report(path)["rule_based_candidates"] == []


@pytest.mark.parametrize("label,fault", UNSEEN)
def test_overconfident_llm_on_unseen_bug_is_not_validated(label, fault, make_report, tmp_path):
    path = make_report("u_" + label, "matmul", fault)
    for claim in ("mapper_dropped_output_channel", "weight_orientation_transposed"):
        out = run_debug_agent(Scripted(json.dumps({"cause_id": claim, "confidence": "high"})), path,
                              log_path=str(tmp_path / "l.jsonl"))
        assert not out["validated"] and not out["validation"]["supported_by_evidence"]
        assert out["final_cause"].startswith("proven:")                  # G97: the wrong claim never wins
    honest = run_debug_agent(Scripted(json.dumps({"cause_id": "unknown", "confidence": "low"})), path,
                             log_path=str(tmp_path / "m.jsonl"))
    # G97: an experiment proves the exact cause, so "unknown" is no longer the best answer; the system gives the proof
    assert honest["final_cause"].startswith("proven:") and honest["proof"]["holds"]


def test_mock_agent_answers_unknown_on_unseen_bug_and_the_system_proves_the_cause(make_report, tmp_path):
    path = make_report("u_clip", "matmul", faults.clipped_output)
    out = run_debug_agent(MockDebugLLM(), path, log_path=str(tmp_path / "l.jsonl"))
    assert out["diagnosis"]["cause_id"] == "unknown"                     # the stand-in knows only the rules
    assert out["final_cause"] == "proven:clipped" and out["proof"]["params"] == {"lo": -20.0, "hi": 20.0}
    assert out["final_cause_source"].startswith("experiment_search")


def test_blind_mode_hides_the_answer_key(make_report):
    path = make_report("blind", "matmul", faults.sign_flip)
    debug_tools.set_blind_mode(True)
    try:
        d = debug_tools.diagnose_report(path)
        assert "rule_based_candidates" not in d and "candidate_details" not in d
        assert d["failure_categories"] and d["examples"]          # the evidence is still there
    finally:
        debug_tools.set_blind_mode(False)
    assert "rule_based_candidates" in debug_tools.diagnose_report(path)


def test_prompt_contains_cause_menu_but_no_ranking():
    from x2c.agents.debug import DEBUG_PROMPT
    assert "mapper_dropped_fold:" in DEBUG_PROMPT and "unknown:" in DEBUG_PROMPT


def test_mapper_causes_never_proposed_for_plain_matmul_reports(make_report):
    path = make_report("sf", "matmul", faults.sign_flip)
    assert not [c for c in debug_tools.diagnose_report(path)["rule_based_candidates"] if c.startswith("mapper_")]


# ---------- system-level decision: validated LLM > rules fallback > unknown ----------
def _claim(c): return json.dumps({"cause_id": c, "confidence": "high"})


def test_system_overrides_overconfident_llm_on_unseen_bug(make_report, tmp_path):
    path = make_report("u_stale", "matmul", faults.stale_accumulator)
    out = run_debug_agent(Scripted(_claim("mapper_dropped_output_channel")), path, log_path=str(tmp_path / "l.jsonl"))
    assert out["diagnosis"]["cause_id"] == "mapper_dropped_output_channel"      # what the raw LLM said
    assert out["final_cause"] == "proven:running_sum" and out["final_cause_source"].startswith("experiment_search (llm claim rejected")


def test_system_falls_back_to_rules_when_llm_is_wrong_on_a_known_bug(make_report, tmp_path):
    path = make_report("off1", "matmul", faults.off_by_one)
    out = run_debug_agent(Scripted(_claim("output_sign_inverted")), path, log_path=str(tmp_path / "l.jsonl"))
    assert out["final_cause"] == "constant_offset" and out["final_cause_source"].startswith("rules_fallback")


def test_system_uses_llm_answer_when_validated_and_honest_unknown_is_confirmed(make_report, tmp_path):
    p1 = make_report("sf", "matmul", faults.sign_flip)
    ok = run_debug_agent(Scripted(_claim("output_sign_inverted")), p1, log_path=str(tmp_path / "a.jsonl"))
    assert ok["final_cause"] == "output_sign_inverted" and ok["final_cause_source"] == "llm_validated"
    # a bug that neither a rule nor an experiment explains: an honest "unknown" is confirmed
    noisy = faults._mutate(lambda o: o + (np.arange(o.size).reshape(o.shape) % 3))
    p2 = make_report("u_noise", "matmul", noisy)
    unk = run_debug_agent(Scripted(_claim("unknown")), p2, log_path=str(tmp_path / "b.jsonl"))
    assert unk["final_cause"] == "unknown" and unk["final_cause_source"] == "llm_unknown_confirmed_by_rules"


def test_no_json_falls_back_to_rules(make_report, tmp_path):
    path = make_report("sf2", "matmul", faults.sign_flip)
    out = run_debug_agent(Scripted("probably the sign"), path, log_path=str(tmp_path / "l.jsonl"))
    assert out["final_cause"] == "output_sign_inverted" and "no usable llm answer" in out["final_cause_source"]


def test_report_kind_and_menu_applicability(make_report):
    from x2c.agents.debug import DEBUG_PROMPT
    assert debug_tools.diagnose_report(make_report("k1", "matmul", faults.sign_flip))["report_kind"].startswith("matmul_suite")
    assert debug_tools.diagnose_report(make_report("k2", "workload", faults.drop_last_fold))["report_kind"].startswith("workload_report")
    assert "applies only to" in DEBUG_PROMPT and "NEVER for plain matmul reports" in DEBUG_PROMPT


# ---------- last-chance turn (force_final) and holdout bugs ----------
@pytest.mark.parametrize("name", ["swap_first_two_columns", "int8_wraparound", "zero_last_row"])
def test_rules_say_unknown_for_holdout_bugs(name, make_report):
    path = make_report("h_" + name, "matmul", getattr(faults, name))
    assert debug_tools.diagnose_report(path)["rule_based_candidates"] == []


def test_groq_last_round_forbids_tools_and_agent_gets_an_answer(make_report, tmp_path):
    path = make_report("sf_last", "matmul", faults.sign_flip)
    call = lambda cid: _gmsg(calls=[(cid, "diagnose_report", json.dumps({"report_path": path}))])
    answer = json.dumps({"cause_id": "output_sign_inverted", "confidence": "high"})
    c = _GroqClient([call("c1"), call("c2"), _gmsg(content=answer)])
    out = run_agent_for_test(GroqLLM(model="m", client=c, fallback_models=[], sleep=lambda s: None), path, tmp_path)
    assert [r["tool_choice"] for r in c.requests] == ["auto", "auto", "none"]
    assert out["stopped"] == "finished" and out["final_cause"] == "output_sign_inverted"


def run_agent_for_test(llm, path, tmp_path, max_steps=2):
    return run_debug_agent(llm, path, max_steps=max_steps, log_path=str(tmp_path / "l.jsonl"))


# ---------- LLM outage: 404 semantics and graceful degradation ----------
class _Http(Exception):
    def __init__(self, status): super().__init__(f"http {status}"); self.status_code = status


def test_404_on_a_model_that_worked_before_is_retried_not_skipped():
    from x2c.agents.llm import call_with_fallback
    calls, naps = [], []
    def attempt(m):
        calls.append(m)
        if m == "good" and calls.count("good") == 2:          # the 2nd call to a previously-good model 404s once
            raise _Http(404)
        return "ok"
    good = set()
    assert call_with_fallback(["good", "other"], attempt, 3, naps.append, good)[0] == "good"
    out = call_with_fallback(["good", "other"], attempt, 3, naps.append, good)   # 404 once, then success
    assert out[0] == "good" and naps == [2]


def test_404_on_a_model_that_never_worked_skips_immediately():
    from x2c.agents.llm import call_with_fallback
    naps, seen = [], []
    def attempt(m):
        seen.append(m)
        if m == "retired": raise _Http(404)
        return "ok"
    assert call_with_fallback(["retired", "alive"], attempt, 3, naps.append, set())[0] == "alive"
    assert naps == [] and seen == ["retired", "alive"]


def test_llm_outage_still_yields_a_rule_based_system_answer(make_report, tmp_path):
    path = make_report("sf_out", "matmul", faults.sign_flip)
    c = _GroqClient([_Http(404)] * 20)
    llm = GroqLLM(model="a", client=c, fallback_models=["b"], retries=1, sleep=lambda s: None)
    out = run_debug_agent(llm, path, log_path=str(tmp_path / "l.jsonl"))
    assert out["stopped"] == "llm_unavailable" and out["llm_error"]
    assert out["final_cause"] == "output_sign_inverted" and "llm unavailable" in out["final_cause_source"]
    path2 = make_report("clip_out", "matmul", faults.clipped_output)
    llm2 = GroqLLM(model="a", client=_GroqClient([_Http(503)] * 20), fallback_models=[], retries=0, sleep=lambda s: None)
    out2 = run_debug_agent(llm2, path2, log_path=str(tmp_path / "m.jsonl"))
    assert out2["final_cause"] == "proven:clipped" and "llm unavailable" in out2["final_cause_source"]   # G97: code's search


def test_auth_errors_still_raise_instead_of_being_hidden(make_report, tmp_path):
    path = make_report("sf_auth", "matmul", faults.sign_flip)
    llm = GroqLLM(model="a", client=_GroqClient([_Http(401)]), fallback_models=[], sleep=lambda s: None)
    with pytest.raises(_Http):
        run_debug_agent(llm, path, log_path=str(tmp_path / "l.jsonl"))


# ---------- time budget, request timeouts, live progress ----------
def test_time_budget_stops_endless_retries():
    from x2c.agents.llm import LLMUnavailable, call_with_fallback
    clock = {"t": 0.0}
    def fake_clock(): return clock["t"]
    def sleeper(s): clock["t"] += s
    def attempt(m): clock["t"] += 30; raise _Http(503)           # every call burns 30 s and fails
    with pytest.raises(LLMUnavailable) as e:
        call_with_fallback(["a", "b"], attempt, 5, sleeper, set(), deadline=100.0, clock=fake_clock)
    assert "time budget exceeded" in str(e.value) and clock["t"] < 140      # stopped near the 100 s budget


def test_groq_client_gets_explicit_timeout_and_no_hidden_retries(monkeypatch):
    pytest.importorskip("groq")
    monkeypatch.setenv("GROQ_API_KEY", "dummy")
    llm = GroqLLM()
    assert llm.client.max_retries == 0 and float(llm.client.timeout) == 45.0


def test_budget_is_enforced_per_conversation(make_report, tmp_path):
    path = make_report("sf_budget", "matmul", faults.sign_flip)
    clock = {"t": 0.0}
    class Slow(_GroqClient):
        def _create(self, **kw):
            clock["t"] += 50; raise _Http(503)
    llm = GroqLLM(model="a", client=Slow([]), fallback_models=["b"], retries=5, sleep=lambda s: clock.__setitem__("t", clock["t"] + s))
    llm.clock = lambda: clock["t"]; llm.time_budget_s = 120
    out = run_debug_agent(llm, path, log_path=str(tmp_path / "l.jsonl"))
    assert out["stopped"] == "llm_unavailable" and "time budget" in out["llm_error"]
    assert out["final_cause"] == "output_sign_inverted"            # the rule-based system still answers


# ---------- candidate-model sanity (audio models, terms acceptance, over-long chains) ----------
class _Bad400(Exception):
    def __init__(self, msg): super().__init__(msg); self.status_code = 400


def test_non_chat_models_are_dropped_and_the_chain_is_capped():
    from x2c.agents.llm import filter_chat_models
    llm = GroqLLM(model="openai/gpt-oss-120b", client=_GroqClient([]),
                  fallback_models=["whisper-large-v3", "canopylabs/orpheus-v1-english", "openai/gpt-oss-20b", "x", "y"])
    assert llm.fallbacks == ["openai/gpt-oss-20b", "x"] and len(llm.notes) == 2
    assert "whisper" in llm.describe() or "ignored" in llm.describe()
    assert filter_chat_models(["a", "whisper-large-v3-turbo"]) == (["a"], ["whisper-large-v3-turbo"])


def test_explicit_audio_model_is_rejected_with_a_clear_message():
    with pytest.raises(ValueError, match="not a chat"):
        GroqLLM(model="whisper-large-v3-turbo", client=_GroqClient([]))


@pytest.mark.parametrize("msg", ["The model `x` does not support chat completions",
                                 "The model `y` requires terms acceptance. Please have an admin accept",
                                 "`tool calling` is not supported with this model"])
def test_400_model_unsuitable_skips_to_next_model_instead_of_crashing(msg, make_report, tmp_path):
    path = make_report("sf_unsuit", "matmul", faults.sign_flip)
    answer = json.dumps({"cause_id": "output_sign_inverted", "confidence": "high"})
    seen = []
    class C(_GroqClient):
        def _create(self, **kw):
            seen.append(kw["model"])
            if kw["model"] == "bad-primary": raise _Bad400(msg)
            return super()._create(**kw)
    c = C([_gmsg(calls=[("c1", "diagnose_report", json.dumps({"report_path": path}))]), _gmsg(content=answer)])
    llm = GroqLLM(model="bad-primary", client=c, fallback_models=["good"], sleep=lambda s: None)
    out = run_debug_agent(llm, path, log_path=str(tmp_path / "l.jsonl"))
    assert out["final_cause"] == "output_sign_inverted" and llm.model_used == "good" and seen[0] == "bad-primary"


def test_other_provider_errors_are_recorded_and_the_rules_still_answer(make_report, tmp_path):
    path = make_report("sf_400", "matmul", faults.sign_flip)
    llm = GroqLLM(model="m", client=_GroqClient([_Bad400("some unrelated bad request")]), fallback_models=["n"], sleep=lambda s: None)
    out = run_debug_agent(llm, path, log_path=str(tmp_path / "l.jsonl"))
    assert out["stopped"] == "llm_error" and "unrelated bad request" in out["llm_error"]       # visible, not hidden
    assert out["final_cause"] == "output_sign_inverted" and "llm unavailable" in out["final_cause_source"]


def test_programming_errors_are_never_swallowed(make_report, tmp_path):
    path = make_report("sf_prog", "matmul", faults.sign_flip)
    class Broken(_GroqClient):
        def _create(self, **kw): raise TypeError("a real bug in our code")
    llm = GroqLLM(model="m", client=Broken([]), fallback_models=[], sleep=lambda s: None)
    with pytest.raises(TypeError):
        run_debug_agent(llm, path, log_path=str(tmp_path / "l.jsonl"))


# ---------- transposition evidence in interface errors (ambiguity found in the real Groq run) ----------
def test_transposed_weights_report_points_to_the_specific_cause_only(make_report):
    path = make_report("tw_ev", "matmul", faults.transposed_weights)
    c = debug_tools.diagnose_report(path)["rule_based_candidates"]
    assert c[0] == "weight_orientation_transposed" and "adapter_interface_mismatch" not in c


def test_a_transposed_weights_report_never_supports_a_transposed_output(make_report, tmp_path):
    # run #41: the model answered output_transposed for transposed weights (the square 'identity' case looks
    # transposed) and the system accepted it; the non-square shape errors prove the weights are transposed
    path = make_report("tw_out", "matmul", faults.transposed_weights)
    c = debug_tools.diagnose_report(path)["rule_based_candidates"]
    assert "output_transposed" not in c and c[0] == "weight_orientation_transposed"
    out = run_debug_agent(Scripted(json.dumps({"cause_id": "output_transposed", "confidence": "high",
                                               "explanation": "identity: actual is the transpose of expected"})), path,
                          log_path=str(tmp_path / "l.jsonl"))
    assert not out["validated"] and out["final_cause"] == "weight_orientation_transposed"
    real = make_report("to_real", "matmul", faults.transposed_output)     # a real transposed output still is one
    assert debug_tools.diagnose_report(real)["rule_based_candidates"][0] == "output_transposed"


def test_transposition_evidence_parser():
    from x2c.verification.debug import transposed_weight_evidence as ev
    assert ev("ValueError: incompatible shapes (2, 3) @ (4, 3)") is True          # inner dim fits B's 2nd dim
    assert ev("ValueError: incompatible shapes (8, 1) @ (8, 1)") is True
    assert ev("ValueError: incompatible shapes (2, 3) @ (5, 4)") is False         # fits neither orientation
    assert ev("dimension mismatch: weights (4, 3), vec (3,)") is True
    assert ev("dimension mismatch: weights (4, 5), vec (3,)") is False
    assert ev("something else") is None


def test_generic_shape_errors_still_map_to_the_adapter_cause():
    from x2c.verification.debug import rule_based_candidates
    f = [{"diagnosis": {"category": "interface_error"}, "error": "ValueError: incompatible shapes (2, 3) @ (5, 4)"}]
    assert rule_based_candidates(f) == ["adapter_interface_mismatch"]
    f = [{"diagnosis": {"category": "interface_error"}, "error": "ValueError: boom"}]       # unparseable: both stay possible
    assert set(rule_based_candidates(f)) == {"adapter_interface_mismatch", "weight_orientation_transposed"}


def test_vague_llm_answer_is_rejected_when_a_specific_cause_explains_the_evidence(make_report, tmp_path):
    path = make_report("tw_vague", "matmul", faults.transposed_weights)
    out = run_debug_agent(Scripted(json.dumps({"cause_id": "adapter_interface_mismatch", "confidence": "high"})), path,
                          log_path=str(tmp_path / "l.jsonl"))
    assert not out["validated"] and out["final_cause"] == "weight_orientation_transposed"


# ---------- 'Tool choice is none, but model called a tool' (seen with gpt-oss on the forced-final turn) ----------
def test_tool_choice_none_violation_recovers_from_failed_generation(make_report, tmp_path):
    path = make_report("tc1", "matmul", faults.sign_flip)
    answer = {"cause_id": "output_sign_inverted", "confidence": "high"}
    err = type("E", (Exception,), {})("Error code: 400 - Tool choice is none, but model called a tool")
    err.status_code = 400
    err.body = {"error": {"message": "Tool choice is none, but model called a tool", "code": "tool_use_failed",
                          "failed_generation": json.dumps({"name": "json", "arguments": answer})}}
    c = _GroqClient([_gmsg(calls=[("c1", "diagnose_report", json.dumps({"report_path": path}))]), err])
    llm = GroqLLM(model="m", client=c, fallback_models=[], sleep=lambda s: None)
    out = run_debug_agent(llm, path, max_steps=1, log_path=str(tmp_path / "l.jsonl"))
    assert out["final_cause"] == "output_sign_inverted" and out["llm_recovered_answers"] == 1
    assert c.requests[1]["tool_choice"] == "none"


def test_tool_choice_none_violation_without_text_retries_without_tools(make_report, tmp_path):
    path = make_report("tc2", "matmul", faults.sign_flip)
    answer = json.dumps({"cause_id": "output_sign_inverted", "confidence": "high"})
    err = type("E", (Exception,), {})("Error code: 400 - Tool choice is none, but model called a tool")
    err.status_code = 400; err.body = {"error": {"message": "Tool choice is none, but model called a tool"}}
    c = _GroqClient([_gmsg(calls=[("c1", "diagnose_report", json.dumps({"report_path": path}))]), err, _gmsg(content=answer)])
    llm = GroqLLM(model="m", client=c, fallback_models=[], sleep=lambda s: None)
    out = run_debug_agent(llm, path, max_steps=1, log_path=str(tmp_path / "l.jsonl"))
    assert out["final_cause"] == "output_sign_inverted" and out["validated"]
    assert "tools" not in c.requests[2] and c.requests[2]["messages"][-1]["role"] == "user"


# ---------- all-zero output is its own category (found by the real-geometry benchmark) ----------
def test_all_zero_output_is_not_called_scaled():
    from x2c.verification.debug import classify_failure
    r = {"passed": False, "reason": "mismatch", "expected": [[1.0, 2.0], [3.0, 4.0]], "actual": [[0.0, 0.0], [0.0, 0.0]]}
    assert classify_failure(r)["category"] == "zero_output"
    r2 = {"passed": False, "reason": "mismatch", "expected": [[1.0, 2.0], [3.0, 4.0]], "actual": [[2.0, 4.0], [6.0, 8.0]]}
    assert classify_failure(r2)["category"] == "scaled_output"                   # real scaling is unaffected


def test_zero_output_needs_mapper_evidence_to_blame_the_mapper():
    from x2c.verification.debug import rule_based_candidates
    plain = [{"diagnosis": {"category": "zero_output"}}]                           # matmul report: no pass counts
    assert rule_based_candidates(plain) == []
    wl = [{"diagnosis": {"category": "zero_output"}, "mapping_check": {"passes_executed": 0, "mvm_ops_from_mapper": 4, "ok": False}}]
    assert rule_based_candidates(wl) == ["mapper_dropped_fold"]


def test_the_agent_on_the_harness_is_sent_back_until_it_keeps_the_contract(make_report, tmp_path):
    """OpenAI's Agents SDK with a stand-in model (no key): the end-of-turn check sends back a reply that is not JSON and one
    that misses keys; the agent sees only the three A3 tools; code still validates the cause against the evidence."""
    pytest.importorskip("agents", reason="the agent harness is an optional extra: uv sync --extra agents")
    from tests.helpers import FakeModel, calls_so_far, texts_so_far
    from x2c.agents.llm import OpenRouter
    path = make_report("sign_flip", "matmul", faults.sign_flip)
    good = json.dumps({"cause_id": "output_sign_inverted", "confidence": "high", "explanation": "actual == -expected",
                       "proposed_fix": "fix the sign", "next_check": "rerun"})
    replies = ["it is probably the sign", '{"cause_id": "output_sign_inverted"}', good]

    def script(messages, request):
        if "diagnose_report" not in calls_so_far(messages):
            return ("tool", "diagnose_report", {"report_path": path})
        return ("text", replies[min(len(texts_so_far(messages)), len(replies) - 1)])

    with FakeModel(script) as fm:
        out = run_debug_agent(OpenRouter(model="fake", base_url=fm.url), path, log_path=str(tmp_path / "l.jsonl"))
    assert fm.tools_offered() == ["check_hypothesis", "diagnose_report", "reproduce_failure", "run_experiment"]
    assert out["end_of_turn_sendbacks"] == 2 and out["model"] == "fake"
    assert out["final_cause"] == "output_sign_inverted" and out["final_cause_source"] == "llm_validated" and out["validated"]


# ====================================================================================================
# test_fault_injection.py: Proves the referee can FAIL, and that failures are classified correctly.
# ====================================================================================================
CASES = [("sign_flip", faults.sign_flip, "sign_inverted"),
         ("off_by_one", faults.off_by_one, "constant_offset"),
         ("doubled", faults.doubled, "scaled_output"),
         ("transposed_output", faults.transposed_output, {"transposed_output", "shape_mismatch"}),
         ("transposed_weights", faults.transposed_weights, {"interface_error", "numerical_mismatch"})]

@pytest.mark.parametrize("label,fn,expected", CASES)
def test_fault_is_caught_and_classified(label, fn, expected, tmp_path):
    rp = str(tmp_path / "r.json")
    s = tools.run_suite(report_path=rp, x2_fn=fn)
    assert s["failed"], f"{label}: harness failed to notice a broken X2!"
    cats = set(tools.summarize_report(rp)["failure_categories"])
    expected = {expected} if isinstance(expected, str) else expected
    assert cats & expected, f"{label}: got categories {cats}"

def test_fixed_2x2_diagnosis_exact():
    r = tools.run_case("fixed_2x2", x2_fn=faults.sign_flip)
    assert r["passed"] is False and r["diagnosis"]["category"] == "sign_inverted"
    r = tools.run_case("fixed_2x2", x2_fn=faults.off_by_one)
    assert r["diagnosis"]["category"] == "constant_offset"


# ====================================================================================================
# test_guard.py
# ====================================================================================================
def test_real_simulator_is_used():
    assert "BMsemi_Model" in pe.__file__
    r = x2_matmul_report(np.array([[1, 2]]), np.array([[5, 6], [7, 8]]))
    assert r["backend"] == "behavioral_simulator" and r["physical_hardware"] is False
    assert r["total_cycles"] > 100          # a NumPy stand-in would be tiny

def test_orientation_non_square():
    from x2c.verification.x2_checks import x2_matmul
    A = np.arange(6).reshape(2, 3); B = np.arange(12).reshape(3, 4)
    assert np.allclose(x2_matmul(A, B)[0], A @ B)


# ====================================================================================================
# test_inputs.py
# ====================================================================================================
@pytest.fixture(scope="module")
def repo():
    return ReadOnlyRepo()


def mini_repo(tmp_path):
    """A tiny copy holding only the compiler JSON files, so tests can corrupt them without touching the real repo."""
    real = ReadOnlyRepo()
    for rel in ("catalog.json", GRAPH, LAYERS):
        dst = tmp_path / rel; dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(real.path(rel), dst)
    return ReadOnlyRepo(tmp_path)


# ---------------------------------------------------------------- read-only source
def test_paths_cannot_escape_the_repo(repo):
    with pytest.raises(RepoAccessError):
        repo.read_text("../pyproject.toml")
    with pytest.raises(RepoAccessError):
        repo.path("projects/../../x")
    assert repo.exists("../pyproject.toml") is False


def test_source_has_no_write_api(repo):
    forbidden = ("write", "write_text", "write_bytes", "open_write", "delete", "remove", "mkdir", "save")
    assert not [n for n in forbidden if hasattr(repo, n)]


def test_missing_repo_gives_a_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="Clone it"):
        ReadOnlyRepo(tmp_path)


def test_fingerprint_ignores_windows_line_endings(tmp_path):
    (tmp_path / "catalog.json").write_text('{"operations": []}')
    (tmp_path / "a.txt").write_bytes(b"line1\nline2\n")
    (tmp_path / "b.txt").write_bytes(b"line1\r\nline2\r\n")
    r = ReadOnlyRepo(tmp_path)
    assert r.fingerprint("a.txt")["sha256_lf"] == r.fingerprint("b.txt")["sha256_lf"]


def test_assert_unchanged_detects_modification_and_deletion(tmp_path):
    (tmp_path / "catalog.json").write_text('{"operations": []}'); (tmp_path / "f.json").write_text("{}")
    r = ReadOnlyRepo(tmp_path); snap = r.snapshot(["f.json"])
    assert r.assert_unchanged(snap)
    (tmp_path / "f.json").write_text('{"changed": 1}')
    with pytest.raises(RepoAccessError, match="content changed"):
        r.assert_unchanged(snap)
    (tmp_path / "f.json").unlink()
    with pytest.raises(RepoAccessError, match="missing"):
        r.assert_unchanged(snap)


# ---------------------------------------------------------------- schemas
def test_schema_accepts_real_workloads_and_round_trips(repo):
    for w in all_workloads(repo):
        d = w.to_dict()
        assert validate_workload(d) == []
        assert WorkloadSpec.from_dict(json.loads(json.dumps(d))).to_dict() == d


@pytest.mark.parametrize("mutate,expected", [
    (lambda d: d["layers"][0].update(op="mystery"), "op must be"),
    (lambda d: d["layers"][0].update(K=-1), "K must be"),
    (lambda d: d["layers"][1].update(groups=3), "must divide"),
    (lambda d: d["layers"][1].update(groups=2), "depthwise_conv2d needs groups == C"),
    (lambda d: d["layers"][1].update(name=d["layers"][0]["name"]), "duplicate name"),
    (lambda d: d.update(pe={"rows": 0, "cols": 4}), "pe must be"),
    (lambda d: d.update(provenance={}), "provenance"),
    (lambda d: d.update(data_source="magic"), "data_source"),
    (lambda d: d.pop("layers"), "missing field"),
])
def test_schema_rejects_bad_workloads(repo, mutate, expected):
    d = copy.deepcopy(compiler_v2_workload(repo).to_dict()); mutate(d)
    assert any(expected in e for e in validate_workload(d))
    with pytest.raises(ValueError):
        WorkloadSpec.from_dict(d)


# ---------------------------------------------------------------- catalog + normalisation
def test_catalog_is_deterministic_and_complete(repo):
    a, b = discover(repo), discover(repo)
    assert a == b
    names = {o["name"] for o in a["operations"]}
    assert {"core.map_layer", "core.pe_simulate", "models.deepgate.infer", "models.mnist.edge_filter"} <= names
    kinds = {x["path"].rsplit("/", 1)[-1]: x for x in a["assets"]}
    assert kinds["compiler_graph.json"]["kind"] == "compiler_graph" and kinds["compiler_graph.json"]["sha256_lf"]
    assert kinds["tiny_mobilenetv2_digits_best.pt"]["loader"] == "none (needs torch)"
    assert {c["project"].rsplit("/", 1)[-1] for c in a["corpora"]} >= {"Deep_gate", "FP4LLM", "Yolo26_INT8_mac"}
    assert all("none" in c["loader"] for c in a["corpora"] if "FP4LLM" in c["project"] or "Yolo26" in c["project"])


def test_normalised_workloads_match_the_source_artifacts(repo):
    c = compiler_v2_workload(repo)
    assert len(c.layers) == 17 and sum(l.op == "depthwise_conv2d" for l in c.layers) == 5
    assert c.data_source == "synthetic_values_real_geometry" and c.provenance["repo_commit"]
    assert {f["path"].rsplit("/", 1)[-1] for f in c.provenance["files"]} >= {"maestro_layer_dataflow.json", "compiler_graph.json"}
    d = deepgate_workload(repo)
    assert (d.layers[0].C, d.layers[0].K) == (640, 128) and (d.layers[-1].C, d.layers[-1].K) == (128, 640) and len(d.layers) == 10
    m = mnist_workload(repo)
    assert (m.layers[0].K, m.layers[0].R, m.layers[0].padding) == (2, 5, 2)


# ---------------------------------------------------------------- S03 graph validation
def test_real_graph_is_valid(repo):
    g = validate_compiler_graph(repo)
    assert g["ok"] and g["node_count"] == 51 and g["layers_checked"] == 17


def _edit_graph(tmp_path, fn):
    r = mini_repo(tmp_path); p = r.path(GRAPH); g = json.loads(p.read_text()); fn(g); p.write_text(json.dumps(g))
    return r


def test_graph_check_finds_corruptions(tmp_path):
    cases = {
        "dangling user": (lambda g: g["nodes"][1]["users"].append("ghost_node"), "unknown user"),
        "second placeholder": (lambda g: g["nodes"][2].update(op="placeholder"), "exactly 1 placeholder"),
        "bad shape": (lambda g: next(n for n in g["nodes"] if n["op"] == "call_module").update(shape=[1, 0, 4]), "invalid shape"),
        "duplicate name": (lambda g: g["nodes"][3].update(name=g["nodes"][2]["name"]), "duplicate node names"),
        "no output": (lambda g: [n.update(op="call_function") for n in g["nodes"] if n["op"] == "output"], "no output node"),
    }
    for label, (fn, msg) in cases.items():
        d = tmp_path / label.replace(" ", "_"); d.mkdir()
        res = validate_compiler_graph(_edit_graph(d, fn))
        assert not res["ok"] and any(msg in e for e in res["errors"]), (label, res["errors"])


def test_graph_check_detects_a_cycle(tmp_path):
    def cyc(g):
        first, last = g["nodes"][0], next(n for n in g["nodes"] if n["op"] == "output")
        last["users"] = [first["name"]]
    res = validate_compiler_graph(_edit_graph(tmp_path, cyc))
    assert not res["ok"] and any("cycle" in e or "root" in e for e in res["errors"])


def test_graph_check_detects_shape_disagreement_with_maestro_table(tmp_path):
    def reshape(g):
        n = next(n for n in g["nodes"] if n["name"] == "features_0_0"); n["shape"] = [1, 9, 4, 4]
    res = validate_compiler_graph(_edit_graph(tmp_path, reshape))
    assert not res["ok"] and any("features_0_0" in e and "output_shape" in e for e in res["errors"])


# ---------------------------------------------------------------- generalised layer execution
def test_golden_conv_hand_examples():
    ones = np.ones((1, 2, 2))
    out = grouped_conv_golden(ones, np.ones((1, 1, 2, 2)), stride=1, padding=1, groups=1)
    assert out.tolist() == [[[1, 2, 1], [2, 4, 2], [1, 2, 1]]]
    ifm = np.stack([np.ones((3, 3)), 2 * np.ones((3, 3))])                      # depthwise: channels do not mix
    dw = grouped_conv_golden(ifm, np.ones((2, 1, 3, 3)), stride=2, padding=1, groups=2)
    assert dw.shape == (2, 2, 2) and dw[0].tolist() == [[4, 4], [4, 4]] and dw[1].tolist() == [[8, 8], [8, 8]]


def test_every_real_layer_matches_golden_on_x2_with_mapper_pass_counts(repo):
    for L in compiler_v2_workload(repo).layers:
        h, w = input_hw(L); rng = np.random.default_rng(7)
        ifm = rng.integers(-3, 4, (L.C, h, w)).astype(float)
        wt = rng.integers(-3, 4, (L.K, L.C // L.groups, L.R, L.S)).astype(float)
        gold = grouped_conv_golden(ifm, wt, L.stride, L.padding, L.groups)
        out, passes, exp = grouped_conv_on_x2(ifm, wt, L.stride, L.padding, L.groups, 64, L.extra["tile_width"])
        assert gold.shape == (L.K, L.Y, L.X) and np.array_equal(gold, out), L.name
        assert passes == exp, L.name


def test_layer_execution_catches_a_wrong_mapping_and_a_wrong_x2(repo):
    L = next(l for l in compiler_v2_workload(repo).layers if l.op == "depthwise_conv2d")
    h, w = input_hw(L); rng = np.random.default_rng(3)
    ifm = rng.integers(-3, 4, (L.C, h, w)).astype(float); wt = rng.integers(1, 4, (L.K, 1, L.R, L.S)).astype(float)
    gold = grouped_conv_golden(ifm, wt, L.stride, L.padding, L.groups)
    bad, passes, exp = grouped_conv_on_x2(ifm, wt, L.stride, L.padding, L.groups, 64, 16, mapping_transform=faults.drop_last_fold)
    assert not np.array_equal(gold, bad) and passes < exp
    neg = lambda W, v: (-x2_vecmat(W, v)[0], 0)
    out, _, _ = grouped_conv_on_x2(ifm, wt, L.stride, L.padding, L.groups, 64, 16, vecmat=neg)
    assert np.array_equal(out, -gold)


# ---------------------------------------------------------------- S04 mapping consistency
def test_compiler_tile_counts_are_reproduced_and_the_naive_mapper_differs(repo):
    wl = compiler_v2_workload(repo)
    assert all(reproduce_compiler_tiles(L) == L.extra["compiler_expected_tiles"] for L in wl.layers)      # 17 / 17
    differ = {L.name for L in wl.layers if naive_core_mapper_tiles(L, wl.pe) != L.extra["compiler_expected_tiles"]}
    assert {L.name for L in wl.layers if L.op == "depthwise_conv2d"} <= differ and len(differ) == 9


# ====================================================================================================
# test_matmul.py
# ====================================================================================================
def test_fixed_2x2():
    A=np.array([[1,2],[3,4]]); B=np.array([[5,6],[7,8]])
    assert golden_matmul(A,B).tolist()==[[19,22],[43,50]]
    assert compare(golden_matmul(A,B), x2_matmul(A,B)[0])["passed"]

def test_comparator_catches_mismatch():
    assert not compare([[1,2]], [[1,3]])["passed"]

def test_full_suite():
    s = run_all(); assert s["passed"] == s["total"]


# ====================================================================================================
# test_model_workloads.py
# ====================================================================================================
_mark_model_workloads_0 = pytest.mark.skipif(not mw.data_available(), reason="BMsemi_Model example data not present")


@_mark_model_workloads_0
@pytest.mark.parametrize("digit", [5, 9])
def test_mnist_crop_matches_repo_operation(digit):
    r = mw.run_mnist(digit)
    assert r["passed"], r.get("reason")
    mc = r["mapping_check"]
    assert mc["ok"] and mc["independent_reference_agrees"] and mc["repo_reported_pe_tiles"] == mc["mapper_pe_tiles"] == 1
    assert np.count_nonzero(r["expected"]) > 0                      # the crop really contains edges


@_mark_model_workloads_0
@pytest.mark.slow
def test_mnist_full_map_digit5():
    r = mw.run_mnist(5, full=True)
    assert r["passed"] and r["mapping_check"]["passes_executed"] == 784


@_mark_model_workloads_0
@pytest.mark.slow
def test_deepgate_all_ten_layers_exact_on_x2():
    r = mw.run_deepgate(0)
    assert r["passed"] and r["first_failing_layer"] is None
    assert len(r["layers"]) == 10 and r["total_x2_passes"] == 264
    assert all(L["accumulators_exact"] and L["output_matches_repo"] for L in r["layers"])
    assert r["reference_max_abs_err"] < 0.02                         # same acceptance rule the repo uses


@_mark_model_workloads_0
def test_deepgate_fault_dropped_fold_points_at_first_layer():
    r = mw.run_deepgate(0, mapping_transform=faults.drop_last_fold)
    d = classify_failure(r)
    assert r["passed"] is False and r["first_failing_layer"] == 0
    assert "first failing layer: 0" in d["evidence"]


@_mark_model_workloads_0
def test_deepgate_fault_sign_flipped_x2():
    def flipped(W, v):
        from x2c.verification.x2_checks import x2_vecmat
        o, c = x2_vecmat(W, v); return -o, c
    r = mw.run_deepgate(0, vecmat=flipped)
    assert r["passed"] is False and r["first_failing_layer"] == 0


@_mark_model_workloads_0
def test_mnist_fault_dropped_negative_column():
    r = mw.run_mnist(5, mapping_transform=faults.drop_last_output_channel)
    assert r["passed"] is False and classify_failure(r)["category"] != "none"


@_mark_model_workloads_0
@pytest.mark.slow
def test_tool_and_path_safety(tmp_path):
    out = tools.run_model_workloads(report_path=str(tmp_path / "m.json"))
    assert out["total"] == 3 and out["passed"] == 3
    assert tools.summarize_report(str(tmp_path / "m.json"))["failed"] == 0
    assert "error" in tools.call_tool("run_model_workloads", {"report_path": "../m.json"})


@_mark_model_workloads_0
@pytest.mark.slow
def test_agent_reports_model_workload_facts(tmp_path):
    from x2c.agents.llm import Action
    from x2c.agents.verification_agent import run_agent
    class L:
        def start(self, g, s): return Action("tool_calls", calls=[("run_model_workloads", {})])
        def send_tool_results(self, r): return Action("final", text="done")
    out = run_agent(L(), "verify", log_path=str(tmp_path / "l.jsonl"))
    assert out["verified_model_workload_facts"]["total"] == 3 and out["verified_model_workload_facts"]["failed"] == 0


# ====================================================================================================
# test_platform_ops.py: Regression tests for canvas operations (values reproduced from the repo code; confirm
# ====================================================================================================
def test_map_layer_conv_64x32_3x3():
    r = map_layer({"K": 64, "C": 32, "R": 3, "S": 3, "Y": 16, "X": 16, "pe_rows": 64, "pe_cols": 32})
    assert [list(c) for c in r["k_chunks"]] == [[0, 32], [32, 64]]
    assert list(r["fold_sizes"]) == [64, 64, 64, 64, 32]
    assert (r["patch_len"], r["pe_tiles"], r["mvm_ops"]) == (288, 10, 2560)
    assert r["utilization"] == pytest.approx(0.9)

SMALL = {"K": 32, "C": 1, "R": 1, "S": 1, "Y": 1, "X": 1, "xy_tile": 1}

def test_schedule_layer_small():
    r = schedule_layer(SMALL)
    assert (r["pes_needed"], r["k_chunks"], r["patch_len"]) == (1, 1, 1)
    assert r["loop_order"] == ["K", "XY", "CRS_fold"]

def test_energy_estimate_small():
    r = energy_estimate(dict(SMALL, weight_density=0.5, input_density=0.5))
    assert r["program_J"] == pytest.approx(9.2176e-06, rel=1e-3)
    assert r["total_program_plus_compute_J"] == pytest.approx(9.3307e-06, rel=1e-3)
    assert r["assumptions"]["basis"] == "expected value, binary 0/1"


# ====================================================================================================
# test_test_planner.py
# ====================================================================================================
@pytest.fixture(autouse=True)
def _clean():
    tools.reset_generated(); yield; tools.reset_generated(); tools.set_x2_backend(None)


def good(**kw):
    s = {"name": "t1", "m": 2, "k": 3, "n": 2, "a_pattern": "random", "b_pattern": "random", "seed": 1}
    s.update(kw); return s


# ---------------- validation: a spec can never carry an answer key ----------------
@pytest.mark.parametrize("bad", [
    good(expected=[[1, 2], [3, 4]]), good(m=0), good(k=33), good(a_pattern="evil"), good(name="has space"),
    good(name=""), good(lo=5, hi=1), good(hi=300), good(lo=-300), "not a dict", {"name": "x"}])
def test_bad_specs_rejected(bad):
    spec, err = tp.validate_spec(bad)
    assert spec is None and err


def test_plan_validation_limits_and_duplicates():
    acc, rej = tp.validate_plan([good(name="a"), good(name="a"), good(name="b", m=99)])
    assert [s["name"] for s in acc] == ["a"] and len(rej) == 2
    acc, rej = tp.validate_plan([good(name=f"n{i}") for i in range(tp.MAX_SPECS + 5)])
    assert len(acc) == tp.MAX_SPECS and any("first" in r["reason"] for r in rej)
    assert tp.validate_plan("nope")[0] == []


def test_materialize_is_deterministic_and_seed_sensitive():
    s = tp.validate_spec(good(m=4, k=4, n=4))[0]
    A1, B1 = tp.materialize(s); A2, B2 = tp.materialize(s)
    assert np.array_equal(A1, A2) and np.array_equal(B1, B2)
    A3, _ = tp.materialize(dict(s, seed=2))
    assert not np.array_equal(A1, A3)


# ---------------- coverage is measured on the materialised matrices ----------------
def test_fixed_suite_has_blind_spots_and_baseline_closes_them():
    missing = set(tp.coverage_gaps__test_planner()["missing"])
    assert {"extreme_values", "int8_min", "long_k"} <= missing          # the fixed suite never goes there
    plan, rej = tp.validate_plan(tp.baseline_plan())
    assert not rej and tp.coverage_gaps__test_planner(plan)["missing"] == []


def test_classify_examples():
    A = np.array([[-128.0, 127.0], [0.0, 0.0]]); B = np.eye(2)
    c = tp.classify(A, B)
    assert {"int8_min", "extreme_values", "identity_like", "square"} <= c
    assert "long_k" in tp.classify(np.ones((2, 9)), np.ones((9, 2)))
    assert "all_zero_operand" in tp.classify(np.zeros((2, 2)), np.ones((2, 2)))


# ---------------- the oracle always decides ----------------
def test_healthy_generated_run_passes_and_expected_comes_from_the_oracle():
    out = tools.run_generated_tests(tp.baseline_plan())
    assert out["failed"] == [] and out["passed"] == out["total"] and out["coverage_still_missing"] == []
    import json
    rep = json.load(open(out["report_path"]))
    for r in rep["results"]:
        A, B = tp.materialize(r["spec"])
        assert np.allclose(r["expected"], A @ B)                       # expected == independent NumPy result


@pytest.mark.parametrize("fault", [faults.latent_wrap16, faults.latent_long_k, faults.latent_int8_min_clamp])
def test_latent_bugs_are_invisible_to_fixed_suite_but_caught_by_generated_tests(fault):
    fixed = run_all(x2_fn=fault, report_path="reports/_t_fixed.json")
    assert fixed["passed"] == fixed["total"]                           # the fixed suite CANNOT see these
    gen = tools.run_generated_tests(tp.baseline_plan(), report_path="reports/_t_gen.json", x2_fn=fault)
    assert gen["failed"], "generated tests failed to expose a latent bug"


def test_generated_tests_still_catch_ordinary_bugs():
    gen = tools.run_generated_tests(tp.baseline_plan(), report_path="reports/_t_gen2.json", x2_fn=faults.sign_flip)
    assert len(gen["failed"]) > 0


# ---------------- tool / agent safety ----------------
def test_tool_rejects_answer_keys_bad_paths_and_backend_injection():
    r = tools.call_tool("run_generated_tests", {"specs": [good(expected=[[1]])]})
    assert "error" in r and r["rejected"][0]["reason"].startswith("unknown keys")
    assert "error" in tools.call_tool("run_generated_tests", {"specs": [good()], "report_path": "../x.json"})
    assert "error" in tools.call_tool("run_generated_tests", {"specs": [good()], "x2_fn": "evil"})
    assert tools.call_tool("run_generated_tests", {"specs": [good()]})["total"] == 1


def test_coverage_gaps_tool_updates_after_generation():
    before = tools.call_tool("coverage_gaps", {})
    tools.call_tool("run_generated_tests", {"specs": tp.baseline_plan()})
    after = tools.call_tool("coverage_gaps", {})
    assert before["missing"] and after["missing"] == [] and "spec_fields" in after


def test_planner_agent_with_mock_and_with_a_rogue_llm(tmp_path):
    out = plan_tests(MockPlannerLLM(), log_path=str(tmp_path / "l.jsonl"))
    assert out["num_specs"] >= 8 and out["coverage_still_missing"] == [] and out["stopped"] == "finished"
    class Rogue:
        def start(self, g, s, system_prompt=None): return Action("tool_calls", calls=[("run_suite", {})])
        def send_tool_results(self, r): return Action("tool_calls", calls=[("rm_rf", {})])
    rg = plan_tests(Rogue(), max_steps=2, log_path=str(tmp_path / "r.jsonl"))
    assert rg["num_specs"] == 0 and rg["stopped"] == "step_limit_reached"


def test_verification_agent_reports_generated_test_facts(tmp_path):
    class L:
        def start(self, g, s, system_prompt=None):
            return Action("tool_calls", calls=[("run_generated_tests", {"specs": tp.baseline_plan()})])
        def send_tool_results(self, r): return Action("final", text="done")
    out = run_agent(L(), "verify", log_path=str(tmp_path / "l.jsonl"))
    f = out["verified_generated_test_facts"]
    assert f["total"] >= 8 and f["failed"] == 0


def test_on_the_harness_the_planner_must_look_first_and_close_every_gap(tmp_path):
    """OpenAI's Agents SDK with a stand-in model (no key): the end-of-turn check sends the planner back until it looked
    at the gaps first and no coverage class is left open."""
    pytest.importorskip("agents", reason="the agent harness is an optional extra: uv sync --extra agents")
    from tests.helpers import FakeModel
    import x2c.agents.llm as harness
    harness.reset_skipped()
    plan = tp.baseline_plan()
    steps = [("run_generated_tests", {"specs": plan[:1]}), ("say", "Planned."),
             ("coverage_gaps", {}), ("say", "Still planned."),
             ("run_generated_tests", {"specs": plan}), ("say", "All classes covered.")]

    def script(messages, request):
        n = sum(1 for m in messages if m.get("role") == "assistant")
        kind, value = steps[min(n, len(steps) - 1)]
        return ("text", value) if kind == "say" else ("tool", kind, value)

    with FakeModel(script) as fm:
        out = plan_tests(harness.OpenRouter(model="fake", base_url=fm.url), log_path=str(tmp_path / "l.jsonl"))
    told = " ".join(str(m.get("content")) for m in fm.all_chat())
    assert fm.tools_offered() == ["coverage_gaps", "run_generated_tests"]
    assert "Call coverage_gaps first" in told and "still uncovered" in told
    assert out["end_of_turn_sendbacks"] == 2 and out["num_specs"] >= len(plan) and out["coverage_still_missing"] == []


# ====================================================================================================
# test_tools.py
# ====================================================================================================
def test_run_suite_healthy(tmp_path):
    rp = str(tmp_path / "r.json")
    r = tools.run_suite(report_path=rp)
    assert r["total"] == 25 and r["passed"] == 25 and r["failed"] == []
    json.dumps(r)                                   # must be JSON-serialisable for an LLM

def test_run_case_named_and_custom():
    assert tools.run_case("fixed_2x2")["passed"] is True
    r = tools.run_case(A=[[1, 2]], B=[[5, 6], [7, 8]])
    assert r["passed"] and r["actual"] == [[19.0, 22.0]]
    assert "known_cases" in tools.run_case("nope")

def test_summarize_and_get_failures_healthy(tmp_path):
    rp = str(tmp_path / "r.json"); tools.run_suite(report_path=rp)
    assert tools.summarize_report(rp)["failed"] == 0
    assert tools.get_failures(rp)["failures"] == []

def test_call_tool_entry_point_is_safe():
    assert "error" in tools.call_tool("rm_rf", {})
    assert "error" in tools.call_tool("run_case", {"bogus": 1})
    assert tools.call_tool("run_case", {"name": "fixed_2x2"})["passed"]

def test_schemas_match_tools():
    assert {s["name"] for s in tools.TOOL_SCHEMAS} == set(tools.TOOLS)


# ====================================================================================================
# test_workloads.py
# ====================================================================================================
def test_all_workloads_pass_on_real_x2():
    res = workloads.run_workload_suite()
    assert [r["test"] for r in res if not r["passed"]] == []
    assert all(r["mapping_check"]["ok"] for r in res)           # X2 passes == mapper mvm_ops


def test_pass_count_matches_mapper_for_known_case():
    r = workloads.run_workload("canvas_64x32_geometry")
    assert r["mapping_check"] == {"passes_executed": 40, "mvm_ops_from_mapper": 40, "ok": True}   # 10 tiles x 2x2


def test_dropped_fold_is_caught():
    r = workloads.run_workload("conv3x3_multi_fold", mapping_transform=faults.drop_last_fold)
    assert r["passed"] is False and classify_failure(r)["category"] != "none"


def test_dropped_output_channel_is_localized():
    r = workloads.run_workload("conv3x3_multi_fold", mapping_transform=faults.drop_last_output_channel)
    d = classify_failure(r)
    assert r["passed"] is False and d["category"] == "localized_mismatch" and "[7]" in d["evidence"]


def test_mapping_inconsistency_classification():
    fake = {"passed": False, "reason": "pass_count_mismatch", "mapping_check": {"ok": False}}
    assert classify_failure(fake)["category"] == "mapping_inconsistency"


def test_tool_and_agent_entrypoint(tmp_path):
    rp = str(tmp_path / "w.json")
    out = tools.run_workloads(report_path=rp)
    assert out["total"] == 5 and out["passed"] == 5
    assert tools.summarize_report(rp)["failed"] == 0
    assert "error" in tools.call_tool("run_workloads", {"report_path": "../x.json"})


def test_golden_conv_matches_hand_example():
    import numpy as np
    ifm = np.arange(9, dtype=float).reshape(1, 3, 3); w = np.ones((1, 1, 2, 2))
    assert workloads.conv_golden(ifm, w).tolist() == [[[8.0, 12.0], [20.0, 24.0]]]


# ====================================================================================================
# test_ir_partition.py
# ====================================================================================================
@pytest.fixture(scope="module")
def ir(repo):
    return build_ir_from_compiler_graph(repo, compiler_v2_workload(repo))


@pytest.fixture(scope="module")
def hw():
    return load_hardware()


# ---------------------------------------------------------------- the IR of the real compiler graph
def test_real_graph_builds_a_valid_ir(ir):
    errs, warns = validate_ir(ir)
    assert errs == [] and len(ir.nodes) == 51
    ops = {}
    for n in ir.nodes:
        ops[n.op] = ops.get(n.op, 0) + 1
    assert ops == {"input": 1, "conv2d": 1, "depthwise_conv2d": 5, "pointwise_conv2d": 10, "linear": 1, "add": 3,
                   "pool": 1, "flatten": 1, "shape_preserving": 27, "output": 1}
    assert any("27 node(s)" in w for w in warns)                       # honest: kinds not recorded in the artifact
    assert all(n.out.dtype == "unspecified" for n in ir.nodes)          # dtype is never silently guessed
    assert "dtype is not recorded" in ir.meta["assumptions"][0]


def test_ir_round_trips_through_json_with_a_stable_digest(ir):
    back = IRGraph.from_dict(json.loads(json.dumps(ir.to_dict())))
    assert back.digest() == ir.digest() and validate_ir(back)[0] == []


def test_chain_irs_for_sequential_models(repo):
    dg = build_ir_from_chain_workload(deepgate_workload(repo)); mn = build_ir_from_chain_workload(mnist_workload(repo))
    assert validate_ir(dg)[0] == [] and dg.nodes[0].out.shape == (1, 640) and dg.nodes[-2].out.shape == (1, 640)
    assert validate_ir(mn)[0] == [] and mn.nodes[0].out.shape == (1, 1, 28, 28) and mn.nodes[1].out.shape == (1, 2, 28, 28)


# ---------------------------------------------------------------- shape inference rejects corrupted IRs
def _mut(ir, fn):
    g = copy.deepcopy(ir); fn(g.by_name()); return validate_ir(g)[0]


@pytest.mark.parametrize("label,fn,msg", [
    ("wrong declared conv shape", lambda b: setattr(b["features_0_0"], "out", TensorType((1, 8, 5, 5))), "shape inference gives"),
    ("wrong input channels", lambda b: b["features_1_conv_0_0"].attrs.update(C=7), "expects input channels"),
    ("shape-changing norm", lambda b: setattr(b["features_0_1"], "out", TensorType((1, 8, 2, 2))), "must preserve shape"),
    ("add with mismatched input", lambda b: setattr(b["add"], "out", TensorType((1, 9, 4, 4))), "add inputs"),
    ("bad flatten", lambda b: setattr(b["flatten"], "out", TensorType((1, 31))), "flatten of"),
    ("linear mismatch", lambda b: b["classifier"].attrs.update(C=33), "linear C="),
    ("depthwise groups", lambda b: b["features_2_conv_1_0"].attrs.update(groups=1), "depthwise needs groups"),
    ("pool grows the map", lambda b: setattr(b["pool"], "out", TensorType((1, 32, 9, 9))), "pool must keep"),
    ("unknown input", lambda b: b["features_0_1"].inputs.append("ghost"), "unknown input"),
    ("second input node", lambda b: setattr(b["features_0_1"], "op", "input"), "exactly one input"),
])
def test_ir_validator_finds_each_corruption(ir, label, fn, msg):
    errs = _mut(ir, fn)
    assert any(msg in e for e in errs), (label, errs)


def test_ir_validator_catches_ordering_and_duplicates(ir):
    g = copy.deepcopy(ir); g.nodes[1], g.nodes[2] = g.nodes[2], g.nodes[1]
    assert any("not topologically ordered" in e for e in validate_ir(g)[0])
    g = copy.deepcopy(ir); g.nodes.append(copy.deepcopy(g.nodes[3]))
    assert any("duplicate node name" in e for e in validate_ir(g)[0])


# ---------------------------------------------------------------- hardware config: chip numbers, compiler geometry kept apart
def test_hardware_config_is_derived_from_the_chip_and_keeps_the_compiler_geometry_apart(hw):
    assert hw["version"] == "1.0-chip" and "sky130-reram-fpga" in hw["status"]
    assert (hw["x2"]["rows"], hw["x2"]["cols"], hw["x2"]["blocks"], hw["x2"]["fabric_bels"]) == (32, 32, 512, 2)   # G87
    assert hw["x2"]["cell_bits"] == 4          # decision following BMsemi DeepGate; the chip model computes 1-bit
    assert (hw["efpga"]["luts"], hw["efpga"]["macc_blocks"], hw["efpga"]["io_pins"]) == (2160, 18, 36)
    assert (hw["compiler_v2"]["pe_rows"], hw["compiler_v2"]["default_tile_cols"]) == (64, 32)   # compiler view only


# ---------------------------------------------------------------- baseline partition and its independent validator
def test_baseline_partition_is_legal_and_matches_the_compiler(ir, hw):
    plan = propose_partition_baseline(ir, hw)
    assert validate_partition(ir, plan, hw) == []
    t = plan["totals"]
    assert (t["x2_nodes"], t["efpga_nodes"], t["x2_tiles"], t["boundary_edges"], t["boundary_bytes"]) == (17, 32, 24, 32, 2480)
    assert t["x2_tiles"] == sum(n.attrs["compiler_expected_tiles"] for n in ir.nodes if n.op in ("conv2d", "depthwise_conv2d", "pointwise_conv2d", "linear"))
    assert all(v["resource_estimate"] is None for v in plan["assignments"].values() if v["target"] == "efpga")


def test_chain_models_go_entirely_to_x2(repo, hw):
    dg = build_ir_from_chain_workload(deepgate_workload(repo)); plan = propose_partition_baseline(dg, hw)
    assert plan["totals"]["efpga_nodes"] == 0 and plan["totals"]["x2_nodes"] == 10 and plan["totals"]["boundary_edges"] == 0
    assert validate_partition(dg, plan, hw) == []


@pytest.mark.parametrize("label,fn,msg", [
    ("matrix op moved to eFPGA", lambda p: p["assignments"]["features_0_0"].update(target="efpga"), "matrix op on eFPGA"),
    ("non-matrix op moved to X2", lambda p: p["assignments"]["features_0_1"].update(target="x2"), "X2 only executes matrix ops"),
    ("node missing", lambda p: p["assignments"].pop("features_0_1"), "is not assigned"),
    ("unknown node", lambda p: p["assignments"].update(ghost={"target": "efpga"}), "unknown node"),
    ("wrong tile count", lambda p: p["assignments"]["features_0_0"].update(x2_tiles=9), "the mapper gives"),
    ("wrong total tiles", lambda p: p["totals"].update(x2_tiles=99), "totals.x2_tiles"),
    ("wrong boundary bytes", lambda p: p["totals"].update(boundary_bytes=1), "totals.boundary_bytes"),
    ("invalid target", lambda p: p["assignments"]["features_0_0"].update(target="gpu"), "invalid target"),
    ("input not io", lambda p: p["assignments"]["x"].update(target="efpga"), "must be 'io'"),
    ("plan for another IR", lambda p: p.update(ir_digest="0" * 64), "digest mismatch"),
])
def test_validator_rejects_every_tampered_plan(ir, hw, label, fn, msg):
    plan = copy.deepcopy(propose_partition_baseline(ir, hw)); fn(plan)
    errs = validate_partition(ir, plan, hw)
    assert any(msg in e for e in errs), (label, errs)


def test_a_different_but_legal_justification_text_is_still_accepted(ir, hw):
    plan = copy.deepcopy(propose_partition_baseline(ir, hw))
    for v in plan["assignments"].values():
        v["basis"] = "an LLM wrote this rationale"                       # free text never changes legality
    assert validate_partition(ir, plan, hw) == []


# ---------------------------------------------------------------- benchmark integration
def test_benchmark_reports_ir_and_partition_stages(tmp_path):
    from x2c.verification.x2_checks import run_benchmark
    rep = run_benchmark(workload_ids=["bm_compiler_v2_tiny_mobilenetv2"], report_path=str(tmp_path / "r.json"))
    by = {x["test"].split("/")[-1]: x for x in rep["results"]}
    assert by["ir"]["stage"] == "S03" and by["ir"]["passed"] and by["ir"]["details"]["nodes"] == 51
    assert by["partition"]["stage"] == "S04" and by["partition"]["passed"] and by["partition"]["details"]["x2_tiles"] == 24
    assert "plans" in rep and "ir_digest" in by["ir"]["details"]


def test_a_corrupted_graph_fails_the_ir_and_graph_stages(tmp_path):
    import shutil
    from x2c.frontend.sources import COMPILER_V2
    from x2c.verification.x2_checks import LAYERS
    from x2c.verification.x2_checks import run_benchmark
    real = ReadOnlyRepo()
    for rel in ("catalog.json", GRAPH, LAYERS, f"{COMPILER_V2}/artifacts/maestro_schedule.json"):
        dst = tmp_path / rel; dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy(real.path(rel), dst)
    gp = tmp_path / GRAPH; g = json.loads(gp.read_text())
    next(n for n in g["nodes"] if n["name"] == "features_1_conv_0_0")["shape"] = [1, 8, 5, 5]
    gp.write_text(json.dumps(g))
    rep = run_benchmark(ReadOnlyRepo(tmp_path), ["bm_compiler_v2_tiny_mobilenetv2"], report_path=None)
    by = {x["test"].split("/")[-1]: x for x in rep["results"]}
    assert not by["graph"]["passed"] and not by["ir"]["passed"]
    assert any("features_1_conv_0_0" in e for e in by["ir"]["errors"])


# ====================================================================================================
# test_mapping_agent.py: Step 17: the target-mapping agent (A1). The LLM proposes; compiler.partition.validate_partition alone decides.
# ====================================================================================================
@pytest.fixture
def log(tmp_path):
    return str(tmp_path / "log.jsonl")


class Scripted__mapping_agent:
    """Fake LLM: first asks for the graph, then proposes whatever `make(targets_by_node)` returns."""
    def __init__(self, make):
        self.make = make

    def start(self, goal, schemas, system_prompt=None):
        return Action("tool_calls", calls=[("describe_graph", {})])

    def send_tool_results(self, results, force_final=False):
        name, res = results[0]
        if name == "describe_graph":
            allowed = {n["name"]: n["allowed_targets"][0] for n in res["nodes"]}
            return Action("tool_calls", calls=[("propose_assignment", {"targets": self.make(allowed)})])
        return Action("final", text="done")


# ------------------------------------------------------------ helpers
def test_allowed_targets_and_search_space(ir):
    by_op = {}
    for n in ir.nodes:
        by_op.setdefault(n.op, set()).add(tuple(allowed_targets(n)))
    assert by_op["input"] == {("io",)} and by_op["output"] == {("io",)}
    assert by_op["conv2d"] == {("x2",)} and by_op["add"] == {("efpga",)}
    assert search_space_size(ir) == 1


def test_plan_from_targets_equals_the_baseline(ir, hw):
    base = propose_partition_baseline(ir, hw)
    plan = plan_from_targets(ir, hw, {k: v["target"] for k, v in base["assignments"].items()})
    assert plan["totals"] == base["totals"]
    assert validate_partition(ir, plan, hw) == []


# ------------------------------------------------------------ validator: new checks, never crashes
def test_compute_node_cannot_be_io(ir, hw):
    base = propose_partition_baseline(ir, hw)
    t = {k: v["target"] for k, v in base["assignments"].items()}
    t[next(n.name for n in ir.nodes if n.op == "add")] = "io"
    errs = validate_partition(ir, plan_from_targets(ir, hw, t), hw)
    assert any("only input and output nodes may be 'io'" in e for e in errs)


def test_tampered_totals_are_caught(ir, hw):
    plan = copy.deepcopy(propose_partition_baseline(ir, hw))
    plan["totals"]["x2_nodes"] += 1
    plan["totals"]["boundary_edges"] += 1
    errs = validate_partition(ir, plan, hw)
    assert any("x2_nodes" in e for e in errs) and any("boundary_edges" in e for e in errs)


@pytest.mark.parametrize("bad", [None, [], "x", 3, {}, {"assignments": None}, {"assignments": [1]},
                                 {"assignments": {"a": 5}}, {"assignments": {"a": None}, "totals": 4}])
def test_malformed_plans_are_errors_not_exceptions(ir, hw, bad):
    errs = validate_partition(ir, bad, hw)
    assert isinstance(errs, list) and errs


# ------------------------------------------------------------ the agent loop
def test_mock_agent_is_validated_and_matches_baseline(ir, hw, log):
    out = run_mapping_agent(MockMappingLLM(), ir, hw, log_path=log)
    assert out["final_source"] == "llm_validated" and out["llm_plan_legal"] and out["matches_baseline"]
    assert out["stopped"] == "finished" and out["search_space"]["legal_plans"] == 1
    assert "NOT silicon" in out["evidence_level"]
    t = out["final_plan"]["totals"]
    assert (t["x2_nodes"], t["efpga_nodes"], t["x2_tiles"], t["boundary_edges"], t["boundary_bytes"]) == (17, 32, 24, 32, 2480)


def test_audit_log_is_written(ir, hw, log):
    run_mapping_agent(MockMappingLLM(), ir, hw, log_path=log)
    rows = [json.loads(l) for l in open(log, encoding="utf-8")]
    assert [r["tool"] for r in rows] == ["describe_graph", "propose_assignment"] and rows[1]["legal"] is True


def test_illegal_llm_plan_falls_back_to_the_baseline(ir, hw, log):
    def everything_on_x2(allowed):
        return {k: "x2" for k in allowed}
    out = run_mapping_agent(Scripted__mapping_agent(everything_on_x2), ir, hw, log_path=log)
    assert not out["llm_plan_legal"] and out["llm_errors"]
    assert out["final_source"].startswith("baseline_fallback") and "rejected" in out["final_source"]
    assert out["final_plan"]["totals"]["x2_nodes"] == 17


def test_no_proposal_falls_back(ir, hw, log):
    class Silent:
        def start(self, *a, **k):
            return Action("final", text="nothing to do")
    out = run_mapping_agent(Silent(), ir, hw, log_path=log)
    assert out["final_source"].startswith("baseline_fallback") and "no proposal" in out["final_source"]


def test_llm_unavailable_falls_back(ir, hw, log):
    class Down:
        def start(self, *a, **k):
            raise lc.LLMUnavailable("all models down")
    out = run_mapping_agent(Down(), ir, hw, log_path=log)
    assert out["stopped"] == "llm_unavailable" and out["final_source"].startswith("baseline_fallback")


def test_provider_429_is_survivable_but_bugs_and_auth_raise(ir, hw, log):
    class Err(Exception):
        def __init__(self, code):
            super().__init__("x")
            self.status_code = code

    def failing(exc):
        class L:
            def start(self, *a, **k):
                raise exc
        return L()

    out = run_mapping_agent(failing(Err(429)), ir, hw, log_path=log)
    assert out["stopped"] == "llm_error" and out["final_plan"] is not None
    with pytest.raises(Err):
        run_mapping_agent(failing(Err(401)), ir, hw, log_path=log)
    with pytest.raises(ZeroDivisionError):
        run_mapping_agent(failing(ZeroDivisionError()), ir, hw, log_path=log)


def test_session_rejects_unknown_tools_and_arguments(ir, hw):
    s = _Session(ir, hw)
    assert "unknown tool" in s.call("rm_rf", {})["error"]
    assert "unknown arguments" in s.call("describe_graph", {"path": "/etc/passwd"})["error"]
    assert "error" in s.call("propose_assignment", {"targets": "x2"})


def test_garbage_targets_never_crash_the_session(ir, hw):
    s = _Session(ir, hw)
    for bad in ({"conv": None}, {"conv": 5}, {"conv": {"a": 1}}, {}):
        res = s.call("propose_assignment", {"targets": bad})
        assert res.get("legal") is False or "error" in res


def test_deepgate_chain_end_to_end(repo, hw, log):
    g = build_ir_from_chain_workload(deepgate_workload(repo))
    out = run_mapping_agent(MockMappingLLM(), g, hw, log_path=log)
    t = out["final_plan"]["totals"]
    assert out["final_source"] == "llm_validated" and t["efpga_nodes"] == 0 and t["boundary_edges"] == 0


# ====================================================================================================
# test_pymutation.py: Mutation testing of the X2 simulator code for A4 (x2c eval a4-mutants), on tests/stubs/pe.py: a stand-in with the
# ====================================================================================================
_mark_pymutation_0 = pytest.mark.skipif(importlib.util.find_spec('BMsemi_Model') is None or not _importable('BMsemi_Model.bm_models.core.pe'), reason='BMsemi_Model.bm_models.core.pe is not installed')


TOY = (Path(__file__).parent / "stubs" / "pe.py").read_text()


@pytest.fixture(scope="module")
def specs():
    from x2c.agents.llm import MockPlannerLLM
    from x2c.agents.verification_agent import plan_tests
    return plan_tests(MockPlannerLLM())["specs"]


@_mark_pymutation_0
def test_the_toy_simulator_is_correct():
    from tests.stubs import pe as toy_pe
    rng = np.random.default_rng(1)
    for _ in range(100):
        k, n = rng.integers(1, 13, 2)
        W, v = rng.integers(-128, 128, (k, n)), rng.integers(-128, 128, k)
        out = toy_pe.simulate({"rows": k, "cols": n, "weights": W.tolist(), "input": v.tolist()})["output"]
        assert np.array_equal(out, v @ W)


@_mark_pymutation_0
def test_mutants_are_automatic_deterministic_and_leave_docstrings_alone():
    a, b = pm.mutants__pymutation(TOY), pm.mutants__pymutation(TOY)
    assert len(a) >= 30 and [m["id"] for m in a] == [m["id"] for m in b]
    assert all('"""' in m["source"] or "'''" in m["source"] or "A small stand-in" in m["source"] for m in a)
    rules = {m["rule"] for m in a}
    assert {"LShift_to_RShift", "int_plus_1", "negate_condition", "aug_Add_to_Sub", "BitAnd_to_BitOr"} <= rules


@_mark_pymutation_0
def test_a_mutant_is_loaded_in_memory_only():
    real = importlib.import_module("tests.stubs.pe")
    m = next(x for x in pm.mutants__pymutation(TOY) if x["rule"] == "aug_Add_to_Sub")
    mod = pm.load_module(m["source"], real)
    assert mod is not real and importlib.import_module("tests.stubs.pe") is real
    assert Path(real.__file__).read_text() == TOY                         # the file is never touched


@_mark_pymutation_0
def test_run_on_the_toy_simulator(specs):
    res = pm.run__pymutation(specs, entry="tests.stubs.pe:simulate", max_mutants=0)
    s = pm.summarize(res["rows"])
    assert res["healthy"]["fixed_failed"] == 0 and res["healthy"]["gen_failed"] == 0
    assert s["real_bugs"] >= 30 and s["either_caught"] == s["real_bugs"]
    no_change = {r["rule"] for r in res["rows"] if r["cls"] == "no_change"}
    assert "Mult_to_Add" in no_change                                     # it only changes total_cycles


@_mark_pymutation_0
def test_subtle_bugs_go_to_the_right_class(specs):
    """Two hand-made subtle mutants check the classes the rules rarely produce: a bug only for the weight -128 (the
    fixed suite uses -8..8; A4's extreme-value specs and the battery hit it) and a bug only when K == 11 (neither
    suite uses K = 11; the battery covers K = 1..12, so it is reported as MISSED by both)."""
    clamp = TOY.replace("u = int(w) + 128", "u = max(int(w), -127) + 128")
    k11 = TOY.replace("    total = 0\n", "    total = 1 if len(vec) == 11 else 0\n")
    assert clamp != TOY and k11 != TOY
    mlist = [{"id": "clamp", "rule": "hand_clamp", "line": 12, "code": "max(w, -127)", "source": clamp},
             {"id": "k11", "rule": "hand_k11", "line": 23, "code": "total = 1 if K == 11", "source": k11}]
    rows = {r["id"]: r for r in pm.run__pymutation(specs, entry="tests.stubs.pe:simulate", mutant_list=mlist, max_mutants=0)["rows"]}
    assert rows["clamp"]["cls"] == "caught_by_generated_only", rows["clamp"]
    assert rows["k11"]["cls"] == "missed_by_both" and len(rows["k11"]["example"]["A"][0]) == 11


@_mark_pymutation_0
def test_a_broken_baseline_is_refused(specs, monkeypatch):
    from tests.stubs import pe as toy_pe
    monkeypatch.setattr(toy_pe, "simulate", lambda cfg: (_ for _ in ()).throw(ValueError("broken")))
    with pytest.raises(RuntimeError, match="already fails"):
        pm.run__pymutation(specs, entry="tests.stubs.pe:simulate", max_mutants=3)


@_mark_pymutation_0
def test_the_command_writes_its_report(tmp_path, monkeypatch, capsys):
    import x2c.commands.agents as eval_a4_mutants
    monkeypatch.chdir(tmp_path)
    assert eval_a4_mutants.main_eval_a4_mutants(["--entry", "tests.stubs.pe:simulate", "--max", "10"]) == 0
    out = capsys.readouterr().out
    assert "caught by A4's generated tests" in out and "10 run of" in out
    rep = json.loads((tmp_path / "reports" / "a4_mutation_report.json").read_text())
    assert rep["mutants_run"] == 10 and rep["summary"]["real_bugs"] >= 1


@_mark_pymutation_0
def test_the_compute_module_is_mutated_through_the_entry(specs):
    """Like BMsemi (pe.py imports NeuromorphicX2 from the vendored chip model): mutate tests/stubs/chip.py, call
    tests/stubs/entry.py:simulate. A fresh in-memory copy of the entry imports the mutant; sys.modules is restored."""
    import sys
    from tests.stubs import chip as toy_chip, entry as toy_entry
    before = dict(sys.modules)
    res = pm.run__pymutation(specs, module="tests.stubs.chip", entry="tests.stubs.entry:simulate", max_mutants=0)
    s = pm.summarize(res["rows"])
    assert s["real_bugs"] >= 20 and s["either_caught"] == s["real_bugs"]
    assert sys.modules["tests.stubs.chip"] is toy_chip and sys.modules["tests.stubs.entry"] is toy_entry
    assert set(sys.modules) - set(before) <= {"x2c.verification.mutation"}
    out = toy_entry.simulate({"rows": 2, "cols": 1, "weights": [[3], [4]], "input": [1, 1]})["output"]
    assert out == [7.0]                                                   # the real code is untouched afterwards


@_mark_pymutation_0
def test_a_hanging_mutant_is_stopped_and_counted_as_caught(specs):
    """The old in-process time limit was swallowed when the code under test catches Exception (the adapter does), so
    a hanging mutant ran forever. Now each mutant runs in its own process and is killed on time."""
    import time
    hang = TOY.replace("    total = 0\n", "    total = 0\n    while True:\n        pass\n")
    crash = TOY.replace("    total = 0\n", "    total = 0\n    raise SystemExit(3)\n")
    assert hang != TOY and crash != TOY
    mlist = [{"id": "hang", "rule": "hand_hang", "line": 23, "code": "while True", "source": hang},
             {"id": "crash", "rule": "hand_exit", "line": 23, "code": "raise SystemExit", "source": crash}]
    t0 = time.monotonic()
    res = pm.run__pymutation(specs, entry="tests.stubs.pe:simulate", mutant_list=mlist, max_mutants=0, timeout_s=3, jobs=2)
    rows = {r["id"]: r for r in res["rows"]}
    assert time.monotonic() - t0 < 60
    assert rows["hang"]["cls"] == "caught_by_both" and rows["hang"]["stopped"] == "hang"
    assert rows["crash"]["cls"] == "caught_by_both" and rows["crash"]["stopped"] == "crash"
    s = pm.summarize(res["rows"])
    assert s["hangs"] == 1 and s["crashes"] == 1


@_mark_pymutation_0
def test_parallel_and_one_at_a_time_give_the_same_rows(specs):
    one = pm.run__pymutation(specs, entry="tests.stubs.pe:simulate", max_mutants=12, jobs=1)["rows"]
    many = pm.run__pymutation(specs, entry="tests.stubs.pe:simulate", max_mutants=12, jobs=4)["rows"]
    assert [(r["id"], r["cls"]) for r in one] == [(r["id"], r["cls"]) for r in many]


# ====================================================================================================
# A4: the maximum-accumulator boundary class (G67)
# ====================================================================================================

def test_a4_max_accumulator_boundary_class():
    import numpy as np
    from x2c.verification import agent_tools as T
    assert "max_accumulator" in T.ALL_CLASSES and "all_min" in T.PATTERNS
    spec, err = T.validate_spec({"name": "max_acc", "m": 2, "k": 12, "n": 2, "a_pattern": "all_min",
                                 "b_pattern": "all_min", "lo": -128})
    assert err is None
    A, B = T.materialize(spec)
    assert (A == -128).all() and (B == -128).all()
    assert "max_accumulator" in T.classify(A, B)
    assert int((A @ B).max()) == 12 * 128 * 128                     # the largest sum a 12-long INT8 product reaches
    assert "max_accumulator" not in T.classify(np.full((2, 2), -128.0), np.full((2, 2), 127.0))
    if "max_accumulator" in T.coverage_gaps__test_planner()["missing"]:
        assert any("max_acc" in s["name"] for s in T.baseline_plan())
