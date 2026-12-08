"""Keep the test suite away from a run's real results (G86).

GitHub run #50: the tests ran after the agents in run = full and (1) saved planted-bug deploy failures into the REAL
reports/a3_inbox, where they look like real failures, and (2) overwrote the agents' reports (eval_a3_*, eval_a4_*) with
the mock stand-in's. The casebook now refuses the real inbox under pytest, and the agent report files are put back
exactly as they were before the tests ran (files the tests created are removed)."""
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GUARDED = ["reports/a3_inbox", "reports/agents", "reports/eval_a1_logs", "reports/rtl_agent_logs", "reports/a2_failed",
           "reports/eval_a1_summary.json", "reports/eval_a3_summary.json", "reports/eval_a3_answers.json",
           "reports/eval_a4_summary.json", "reports/rtl_agent_report.json", "reports/rtl_bench_report.json",
           "reports/mapping_plan.json", "reports/mapping_agent_log.jsonl", "reports/fix_report.json",
           "reports/deploy_debug_report.json", "reports/deploy_debug_log.jsonl", "reports/test_agent_log.jsonl"]


@pytest.fixture(autouse=True)
def _no_planted_bug_flag_left_over(monkeypatch):
    """x2c fix --demo-bug sets X2C_PLANTED_BUG in its process; a test that ran it must not switch the casebook off for
    the tests after it. (The casebook itself refuses to write to the real inbox while pytest runs.)"""
    monkeypatch.delenv("X2C_PLANTED_BUG", raising=False)


@pytest.fixture(scope="session", autouse=True)
def _restore_agent_reports(tmp_path_factory):
    keep = tmp_path_factory.mktemp("agent_reports_before_tests")
    saved = []
    for rel in GUARDED:
        p = ROOT / rel
        if p.is_dir():
            shutil.copytree(p, keep / rel)
            saved.append(rel)
        elif p.is_file():
            (keep / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, keep / rel)
            saved.append(rel)
    yield
    for rel in GUARDED:
        p = ROOT / rel
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)
        elif p.exists():
            p.unlink()
        if rel in saved:
            src = keep / rel
            if src.is_dir():
                shutil.copytree(src, p)
            else:
                p.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, p)
