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


# ---- G93: the suite runs cleanly on a machine without the optional tools ----------------------------------------
# A test that needs Yosys, the agents library, the BMsemi_Model clone or the sky130-reram-fpga clone is SKIPPED with
# the reason when that tool is missing, instead of failing. On GitHub (tools installed) nothing changes: these errors
# can only appear when a tool is absent.
import importlib.util
import os
import socket

collect_ignore = []
if importlib.util.find_spec("BMsemi_Model") is None:
    collect_ignore.append("test_bmsemi.py")          # it imports BMsemi_Model at the top; clone it to run these tests

_MISSING_TOOL = (
    ("RuntimeError", "Yosys not found"),
    ("ModuleNotFoundError", "No module named 'agents'"),
    ("ModuleNotFoundError", "Cannot import BMsemi_"),
    ("ModuleNotFoundError", "No module named 'BMsemi_Model'"),
    ("ChipRepoError", "not a sky130-reram-fpga checkout"),
    ("FileNotFoundError", "BMsemi_Model not found at"),
    ("HarnessUnavailable", "the agent harness is not installed"),
)


def _missing_tool(excinfo):
    if excinfo is None:
        return None
    name, text = type(excinfo.value).__name__, str(excinfo.value)
    for kind, needle in _MISSING_TOOL:
        if name == kind and needle in text:
            return f"{kind}: {needle} (optional tool not installed here)"
    return None


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    if rep.failed and call.when in ("setup", "call"):
        why = _missing_tool(call.excinfo)
        if why:
            rep.outcome = "skipped"
            rep.longrepr = (str(item.path), item.location[1] or 0, f"Skipped: {why}")


# Unit tests must never reach the internet (a run once tried openrouter.ai 20 times). Local sockets stay allowed.
_real_connect = socket.socket.connect
_LOCAL = ("127.0.0.1", "::1", "localhost", "0.0.0.0")


def _guarded_connect(self, address):
    host = address[0] if isinstance(address, tuple) else None
    if host is not None and host not in _LOCAL:
        raise OSError(f"network blocked in tests: {host} (set X2C_TEST_NETWORK=1 to allow)")
    return _real_connect(self, address)


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    if os.environ.get("X2C_TEST_NETWORK") != "1":
        for var in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
            monkeypatch.delenv(var, raising=False)       # a proxy would hide the real host from the guard
        monkeypatch.setattr(socket.socket, "connect", _guarded_connect)


# Tests must not depend on this machine's git identity (the fix-agent test assumed none was set).
@pytest.fixture(autouse=True)
def _no_global_git_identity(monkeypatch, tmp_path_factory):
    empty = tmp_path_factory.getbasetemp() / "empty_gitconfig"
    empty.touch()
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(empty))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
