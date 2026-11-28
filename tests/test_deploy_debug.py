"""G23: A3 inside x2c deploy. A bug is injected into the X2 path of the DeepGate stand-in (no BMsemi_Model needed);
A3 must name it from the evidence, and the deploy must say so without changing anything."""
from pathlib import Path

import numpy as np
import pytest

from x2c.commands import deploy as D
from x2c.compiler import int8_net as N
from x2c.compiler.partition import has_chip, load_hardware
from x2c.verification import deploy_debug as dd


@pytest.fixture(scope="module")
def setup():
    hw = load_hardware()
    if not has_chip(hw):
        pytest.skip("hardware_config.json is the old 0.1 file")
    net, x, _ = D.build("deepgate", None, True)
    return net, x, N.golden(net, x), D.x2_4bit(hw, {})


def buggy(good, layer, kind):
    def mm(L, P):
        y = np.asarray(good(L, P), dtype=np.int64)
        if L.name != layer:
            return y
        return {"sign": -y, "offset": y + 7, "scale": 2 * y}[kind]
    return mm


@pytest.mark.parametrize("kind,cause", [("sign", "output_sign_inverted"), ("offset", "constant_offset"),
                                        ("scale", "output_scaled")])
def test_a3_names_an_x2_bug_in_the_deploy(setup, tmp_path, monkeypatch, kind, cause):
    monkeypatch.chdir(tmp_path)
    net, x, gold, good = setup
    layer = net.steps[2].name
    mm = buggy(good, layer, kind)
    t, rows = N.run(net, x, mm, gold)
    d = dd.diagnose(net, gold, t, rows, mm)
    assert d["facts"]["first_failing_step"] == layer and d["facts"]["acc_equal"] is False
    assert "hidden_earlier" not in d["facts"]                       # only this layer is broken
    assert d["final_cause"] == cause and d["known_fix"]


def test_an_exact_run_needs_no_a3(setup, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    net, x, gold, good = setup
    t, rows = N.run(net, x, good, gold)
    assert dd.diagnose(net, gold, t, rows, good) is None


def test_the_error_is_isolated_to_the_first_failing_step(setup, tmp_path, monkeypatch):
    """A bug in layer 2 makes every later step wrong too; A3 is pointed at layer 2, re-run on its golden input."""
    monkeypatch.chdir(tmp_path)
    net, x, gold, good = setup
    layer = net.steps[2].name
    t, rows = N.run(net, x, buggy(good, layer, "offset"), gold)
    rep = dd.build_report(net, gold, t, rows, buggy(good, layer, "offset"))
    assert rep["facts"]["first_failing_step"] == layer and len(rep["facts"]["failing_steps"]) > 1


def test_deploy_prints_a3_when_a_step_is_not_exact(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    real = D.x2_4bit

    def broken(hw4, programs):
        good = real(hw4, programs)
        return lambda L, P: -np.asarray(good(L, P), dtype=np.int64)
    monkeypatch.setattr(D, "x2_4bit", broken)
    ir = Path(__file__).resolve().parent / "fixtures" / "ir_public" / "mlp_chain.json"   # public stand-in: in every copy
    rc = D.main(["--workload", "deepgate", "--ir", str(ir), "--synthetic", "--out", str(tmp_path / "bundle")])
    out = capsys.readouterr().out
    assert rc == 1 and "ROOT CAUSE: output_sign_inverted" in out and "DEPLOYMENT FAILED" in out


def test_an_error_hidden_by_requantisation_is_traced_to_its_first_layer(setup, tmp_path, monkeypatch):
    """+7 on every X2 sum: early layers round it away (output still exact), a later one shows it. A3 is pointed at
    the FIRST layer whose X2 sums are wrong, and the report says the error was hidden."""
    monkeypatch.chdir(tmp_path)
    net, x, gold, good = setup
    mm = lambda L, P: np.asarray(good(L, P), dtype=np.int64) + 7
    t, rows = N.run(net, x, mm, gold)
    rep = dd.build_report(net, gold, t, rows, mm)
    assert rep is not None
    first_layer = next(s.name for s in net.steps if isinstance(s, N.Layer))
    assert rep["facts"]["first_failing_step"] == first_layer
    first_wrong_output = next(r["step"] for r in rows if not r["exact"])
    assert ("hidden_earlier" in rep["facts"]) == (first_wrong_output != first_layer)
