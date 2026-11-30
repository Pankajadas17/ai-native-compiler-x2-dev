"""Tests: the three real models (MNIST, DeepGate, MobileNetV2) deployed, replayed and on the engine RTL (3 former files: test_int8_net.py, test_deploy_chip.py, test_run_bundle.py)."""
from tests.helpers import FIXTURES
import json
import numpy as np
import pytest
import shutil
import x2c.commands.deploy as D
import x2c.commands.deploy as RB
from collections import Counter
from pathlib import Path
from x2c.compiler import int8_net as N
import x2c.compiler.x2 as xp
from x2c.compiler.ir import IRGraph
from x2c.compiler.partition import load_hardware


# ====================================================================================================
# test_int8_net.py: compiler/int8_net.py: module kinds from structure, INT8 lowering, the independent golden model, and the chip path
# ====================================================================================================
IR = FIXTURES / "ir"


def graph(name):
    return IRGraph.from_dict(json.loads((IR / f"{name}.json").read_text()))


def numpy_x2(L, P):
    """Exact integer stand-in for the X2: per group, uint8 patch . weights."""
    return xp.reference(L.W, P, L.attrs)


@pytest.fixture(scope="module")
def mnv2():
    net = N.build_mobilenet(graph("mobilenetv2"))
    x = np.random.default_rng(7).integers(0, 128, size=net.input_shape)
    N.calibrate(net, x)
    return net, x, N.golden(net, x)


def test_module_kinds_on_the_real_graph():
    kinds = N.infer_kinds(graph("mobilenetv2"))
    assert Counter(kinds.values()) == {"batchnorm": 16, "relu6": 11}


def test_kinds_refuse_an_unexplained_node():
    g = graph("mobilenetv2")
    sp = [n for n in g.nodes if n.op == "shape_preserving"]
    relu = next(n for n in sp if N.infer_kinds(g)[n.name] == "relu6")
    relu.inputs = [next(n.name for n in g.nodes if n.op == "add")]      # a shape_preserving node after an add: unknown
    with pytest.raises(ValueError, match="cannot infer"):
        N.infer_kinds(g)


def test_mobilenet_lowering(mnv2):
    net, x, gold = mnv2
    layers = [s for s in net.steps if isinstance(s, N.Layer)]
    assert len(layers) == 17 and sum(1 for s in net.steps if not isinstance(s, N.Layer)) == 4      # 3 adds + pool
    assert sum(1 for L in layers if L.lo == 0) == 11                                                # ReLU6 folded
    assert all(L.in_zp in (0, 128) for L in layers)
    for s in net.steps:
        v = gold[s.out if isinstance(s, N.Layer) else s[1]]
        assert v.min() >= -128 and v.max() <= 127                                                   # INT8 everywhere
    assert gold[net.output].shape == (10,)


def test_chip_path_is_exact_with_a_numpy_x2(mnv2):
    net, x, gold = mnv2
    _, rows = N.run(net, x, numpy_x2, gold)
    assert len(rows) == 21 and all(r["exact"] for r in rows)


def test_chip_path_is_exact_on_the_4bit_x2_model(mnv2):
    net, x, gold = mnv2
    hw = load_hardware()
    mm = lambda L, P: xp.run_layer(xp.pack_layer(L.name, {k: L.attrs[k] for k in ("K", "C", "R", "S", "groups")}, L.W, hw), P)[0]
    _, rows = N.run(net, x, mm, gold)
    assert all(r["exact"] for r in rows)


def test_a_wrong_x2_result_is_reported_at_its_layer(mnv2):
    net, x, gold = mnv2
    bad = net.steps[5].name

    def mm(L, P):
        y = numpy_x2(L, P)
        if L.name == bad:
            y = y.copy(); y[0, 0] += 1 << 12
        return y
    _, rows = N.run(net, x, mm, gold)
    first = next(r for r in rows if not r["exact"])
    assert first["step"] == bad


def test_offsets_are_corrected_exactly():
    """Signed input (+128 for the X2) and a model zero point: W . (x - zp) exactly."""
    rng = np.random.default_rng(3)
    ds = [{"name": "a", "W": rng.integers(-128, 128, size=(6, 9)), "requant": lambda acc: np.clip(acc >> 9, -128, 127), "model_zp": -5},
          {"name": "b", "W": rng.integers(-128, 128, size=(4, 6)), "requant": lambda acc: np.clip(acc >> 7, -128, 127), "model_zp": 3}]
    net = N.build_chain("t", ds, (9,), True)
    x = rng.integers(-128, 128, size=9)
    gold = N.golden(net, x)
    assert np.array_equal(gold["a"], np.clip((ds[0]["W"] @ (x + 5)) >> 9, -128, 127))
    _, rows = N.run(net, x, numpy_x2, gold)
    assert all(r["exact"] for r in rows) and net.steps[0].in_zp == 128


def test_padding_uses_the_zero_point():
    L = N.Layer("p", {"K": 1, "C": 1, "R": 3, "S": 3, "groups": 1, "stride": 1, "padding": 1, "op": "conv2d"},
                np.ones((1, 1, 3, 3), dtype=np.int64), np.zeros(1, dtype=np.int64), "input", 128)
    P, hw = N.im2col(-np.ones((1, 2, 2), dtype=np.int64), L)
    assert hw == (2, 2) and P.shape == (4, 1, 9) and set(np.unique(P)) == {127, 128}


def test_mnist_edge_filter_matches_its_definition():
    rng = np.random.default_rng(5)
    kp, kn = rng.integers(0, 2, size=(5, 5)), rng.integers(0, 2, size=(5, 5))
    img = rng.integers(0, 2, size=(1, 28, 28))
    net = N.build_mnist("m", kp, kn)
    gold = N.golden(net, img)
    pad = np.pad(img[0], 2)
    want = np.array([[np.sum(pad[y:y + 5, x:x + 5] * (kp - kn)) for x in range(28)] for y in range(28)])
    assert np.array_equal(gold["edge_map"], want)
    _, rows = N.run(net, img, numpy_x2, gold)
    assert all(r["exact"] for r in rows)


# ====================================================================================================
# test_deploy_chip.py: x2c deploy: one command from a model's IR to a verified deployment bundle for the chip.
# ====================================================================================================
def deploy(tmp_path, workload, *extra):
    out = tmp_path / workload
    rc = D.main_deploy(["--workload", workload, "--ir", str(IR / f"{workload}.json"), "--out", str(out), *extra])
    return rc, out, json.loads((out / "report.json").read_text())


def test_mobilenetv2_bundle(tmp_path):
    rc, out, r = deploy(tmp_path, "mobilenetv2")
    assert rc == 0 and r["ok"] and r["checks"] == {"x2_4bit_all_steps_exact": True, "bundle_replays_exactly": True}
    assert r["x2_layers"] == 17 and r["steps"] == 21 and r["module_kinds_inferred"] == {"batchnorm": 16, "relu6": 11}
    for f in ("plan.json", "host_program.json", "x2_program.npz", "expected.npz", "report.json"):
        assert (out / f).is_file(), f
    host = json.loads((out / "host_program.json").read_text())
    assert [s["step"] for s in host["steps"]].count("x2_layer") == 17 and host["output"] == "classifier"
    prog = np.load(out / "x2_program.npz")
    levels = [k for k in prog.files if k.endswith("__levels")]
    assert levels and all(prog[k].shape == (32, 32) and prog[k].max() <= 15 for k in levels)       # 4-bit cell levels
    exp = np.load(out / "expected.npz")
    assert "input" in exp.files and exp["classifier"].shape == (10,)
    assert r["a1"]["schedule_source"] and r["a1"]["latency_us"] > 0
    si = r["a1"]["silicon_estimate"]                      # programming x the team's mean verify pulses per 4-bit cell
    assert si["verify_pulses_per_cell"] == 2.665 and si["latency_us"] > r["a1"]["latency_us"]
    pa = r["programming_accuracy"]                       # weak levels 14/15 of the team's INT4 programming study
    assert pa["cells"] == sum(prog[k].size for k in levels)
    assert pa["cells_code14"] == sum(int((prog[k] == 14).sum()) for k in levels)
    assert 7.7 <= pa["expected_wrong_percent_at_least"] < 100
    assert "NOT silicon" in r["evidence_level"]


@pytest.mark.parametrize("workload", ["deepgate", "mnist"])
def test_synthetic_chains(tmp_path, workload):
    rc, out, r = deploy(tmp_path, workload, "--synthetic")
    assert rc == 0 and r["ok"] and "SYNTHETIC" in r["model"]


def test_engine_bitstream_is_bundled_when_built(tmp_path):
    rc, out, r = deploy(tmp_path, "mnist", "--synthetic")
    built = (D.ROOT / "chip_build" / D.ENGINE / f"{D.ENGINE}.bit").is_file()
    assert (r["engine_bitstream"]["file_in_bundle"] is not None) == built
    if built:
        assert (out / "engine" / "design.pcf").is_file()                     # the pin map travels with the bitstream
    else:
        assert "x2c build --example x2_engine2_4bit" in r["engine_bitstream"]["build"]


def chip_repo_present():
    from x2c.chip.flow import ChipRepoError, locate_repo
    try:
        locate_repo()
        return True
    except ChipRepoError:
        return False


@pytest.mark.skipif(not (shutil.which("iverilog") and shutil.which("vvp")), reason="Icarus not on PATH (Ubuntu terminal)")
@pytest.mark.skipif(not chip_repo_present(), reason="no sky130-reram-fpga checkout (the engine RTL uses its X2 model)")
def test_mnist_on_the_one_bit_engine_rtl(tmp_path):
    rc, out, r = deploy(tmp_path, "mnist", "--synthetic", "--sim")
    s = r["simulation_1bit"]
    assert rc == 0 and r["checks"]["x2_1bit_engine_rtl_all_steps_exact"] and s["layers_simulated"] == 1
    assert abs(s["total_cycles_predicted"] / s["total_cycles_measured"] - 1) < 0.05


def test_real_bmsemi_workloads(tmp_path):
    pytest.importorskip("BMsemi_Model.bm_models.models.deepgate")
    for wl, key in (("deepgate", "golden_equals_repo_deepgate_chain"), ("mnist", "golden_equals_repo_edge_map")):
        rc = D.main_deploy(["--workload", wl, "--out", str(tmp_path / wl)])
        r = json.loads((tmp_path / wl / "report.json").read_text())
        assert rc == 0 and r["checks"][key] and r["checks"]["x2_4bit_all_steps_exact"], (wl, r["checks"])


def test_real_weights_replace_the_seeded_ones(tmp_path):
    import x2c.compiler.int8_net as N
    g = D.load_ir("mobilenetv2", str(IR / "mobilenetv2.json"))
    net = N.build_mobilenet(g)
    first = next(s for s in net.steps if isinstance(s, N.Layer))
    w = np.random.default_rng(9).integers(-128, 128, size=first.W.shape)
    np.savez(tmp_path / "w.npz", **{first.name: w, f"{first.name}__bias": np.arange(first.W.shape[0])})
    rc, out, r = deploy(tmp_path, "mobilenetv2", "--weights", str(tmp_path / "w.npz"))
    assert rc == 0 and r["ok"] and r["weights"] == {"file": str(tmp_path / "w.npz"), "real_layers": 1, "layers": 17}
    assert any("real weights" in n for n in r["notes"])
    host = json.loads((out / "host_program.json").read_text())
    assert host["steps"][0]["epilogue"]["bias"] == list(range(first.W.shape[0]))


def test_bad_weights_are_refused(tmp_path):
    np.savez(tmp_path / "bad.npz", no_such_layer=np.zeros(3))
    with pytest.raises(SystemExit, match="unknown names"):
        D.main_deploy(["--workload", "mobilenetv2", "--ir", str(IR / "mobilenetv2.json"), "--weights", str(tmp_path / "bad.npz"),
                "--out", str(tmp_path / "o")])


def test_fabric_estimate_in_the_report(tmp_path):
    rc, out, r = deploy(tmp_path, "mobilenetv2")
    f = r["fabric"]
    assert "host_steps_on_fabric" in f or "error" in f
    if "host_steps_on_fabric" in f:
        assert f["host_only_steps"] == ["pool"]


# ====================================================================================================
# test_run_bundle.py: x2c replay: a deployment bundle replays from its files alone; a changed cell or a changed expectation is caught.
# ====================================================================================================
@pytest.fixture(scope="module")
def bundles(tmp_path_factory):
    out = {}
    for wl, extra in (("mnist", ["--synthetic"]), ("deepgate", ["--synthetic"]), ("mobilenetv2", [])):
        d = tmp_path_factory.mktemp(wl)
        assert D.main_deploy(["--workload", wl, "--ir", str(IR / f"{wl}.json"), "--out", str(d), *extra]) == 0
        out[wl] = d
    return out


@pytest.mark.parametrize("wl", ["mnist", "deepgate", "mobilenetv2"])
def test_replays_exactly_and_deploy_checks_it(bundles, wl):
    r = RB.replay(bundles[wl])
    assert r["exact"] and r["first_mismatch"] is None and r["x2_stats"]["compute_beats"] > 0
    rep = json.loads((bundles[wl] / "report.json").read_text())
    assert rep["checks"]["bundle_replays_exactly"] and rep["bundle_replay"]["exact"]


def test_a_changed_cell_is_caught(bundles, tmp_path):
    src = bundles["mnist"]
    for f in ("host_program.json", "expected.npz"):
        (tmp_path / f).write_bytes((src / f).read_bytes())
    arrays = dict(np.load(src / "x2_program.npz"))
    key = next(k for k in arrays if k.endswith("__levels"))
    lv = arrays[key].copy()
    r, c = map(int, np.argwhere(lv > 0)[0])
    lv[r, c] -= 1                                                    # one cell programmed one level too low
    arrays[key] = lv
    np.savez_compressed(tmp_path / "x2_program.npz", **arrays)
    res = RB.replay(tmp_path)
    assert not res["exact"] and res["first_mismatch"] == "edge"


def test_a_changed_expectation_is_caught(bundles, tmp_path):
    src = bundles["deepgate"]
    for f in ("host_program.json", "x2_program.npz"):
        (tmp_path / f).write_bytes((src / f).read_bytes())
    exp = dict(np.load(src / "expected.npz"))
    exp["fc3"] = exp["fc3"].copy()
    exp["fc3"][0] += 1
    np.savez_compressed(tmp_path / "expected.npz", **exp)
    assert RB.replay(tmp_path)["first_mismatch"] == "fc3"


def test_requant_specs():
    acc = np.array([5000, -5000, 123456])
    assert np.array_equal(N.requant_from_spec({"kind": "shift_clip", "shift": 4})(acc), [127, -128, 127])
    assert np.array_equal(N.requant_from_spec({"kind": "shift_clip", "shift": 12, "round": True})(acc), [1, -1, 30])
    spec = {"bias": [0, 0, 0], "mult": 3, "shift": 14, "out_zp": 1}
    ref = lambda a: np.clip(((np.asarray(a) * 3) >> 14) + 1, -128, 127)       # noqa: E731
    assert N.match_formula(ref, spec, [acc, acc * 7]) == "floor"
    assert N.match_formula(lambda a: np.zeros_like(a) + 99, spec, [acc]) is None
    assert N.requant_from_spec({"kind": "unserialized"}) is None
    with pytest.raises(ValueError, match="not replayable"):
        RB._requant({"kind": "unserialized"}, [])


def test_cli(bundles, capsys, tmp_path):
    assert RB.main_replay([str(bundles["mnist"])]) == 0 and "BUNDLE REPLAYS EXACTLY" in capsys.readouterr().out
    assert RB.main_replay([str(tmp_path)]) == 1 and "CANNOT REPLAY" in capsys.readouterr().out


def test_an_old_bundle_is_refused_with_the_fix(bundles, tmp_path):
    src = bundles["mnist"]
    for f in ("x2_program.npz", "expected.npz"):
        (tmp_path / f).write_bytes((src / f).read_bytes())
    prog = json.loads((src / "host_program.json").read_text())
    prog["steps"][0]["epilogue"] = "repo requant"                     # the format before replay support
    del prog["steps"][0]["x2"]
    (tmp_path / "host_program.json").write_text(json.dumps(prog))
    with pytest.raises(ValueError, match="older x2c deploy"):
        RB.replay(tmp_path)
    assert RB.main_replay([str(tmp_path)]) == 1



# ====================================================================================================
# x2c tcam: the team's TCAM search on the two X2 blocks
# ====================================================================================================
def test_tcam_encoding_by_hand():
    """Key bit 1 -> cells at (q row, B col) and (q-bar row, A col); query bit 1 drives the q row; don't-care: nothing."""
    from x2c.commands import tcam as T
    e = [{"slot": 17, "key": 0b10, "care": 0b11, "chunk_id": 7}]          # slot 17 = block 1, local slot 1 -> columns 2 (A), 3 (B)
    b1 = T.bank(e, 1)
    assert T.bank(e, 0).sum() == 0 and b1.sum() == 4
    assert b1[0, 2] == 1 and b1[1, 3] == 1            # bit 0 = 0: q row 0 -> A, q-bar row 1 -> B
    assert b1[2, 3] == 1 and b1[3, 2] == 1            # bit 1 = 1: q row 2 -> B, q-bar row 3 -> A
    assert T.query_rows(0b10, 0b11)[:4] == [0, 1, 1, 0] and sum(T.query_rows(0xFFFF, 0x00F0)) == 4
    c1 = [int(v) for v in np.asarray(T.query_rows(0b10, 0b11)) @ b1]
    m = T.matches(e, [0] * 32, c1, 0b10, 0b11)[0]
    assert (m["hamming_distance"], m["tdc_code"]) == (0, 4)
    c1 = [int(v) for v in np.asarray(T.query_rows(0b01, 0b11)) @ b1]
    assert T.matches(e, [0] * 32, c1, 0b01, 0b11)[0]["hamming_distance"] == 2


def test_tcam_scenario_on_the_x2_golden():
    from x2c.commands import tcam as T
    ents = T.demo_entries()
    qs = [(q, c) for q, c, _ in T.test_queries(ents)]
    for b in range(2):
        sc = T.scenario(b, T.bank(ents, b), qs)
        assert T.counts(sc.expected(), len(qs)) == sc.numeric_check["expect"]


def test_tcam_deploy_matches_the_team_search(tmp_path):
    pytest.importorskip("BMsemi_Model.bm_models.models.tcam")
    from x2c.commands import tcam as T
    assert T.main_tcam(["--query", "0x36C8", "--query", "0x36C9", "--max-hamming", "1", "--out", str(tmp_path)]) == 0
    r = json.loads((tmp_path / "report.json").read_text())
    assert r["ok"] and r["checks"] == {"cells_match_team_encoder": True, "x2_counts_equal_rows_times_cells": True,
                                       "matches_equal_team_search": True}
    res = json.loads((tmp_path / "results.json").read_text())
    assert [x["hit"] for x in res] == [True, True] and res[0]["matches"][0]["tdc_code"] == 32
    assert np.load(tmp_path / "x2_program.npz")["block0__levels"].shape == (32, 32)


def test_programming_accuracy_counts_weak_levels():
    from x2c.chip.x2 import programming_accuracy
    a = np.array([[0, 14], [15, 15]])
    pa = programming_accuracy([a], 4)
    assert (pa["cells"], pa["cells_code14"], pa["cells_code15"], pa["weak_share_percent"]) == (4, 1, 2, 75.0)
    assert pa["warning"] and programming_accuracy([a], 1) is None
