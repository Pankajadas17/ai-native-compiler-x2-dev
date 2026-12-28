"""x2c flow: a model + its mapping file on the X2 crossbars, chained to the output; A1 writes a mapping file when there is
none, A4 tests the file's risky spots, A3 names a failure. Small fixture models (tests/fixtures.zip), no network."""
import copy
import json

import numpy as np
import pytest

from tests.helpers import FIXTURES

pytest.importorskip("ai_edge_litert")
@pytest.fixture(autouse=True)
def _own_agent_store(tmp_path_factory, monkeypatch):
    """No test reads or fills the project's agent_store."""
    monkeypatch.setenv("X2C_AGENT_STORE", str(tmp_path_factory.mktemp("store")))


MNIST = FIXTURES / "tflite" / "mnist_cnn.tflite"
MOBILENET = FIXTURES / "tflite" / "keras_mobilenet_v2.tflite"


def _hw():
    from x2c.compiler.partition import load_hardware
    hw = copy.deepcopy(load_hardware())
    hw["x2"]["cell_bits"] = 4
    return hw


def test_x2c_writes_a_legal_mapping_file_when_there_is_none():
    import x2c.compiler.maestro as M
    import x2c.frontend.sources as S
    from x2c.compiler import mapping_writer as MW
    g, hw = S.load(MOBILENET), _hw()
    w = MW.write(g, "net", hw, MW.MockMappingWriterLLM())
    m = M.parse(w["text"])                                       # the team's format, read by the team-file parser
    assert not M.check(m, hw["x2"]["blocks"])[0] and not M.match(g, m["layers"])
    assert w["a1"]["accepted"] == {} and w["cost"]["chosen"] == w["cost"]["baseline"]   # the stand-in keeps the baseline
    L = MW.layers_of(g)[0]
    assert "error" in MW.evaluate(L, {"filters_per_pe": 1, "row_fold": L["C"] * L["R"] * L["S"] - 1, "cluster": 3}, hw) \
        or "error" in MW.evaluate(L, {"filters_per_pe": 0, "row_fold": 1, "cluster": 1}, hw)


def test_a1_choices_are_accepted_only_when_legal_and_cheaper():
    import x2c.frontend.sources as S
    from x2c.agents.llm import Action
    from x2c.compiler import mapping_writer as MW
    g, hw = S.load(MOBILENET), _hw()
    L = MW.layers_of(g)
    base = [MW.baseline(x, hw) for x in L]
    i = next(k for k, b in enumerate(base) if b["cluster"] > 1) + 1          # a layer whose folds run on several PEs

    class Proposer:                                              # proposes: one worse, one illegal, one not a layer
        def start(self, goal, schemas, system_prompt=None):
            return Action("tool_calls", calls=[("layers", {})])

        def send_tool_results(self, results, force_final=False):
            b = base[i - 1]
            return Action("final", text=json.dumps({"choices": {
                str(i): {"filters_per_pe": b["filters_per_pe"], "row_fold": b["row_fold"], "cluster": 1},
                "1": {"filters_per_pe": 9999, "row_fold": 1, "cluster": 1}, "x": {}}}))
    w = MW.write(g, "net", hw, Proposer())
    assert w["a1"]["accepted"] == {} and set(w["a1"]["rejected"]) == {str(i), "1", "x"}
    assert w["layers"] == base


def test_the_flow_runs_a_model_without_a_team_file_exactly(tmp_path):
    from x2c.commands.flow import flow
    rep = flow(str(MNIST), llm="mock", out=tmp_path)
    assert rep["ok"] and rep["mapping_source"].startswith("x2c") and rep["chain"]["ops_differ"] == 0
    assert rep["chain"]["layers_on_crossbars"] == rep["chain"]["layers_exact"] == 2 and rep["output"]["equal_to_tflite"]
    assert rep["a4"]["all_pass_on_healthy"] and rep["a3"] is None              # no failure: no debugging
    logs = tmp_path / "logs"
    names = [s["name"] for s in rep["steps"]]
    assert names == ["inputs", "mapping", "check", "reference", "a4-tests", "circuits", "chain", "output"]
    assert (logs / "run_log.txt").read_text().count("PASS") == 7 and len(list((logs / "steps").glob("*.json"))) == 8
    assert (logs / "layers" / "layer1.json").exists() and (logs / "layers" / "layer1" / "input_int8.npy").exists()
    page = (logs / "agents" / "AGENTS.md").read_text()            # every run says what each agent did, stand-ins included
    assert "No AI model was called" in page and "A1: step by step" in page and "A4: step by step" in page
    assert not rep["agents"]["A2"]["used"] and not rep["agents"]["A3"]["used"] and rep["agents"]["A1"]["used"]
    for f in ("a1_mapping.jsonl", "a4_mapping_tests.jsonl"):
        ev = [json.loads(x) for x in (logs / "agents" / f).read_text().splitlines()]
        assert ev[0]["kind"] == "asked" and "stand-in" in ev[0]["who"] and ev[-1]["kind"] == "answer"
        assert any(e["kind"] == "tool_call" and e["code_answered"] for e in ev)
    assert (tmp_path / "mapping" / "mnist_cnn_x2c.m").exists() and json.loads((tmp_path / "report.json").read_text())["ok"]


def test_a_planted_bug_is_caught_and_a3_names_it(tmp_path):
    from x2c.commands.flow import flow
    rep = flow(str(MNIST), plant_bug="sign_flip", a4=False, out=tmp_path)
    assert not rep["ok"] and rep["chain"]["failing_layers"][0] == 1
    assert rep["a3"]["final_cause"] == "output_sign_inverted" and "accumulators differ" in rep["a3"]["facts"]["where"]
    assert (tmp_path / "logs" / "agents" / "a3_evidence.json").exists() and rep["steps"][-1]["name"] == "debug"


def test_a_mapping_that_does_not_match_the_model_stops_with_the_reason(tmp_path):
    from x2c.commands.flow import flow
    bad = tmp_path / "bad.m"
    import x2c.frontend.sources as S
    from x2c.compiler import mapping_writer as MW
    text = MW.write(S.load(MNIST), "net", _hw())["text"]
    bad.write_text(text.replace("K: ", "K: 1", 1))
    rep = flow(str(MNIST), mapping=str(bad), out=tmp_path / "o")
    assert not rep["ok"] and rep["stopped_at"] == "check" and rep["steps"][-1]["ok"] is False


def test_a4_tests_pass_on_the_healthy_model_and_catch_planted_bugs():
    import x2c.compiler.maestro as M
    import x2c.frontend.sources as S
    from x2c.agents import mapping_tests as MT
    from x2c.compiler import mapping_writer as MW
    g, hw = S.load(MOBILENET), _hw()
    m = M.parse(MW.write(g, "net", hw)["text"])
    specs = MT.stand_in_plan(MT.features(g, m, hw))
    assert all(r["passed"] for r in MT.run_tests(g, m, hw, specs))
    sc = MT.self_check(g, m, hw, specs)
    assert sc["healthy_all_pass"] and "EXT_rows_beyond_16_lost" in sc["caught"] and len(sc["caught"]) >= 25
    bad = MT.run_tests(g, m, hw, [{"layer": 999, "input": "random"}, {"layer": 1, "input": "nonsense"}])
    assert all("error" in r for r in bad)                       # a malformed test is reported, never a crash


def test_a_fault_changes_the_crossbar_sums_but_not_the_exact_ones():
    import x2c.compiler.maestro as M
    import x2c.frontend.sources as S
    import x2c.verification.tflite as T
    import x2c.verification.x2_checks as F
    from x2c.commands.mapped import run_layer
    from x2c.compiler import mapping_writer as MW
    g, hw = S.load(MNIST), _hw()
    m = M.parse(MW.write(g, "net", hw)["text"])
    op = [o for o in g.ops if o.type in T.CONV_OPS][0]
    x = np.random.default_rng(1).integers(-128, 128, (6, 6, 1)).astype(np.int8)
    keep, keep2 = {}, {}
    row, _, _ = run_layer(g, op, m["layers"][0], None, hw, "fast", x_in=x, keep=keep)
    row2, _, _ = run_layer(g, op, m["layers"][0], None, hw, "fast", x_in=x, fault=F.sign_flip, keep=keep2)
    assert row["exact"] and (keep["acc"] == keep["golden_acc"]).all()
    assert (keep2["acc"] == -keep2["golden_acc"]).all() and (keep2["golden_acc"] == keep["golden_acc"]).all()


def test_a4_without_an_answer_falls_back_to_the_code_s_tests(tmp_path, monkeypatch):
    """A model that is down must not turn an exact run into a failure; the log says why the fallback was used."""
    from x2c.agents import mapping_tests as MT
    from x2c.agents.llm import LLMUnavailable
    from x2c.commands.flow import flow

    class Down:
        def start(self, *a, **k):
            raise LLMUnavailable("no host answered")
    monkeypatch.setattr(MT, "MockMappingTestLLM", Down)
    rep = flow(str(MNIST), llm="mock", out=tmp_path)
    assert rep["ok"] and "no host answered" in rep["a4"]["fallback"] and rep["a4"]["tests"] > 0
    assert "no host answered" in (tmp_path / "logs" / "agents" / "AGENTS.md").read_text()


def test_the_team_s_model_given_as_a_file_uses_the_team_s_mapping():
    """x2c must never write its own mapping for a model the team has mapped, however the model is named."""
    import x2c.compiler.maestro as M
    from x2c.frontend.bmsemi_models import TEAM_TFLITE
    assert M.mapping_for("some/folder/" + TEAM_TFLITE["yolo26n"].split("/")[-1]) == M.mapping_for("yolo26n") != None  # noqa: E711


@pytest.fixture
def one_build(monkeypatch):
    """The bitstream is the same for every model: built once for all tests of this file."""
    import shutil
    from x2c.compiler import hardware_files as H
    real = H.bitstream

    def once(folder, log, slot=None):
        if not _BUILT:
            _BUILT.update(real(folder, log, slot))
            if "error" not in _BUILT:
                _BUILT["_"] = [(f, (folder / f).read_bytes()) for f in (H.BITSTREAM, "pins.pcf")]
        for f, data in _BUILT.get("_", []):
            (folder / f).write_bytes(data)
        return {k: v for k, v in _BUILT.items() if k != "_"}
    monkeypatch.setattr(H, "bitstream", once)
    return shutil.which("iverilog")


_BUILT = {}


@pytest.mark.parametrize("model", [MNIST, MOBILENET])
def test_both_files_alone_compute_the_model(model, tmp_path, one_build, monkeypatch):
    """The files read back from disk: the cells are the model's INT8 weights; with the eFPGA's numbers they give TFLite's values in
    every layer and operation. With the chip tools: also on the simulated chip, booted from the .bit file, and the whole model on it."""
    import x2c.compiler.maestro as M
    import x2c.frontend.sources as S
    import x2c.verification.tflite as T
    from x2c.compiler import hardware_files as H
    from x2c.compiler import mapping_writer as MW
    g, hw = S.load(model), _hw()
    m = M.parse(MW.write(g, "net", hw)["text"])
    it = T.interpreter(str(model))
    T.run_model(it, T.model_input(it, seed=3))
    kept = _keep_the_recordings(tmp_path, monkeypatch)
    r = H.make(g, m, "net", it, hw, tmp_path / "hardware", tmp_path / "logs", say=kept.append)
    assert all(x["differ"] == 0 and x["weights_wrong"] == 0 and x["in_the_efpga"] for x in r["layers"]) and len(r["layers"]) == len(m["layers"])
    assert all(x["differ"] == 0 for x in r["operations"]) and (len(r["operations"]) >= 10) == (model == MOBILENET)          # its residual ADDs
    readme, checks = ((tmp_path / "hardware" / f).read_text() for f in ("README.md", "CHECKS.md"))
    assert r["program"]["cell_bits"] == 1 and "2_crossbar_weights.bin" in readme and "0x30000004" in readme and "efpga_numbers.json" in readme
    assert "the team has given none for this model" in checks and "SOFTMAX" in checks                 # said, never counted as right
    assert checks.splitlines()[4] == "Do the weights give the team's embedding values? Not checked: the team has given none for net."     # START_HERE.md shows this line, too
    import hashlib
    assert hashlib.sha256((tmp_path / "hardware" / "2_crossbar_weights.bin").read_bytes()).hexdigest() + "  2_crossbar_weights.bin" in readme
    from x2c.paths import ROOT
    assert f"commit `{json.loads((ROOT / 'config' / 'external_repos.json').read_text())['sky130-reram-fpga']['commit'][:7]}`" in readme
    top = checks.splitlines()[2]                                                                      # START_HERE.md shows this line
    assert not r["final"] and "NOT the final files" in readme and top.startswith("**NOT FINAL YET:**" if r["ok"] else "**NO:**")      # its softmax waits for A2's circuit
    assert not r["ok"] or ("matmul8" in top) == (model == MNIST) and r["summary"].startswith("NOT FINAL YET")                          # MobileNet: a MEAN, too
    ran = {"ok": True}
    assert H.verdict({**r, "ok": True, "missing": [], "whole": ran})[0] and not H.verdict({**r, "ok": False, "missing": [], "whole": ran})[0]
    final, why = H.verdict({**r, "ok": True, "missing": [], "whole": {"ok": None, "why": "no compiler"}})
    assert not final and why.endswith("the whole model did not run on the simulated chip: no compiler")
    assert ("wishbone_sample.bin" in readme) == (tmp_path / "hardware" / "wishbone_sample.bin").is_file() == ("error" not in r["bitstream"])
    if "error" in r["bitstream"]:                               # no chip tools here: said plainly, never a pass
        assert not r["ok"] and not (tmp_path / "hardware" / "1_efpga_bitstream.bit").exists() and "**NO**" in checks
        return
    sim = r["replay"]
    assert r["ok"] and (tmp_path / "hardware" / "1_efpga_bitstream.bit").stat().st_size == r["bitstream"]["bytes"] and r["bitstream"]["mhz"] >= H.CLOCK_MHZ
    assert sim["reads_equal"] == sim["reads"] > 0 and sim["cells_read_back"] == sim["cells_read_back_right"] >= 1024
    assert sim["finished"]["values"] > 0 and len(sim["operations"]) == sum(not x["needs"] for x in r["operations"])
    assert (sim["parts"]["values"] > 0) == (model == MOBILENET)          # MNIST's only split sum has 43 parts: too long to simulate
    assert "**NO**" not in checks and (tmp_path / "hardware" / "first_test.csv").read_text().count("\n") == sim["sums"]["values"] // 2 + 1
    if "bits" in r["loaded"]:                                    # with FABulous: every configuration latch of the chip was read
        assert r["loaded"]["configured"] and r["loaded"]["differ"] == 0 and r["loaded"]["bits"] > 190_000
        _the_whole_model_ran(g, r, checks, tmp_path, kept, it, hw, model == MNIST)
    else:
        assert r["whole"]["ok"] is None and "Did the whole model run on the simulated chip? **NOT RUN:** FABulous is not installed" in checks
    _the_data_flow_is_there(sim, tmp_path / "logs")
    _the_sample_is_right(sim, tmp_path / "hardware")


def _keep_the_recordings(folder, monkeypatch):
    """hardware_files.make throws the two recordings away when they are the same: keep them for _the_whole_model_ran."""
    import shutil
    from x2c.verification import whole_chip as W
    real, said = W.same_as_slow, []

    def compare(slow, fast):
        if not (folder / "slow_recording.txt").exists():
            shutil.copy(slow, folder / "slow_recording.txt")
        return real(slow, fast)
    monkeypatch.setattr(W, "same_as_slow", compare)
    return said


def _the_whole_model_ran(g, r, checks, folder, said, it, hw, small):
    """Every layer at every place, every other operation, on the fast simulation of the built bitstream; and it notices what it must notice."""
    from x2c.compiler import hardware_files as H
    from x2c.verification import whole_chip as W
    from x2c.verification import whole_model as WM
    whole = r["whole"]
    n = WM.count(whole)
    assert whole["ok"] and n["layers"] == n["layers_right"] == len(r["layers"]) and n["values"] == n["right"] and n["layer_values"] == sum(x["values"] for x in r["layers"])
    assert n["others"] == n["others_right"] == sum(not x["needs"] for x in r["operations"]) and n["loads"] == r["program"]["loads"] and sum("values right" in s for s in said) == n["layers"] + n["others"]
    port, same = whole["port"], whole["same_as_slow"]
    assert port["ok"] and port["cells"] == port["answers_right"] == r["program"]["cell_writes"] and port["loads"] == port["loads_right"] == r["program"]["loads"] and port["sums"] == port["sums_right"] == 32 * port["loads"]
    assert same["ok"] and same["events"] == same["same"] > 2000 and same["answers_right"]
    assert checks.splitlines()[6].startswith("Did the whole model run on the simulated chip? **NOT ALL OF IT YET:**") and "SOFTMAX" in checks.splitlines()[6]        # START_HERE.md shows this line, too
    page = (folder / "hardware" / WM.FOLDER / WM.PAGE).read_text()
    assert "Every value is right" in page and "✗" not in page and page.count("<tr><td>") == n["layers"] + n["others"]
    out = np.load(folder / "logs" / "whole_model" / WM.VALUES)
    assert sum(v.size for v in out.values()) == n["values"] and not (folder / "logs" / "whole_model" / "recording.txt").exists()
    if not small:
        return
    # one wrong cell in the crossbars, and the layer's values are wrong; a crossbar copy that is one clock late, and the recordings differ
    pm, cells = H.read(folder / "hardware", {**hw, "x2": {**hw["x2"], "cell_bits": 1}})
    steps = H.read_numbers(folder / "hardware")
    ref, x = WM.references(g, steps, it), np.array(it.get_tensor(g.inputs[0]))
    fabric, settings = H.F.DESIGN, (2, 63 << 8 | 255)
    chips = W.build(fabric, W.ROOT / "chip_build" / "fabric_sim" / fabric / "configured_fabric.v", WM.BUILT / "chip", settings)
    assert not any(q["wrong"] for q in WM.chain(chips, g, pm, cells, steps, x, ref, hw, slot=False)[0])
    cells[0] = cells[0].copy()
    cells[0][0, 7] ^= 1                                          # the largest digit of one weight
    rows = WM.chain(chips, g, pm, cells, steps, x, ref, hw, slot=False)[0]
    assert [q["wrong"] > 0 for q in rows if q["values"]] == [True] + [False] * (n["layers"] + n["others"] - 1)
    late = folder / "late.cpp"
    late.write_text(W.SOURCE.read_text().replace("COMPUTE_DELAY = 450", "COMPUTE_DELAY = 451"))
    words = [int(v, 16) for v in (folder / "logs" / "replay" / "first_loads.hex").read_text().split()]
    old, W.SOURCE = W.SOURCE, late
    try:
        answers, _ = W.build(fabric, W.ROOT / "chip_build" / "fabric_sim" / fabric / "configured_fabric.v", folder / "late", settings).replay(words, folder / "late.txt")
    finally:
        W.SOURCE = old
    same = W.same_as_slow(folder / "slow_recording.txt", folder / "late.txt")
    assert len(answers) == r["replay"]["reads"] and not same["ok"] and "slow (" in same["first_different"]              # the answers are right, only too late


def _the_data_flow_is_there(sim, logs):
    moved, d = sim["dataflow"], logs / "dataflow"               # how data moved on the simulated chip, every value
    assert moved["sums_equal_columns"] == moved["sums"] == sim["sums"]["values"] and moved["events"] > 1000
    page = (d / "CHIP_DATA_FLOW.md").read_text()
    assert "**NO**" not in page and "The weights go in through Wishbone" in page and "The eFPGA finishes the values" in page and "$var" in (d / "first_position.vcd").read_text()
    assert (d / "events.csv").read_text().count("\n") == moved["events"] + 1
    rows = (logs / "values_on_the_simulated_chip.csv").read_text().splitlines()
    assert len(rows) == sim["reads"] + 1 and not any(",NO," in x for x in rows)


def _the_sample_is_right(sim, folder):
    """What the hardware team tests its Wishbone tool with: the first loads of the file, and the simulated crossbar's answer to every cell."""
    import csv
    from x2c.compiler import hardware_files as H
    w, whole = (np.frombuffer((folder / f).read_bytes(), dtype="<u4") for f in (H.SAMPLE, H.WEIGHTS))
    with open(folder / H.SAMPLE_LIST, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert 1 <= sim["sample"]["loads"] <= 4 and len(rows) == len(w) == sim["sample"]["words"] and w[-1] == H.END and (w[:-1] == whole[:len(w) - 1]).all()
    assert [int(r["word"], 16) for r in rows] == w.tolist() and [int(r["word_number"]) for r in rows] == list(range(len(w)))
    cells = [(int(r["answer"], 16), 3 * int(r["cell_becomes"]), int(r["column"])) for r in rows if r["what_it_is"] == "cell"]
    assert len(cells) == sim["sample"]["cells"] >= 1024 and all((a >> 19, a >> 14 & 31) == (mode, col) for a, mode, col in cells)


@pytest.mark.parametrize("break_it", [None, "M", "table", "bias"])
def test_yolo26n_on_the_simulated_design(tmp_path, monkeypatch, break_it):
    """Both files on the design's Verilog (no chip build): crossbar sums, a sum in parts, finished values and all 34 operations
    without crossbars equal TFLite. One wrong number for the eFPGA, and the values are wrong: on paper and on the chip."""
    import shutil
    import x2c.compiler.maestro as M
    import x2c.verification.tflite as T
    from x2c.commands.deploy import engine_x2_config
    from x2c.compiler import hardware_files as H
    from x2c.verification import chip_run
    monkeypatch.delenv("X2C_FABULOUS_PYTHON", raising=False)
    g, hw = _yolo_or_skip(), _hw()
    if not shutil.which("iverilog"):
        pytest.skip("needs Icarus Verilog")
    hw["x2"]["cell_bits"] = 1
    m = M.load(M.mapping_for("yolo26n"))
    it = T.interpreter(g.path)
    T.run_model(it, T.model_input(it, seed=3))
    H.write(g, {"layers": m["layers"][:3]}, hw, tmp_path, 63)
    H.write_numbers(g, tmp_path)
    if break_it:
        f = tmp_path / H.NUMBERS
        d = json.loads(f.read_text())
        op = next(o for o in d["operations"] if o["where"] == "crossbars")
        if break_it == "table":
            op["table"] = "00" + op["table"][2:] if op["table"][:2] != "00" else "01" + op["table"][2:]
            op["table"] = op["table"][::-1]
        else:
            op["M" if break_it == "M" else "c"][0] += 1 << 28 if break_it == "M" else 5000
        f.write_text(json.dumps(d))
    (pm, cells), steps = H.read(tmp_path, hw), H.read_numbers(tmp_path)
    rows = H.every_layer(g, pm, cells, steps, it, hw)
    r = chip_run.run(tmp_path, pm, cells, steps, g, it, hw, engine_x2_config(), tmp_path / "logs" / "replay")
    assert r["sums"]["right"] == r["sums"]["values"] and r["cells_read_back"] == r["cells_read_back_right"] > 3000
    if break_it:
        assert rows[0]["differ"] > 0 and not r["ok"] and r["finished"]["right"] < r["finished"]["values"] and r["wrong"][0]["layer"] == 1
        return
    assert r["ok"] and r["on"].startswith("the design's RTL") and [x["differ"] for x in rows] == [0, 0, 0]
    assert r["layers"] == [1, 3] and r["parts"] == {"values": 54, "right": 54} and r["finished"] == {"values": 162, "right": 162}
    assert len(r["operations"]) == 37 and {o["type"] for o in r["operations"]} == {"ADD", "SUB", "MUL", "QUANTIZE", "LOGISTIC", "MAX_POOL_2D", "REDUCE_MAX"}
    _the_data_flow_is_there(r, tmp_path / "logs")
    _the_sample_is_right(r, tmp_path)
    assert r["sample"]["loads"] == 4                                                                      # both crossbars, twice
    assert "A sum in parts: layer 3, filter 0" in (tmp_path / "logs" / "dataflow" / "CHIP_DATA_FLOW.md").read_text()


def test_crossbars_the_wrong_way_round_are_noticed(tmp_path):
    """Seen on 2026-12-24: the placer put the design's crossbar 0 on the chip's crossbar 1, so the weights were on the wrong one."""
    from x2c.compiler import hardware_files as H
    d = tmp_path / "x2_engine3"
    d.mkdir()

    def placed(a, b):
        cells = {f"engine.x2_{k}": {"type": "RERAM_CIM_32x32", "attributes": {"NEXTPNR_BEL": f"{site}/A"}} for k, site in ((0, a), (1, b))}
        (d / "x2_engine3_out.json").write_text(json.dumps({"modules": {"x2_engine3": {"cells": cells}}}))
        return H.swapped(d)
    assert placed("X20Y6", "X20Y14") is False and placed("X20Y14", "X20Y6") is True
    (d / "x2_engine3_out.json").write_text("{")
    assert H.swapped(d) is None


def test_the_weights_file_speaks_the_chip_team_s_wishbone_words():
    """The words of the crossbar's own test bench (cim32x32wb_tb.sv, case 16) and the settings the engine's bitstream holds."""
    from x2c.commands.deploy import engine_x2_config
    from x2c.compiler import hardware_files as H
    assert H.cell_words(1, 2, 1) == 0xC41000FF and H.cell_words(0, 4, 5) == 0x085000FF
    c = engine_x2_config()
    assert H.SETTINGS[:2] == (c.target_set2 << 16 | c.target_set1, c.target_reset2 << 16 | c.target_reset1)
    t = H.SETTINGS[2]
    assert (t & 0x3FF, t >> 10 & 0x3FF, t >> 30) == (c.no_of_clk_cycles, c.counter_value, c.tdc_dead_time) and t >> 27 & 1 == 1
    from x2c.chip.flow import ChipRepo, ChipRepoError
    try:
        bench = ChipRepo().read_text("ip/sky130_bmlabs_reram/verilog/behavioral/sky130_bmlabs_reram__cim32x32wb_tb.sv").replace("_", "")
    except ChipRepoError:
        return
    for word in (0xC41000FF, 0x085000FF, H.SETTINGS[0], H.SETTINGS[1], t & ~(1 << 27)):
        assert f"{word:08X}" in bench


def _mnist_weights_file(folder):
    import x2c.compiler.maestro as M
    import x2c.frontend.sources as S
    from x2c.compiler import hardware_files as H
    from x2c.compiler import mapping_writer as MW
    g, hw = S.load(MNIST), _hw()
    m = M.parse(MW.write(g, "net", hw)["text"])
    H.write(g, m, {**hw, "x2": {**hw["x2"], "cell_bits": 1}}, folder, 63)
    return g, m, hw


def test_a_tool_written_from_the_readme_fills_both_crossbars(tmp_path):
    """There was no format and no tool: the README's steps must be enough. A tool that does only those, on two pretend crossbars, puts
    the right cells in. A load that the simulation did not send word for word is not in the sample."""
    from x2c.compiler import hardware_files as H
    _, _, hw = _mnist_weights_file(tmp_path)
    cells = H.read(tmp_path, hw)[1]

    def tool(raw):
        w, i, settings, held, sent = [int.from_bytes(raw[k:k + 4], "little") for k in range(0, len(raw), 4)], 0, [0, 0], ({}, {}), []
        while w[i] != 0xFFFFFFFF:
            crossbar, count = w[i] >> 24, w[i] & 0xFFFFFF
            for word in w[i + 1:i + 1 + count]:
                answer = 0xA0000000
                if settings[crossbar] < 3:
                    settings[crossbar] += 1
                else:
                    one, row, column = word >> 30 == 3, word >> 25 & 31, word >> 20 & 31
                    held[crossbar][row, column] = one
                    answer = (3 if one else 0) << 19 | column << 14 | (13000 if one else 9000)
                sent.append((crossbar, word, answer))
            i += 1 + count
        return sent, held
    sent, _ = tool((tmp_path / H.WEIGHTS).read_bytes())
    r = H.write_sample(tmp_path, sent)
    again, held = tool((tmp_path / H.SAMPLE).read_bytes())
    assert r["loads"] == 4 and again == sent[:len(again)] and r["words"] == len(again) + 4 + 1 and r["cells"] == len(again) - 6
    for b in (0, 1):
        assert all(held[b][y, x] == cells[2 + b][y, x] for y in range(32) for x in range(32))
    _the_sample_is_right({"sample": r}, tmp_path)
    second = int(np.frombuffer((tmp_path / H.WEIGHTS).read_bytes()[:4], dtype="<u4")[0]) & 0xFFFFFF              # load 1 starts here
    assert H.write_sample(tmp_path, [*sent[:second + 9], (1, sent[second + 9][1] ^ 3 << 30, 0), *sent[second + 10:]])["loads"] == 1
    assert H.write_sample(tmp_path, []) == {"loads": 0, "words": 0, "cells": 0} and not (tmp_path / H.SAMPLE).exists() and not (tmp_path / H.SAMPLE_LIST).exists()


def test_a_damaged_weights_file_is_caught(tmp_path):
    import x2c.verification.tflite as T
    from x2c.compiler import hardware_files as H
    g, _, hw = _mnist_weights_file(tmp_path)
    f = tmp_path / H.WEIGHTS
    good = np.frombuffer(f.read_bytes(), dtype="<u4")
    pm, cells = H.read(tmp_path, hw)
    rec, W = pm["layers"][0], T.matrix_weights(g, next(o for o in g.ops if o.type in T.CONV_OPS))
    assert (H.weights_of(rec, cells) == W).all()
    _, _, at, _, place = rec["folds"][0]["loads"][0]
    _, _, _, r0, c0, _, _ = place[0]
    i = at + 4 + r0 * 32 + c0                                   # header, 3 settings, then the first load writes every cell, row by row

    def broken(change):
        w = good.copy()
        change(w)
        f.write_bytes(w.tobytes())
        return H.read(tmp_path, hw)[1]
    assert (good[i] >> 25 & 31, good[i] >> 20 & 31) == (r0, c0)
    flipped = broken(lambda w: w.__setitem__(i, w[i] ^ 3 << 30))          # one cell: 1 <-> 0
    assert (H.weights_of(rec, flipped) != W).sum() == 1
    for change, why in ((lambda w: w.__setitem__(i, w[i] & ~np.uint32(0xFF)), "not a cell write"),              # no pulse
                        (lambda w: w.__setitem__(at + 1, 0), "settings words"),
                        (lambda w: w.__setitem__(at, 2 << 24 | w[at]), "crossbar 2"),
                        (lambda w: w.__setitem__(-1, 0), "END")):
        with pytest.raises(ValueError, match=why):
            broken(change)
    for cut in (good.tobytes()[:-4], good.tobytes()[:-2], good.tobytes()[: len(good) * 2]):
        f.write_bytes(cut)
        with pytest.raises(ValueError, match="cut or damaged"):
            H.read(tmp_path, hw)


def test_one_wrong_cell_fails_the_whole_check(tmp_path, monkeypatch):
    """The last word of make(): a file with one wrong cell is not ok, and CHECKS.md says where."""
    import x2c.verification.tflite as T
    from x2c.compiler import hardware_files as H
    g, m, hw = _mnist_weights_file(tmp_path / "w")
    it = T.interpreter(str(MNIST))
    T.run_model(it, T.model_input(it, seed=3))
    real = H.write

    def damaged(g, m, hw, folder, limit):
        out = real(g, m, hw, folder, limit)
        f = folder / H.WEIGHTS
        w = np.frombuffer(f.read_bytes(), dtype="<u4").copy()
        w[4] ^= 3 << 30                                          # crossbar 0, row 0, column 0: the +1 bit of the first weight
        f.write_bytes(w.tobytes())
        return out
    monkeypatch.setattr(H, "write", damaged)
    monkeypatch.setattr(H, "bitstream", lambda *a: {"error": "not built in this test"})
    r = H.make(g, m, "net", it, hw, tmp_path / "hardware", tmp_path / "logs")
    page = (tmp_path / "hardware" / "CHECKS.md").read_text()
    assert not r["ok"] and r["layers"][0]["weights_wrong"] == 1 and "1 weights WRONG" in r["summary"]
    assert f"**NO**: {sum(x['weights'] for x in r['layers']) - 1:,} of" in page
    assert "## Where it goes wrong" in page and "weight of filter 0, input channel 0, row 0, column 0: the file gives" in page


def test_yolo26n_s_weights_file_meets_the_team_s_embedding_values(tmp_path):
    """Layer 1 from the file alone: requantized, as real numbers, against the team's float values. A wrong file must not pass."""
    import x2c.compiler.maestro as M
    from x2c.compiler import hardware_files as H
    pytest.importorskip("cv2")
    g, hw = _yolo_or_skip(), _hw()
    hw["x2"]["cell_bits"] = 1
    m = M.load(M.mapping_for("yolo26n"))
    H.write(g, {"layers": m["layers"][:1]}, hw, tmp_path, 63)
    pm, cells = H.read(tmp_path, hw)
    H.write_numbers(g, tmp_path)
    steps = H.read_numbers(tmp_path)
    (e, *_), it = H.against_embeddings(g, "yolo26n", pm, cells, steps, hw)
    assert e["layer"] == 1 and e["match"] and e["equal_to_tflite"] and e["values"] == 320 * 320 * 16 and e["max_diff_in_int8_steps"] < 0.6
    cells[0] = np.roll(cells[0], 1, axis=0)                      # the first load one row too low: right bits, wrong place
    bad = H.against_embeddings(g, "yolo26n", pm, cells, steps, hw)[0][0]
    assert not bad["match"] and not bad["equal_to_tflite"] and not H.fits(bad)
    assert H.fits({**e, "match": False, "layer": 9}) and not H.fits({**e, "match": False})      # deeper: TFLite's values decide
    _the_proof_stands_alone(H, g, e, it, H.every_layer(g, *H.read(tmp_path, hw), steps, it, hw), tmp_path)


def _the_proof_stands_alone(H, g, e, it, rows, folder):
    """hardware/proof: the page, and the script that made it. It needs Python and numpy, not x2c, and one wrong cell of the file is too much."""
    import re
    import subprocess
    import sys

    from x2c.verification import weights_proof as WP
    given = {**e, "op": next(op for op in g.ops if op.index == e["op"]), "team": e["_"]}
    done = np.asarray(it.get_tensor(e["done"]))[0]
    f = WP.write(folder, g, "yolo26n", [given], it, rows, "a test", "0" * 64)[1]
    assert f["ok"] and f["every_cell"] and f["cells"] == 432 * 16 and f["exact"]["largest"] < 0.001 < f["one_wrong_cell"] / 5
    assert abs(f["chip"]["largest_in_steps"] - e["max_diff_in_int8_steps"]) < 0.01                    # the same answer as x2c's own way
    proof = folder / "proof"
    assert {p.name for p in proof.iterdir()} == {"PROOF.html", "check_weights.py", "layer1_data.npz"}
    page, script = (proof / "PROOF.html").read_text(), (proof / "check_weights.py").read_text()
    assert "Proof: the weights file gives" in page and "all 1,638,400 of them" in page and "6,912 of 6,912" in page and "432 of the file's 432" in page
    assert set(re.findall(r"^(?:import|from) (\w+)", script, re.M)) == {"json", "sys", "pathlib", "numpy"}
    z = np.load(proof / "layer1_data.npz")                       # what the chip gives, SiLU's table included = TFLite's INT8 values
    assert (z["int8_on_the_chip"] == done).all()
    step = float(z["finished_scale"])                            # and no more off than INT8 explains: the sum's rounding, sigmoid's largest value 255/256, the last rounding
    off = np.abs((done.astype(np.int64) - int(z["finished_zero"])) * step - z["team"])
    assert (off <= f["chip"]["largest"] + np.abs(z["team"]) / 256 + step / 2 + 0.001).all() and f["finished"]["largest"] == pytest.approx(off.max(), abs=1e-4)
    _the_table_has_every_step(folder / WP.TABLE.format(1), folder / H.WEIGHTS, e["_"])
    run = lambda: subprocess.run([sys.executable, str(proof / "check_weights.py")], capture_output=True, text=True)                 # noqa: E731
    good = run()
    assert good.returncode == 0 and "RIGHT: the weights file gives the team's embedding values" in good.stdout, good.stderr
    raw = bytearray((folder / H.WEIGHTS).read_bytes())
    at = 4 * (1 + 3 + 32 * 13) + 3                               # load 0, row 13, column 0: a weight's smallest bit
    raw[at] ^= 0xC0
    (folder / H.WEIGHTS).write_bytes(bytes(raw))
    bad = run()
    assert bad.returncode == 1 and "WRONG" in bad.stdout and "= 0.71 of one INT8 step" in bad.stdout      # after the rounding it would hide
    said = lambda: next(line for line in open(folder / WP.TABLE.format(1), encoding="utf-8") if line.startswith("RESULT match")).strip().split(",")[5:]      # noqa: E731
    f = WP.write(folder, g, "yolo26n", [given], it, [{**rows[0], "weights_wrong": 1}, *rows[1:]], "a test", "0" * 64)[1]            # that wrong bit is in filter 0
    assert not f["ok"] and said() == ["NO"] + ["yes"] * 15 and not H.fits({**e, "proof": f})
    f = WP.write(folder, g, "yolo26n", [{**given, "team": e["_"] + 5}], it, rows, "a test", "0" * 64)[1]
    assert not f["ok"] and said() == ["NO"] * 16 and "NOT proved" in (proof / "PROOF.html").read_text() and not H.fits({**e, "proof": f})


def _the_table_has_every_step(file, weights, team):
    """layer1_weights_vs_embedding_values.csv: every step recalculated from the table alone; its bits are the binary file's, its last rows the team's values."""
    import csv
    rows = list(csv.reader(open(file, encoding="utf-8")))
    head, filters = rows[0], [f"c{k}" for k in range(16)]
    assert head == ["step", "weight", "pixel", "y", "x", *filters] and {len(r) for r in rows} == {21} and len(rows) == 307_402 < 1_048_576         # one table, and Excel takes it
    part1, part2 = (next(n for n, r in enumerate(rows) if r[0].startswith(p)) for p in ("PART 1", "PART 2"))
    result = {r[0]: r[5:] for r in rows[1:part1]}
    assert result["RESULT match"] == ["yes"] * 16 and set(result["RESULT values compared"]) == {"102400"}
    steps = {}
    for r in rows[part1 + 1:part2]:
        steps.setdefault(r[0], []).append(r[5:])
    of = lambda step: np.array(steps[step], dtype=float)                                                                              # noqa: E731
    bits, w8, w = steps["1 bits (plus - minus)"], of("1 INT8 weight"), of("2 float weight (dequantized)")
    assert w8.shape == (27, 16) and (w8 == [[int(b[:8], 2) - int(b[11:], 2) for b in line] for line in bits]).all()
    assert np.abs(w8 * of("2 scale") - w).max() < 2e-6 and np.abs(w * of("3 pixel") - of("3 weight x pixel")).max() < 2e-5
    total = of("3 weight x pixel").sum(0) + of("3 bias")[0]
    ours, given = of("3 from weights (after SiLU)")[0], of("4 embedding value")[0]
    assert np.abs(total - of("3 added up + bias")[0]).max() < 5e-5 and np.abs(total / (1 + np.exp(-total)) - ours).max() < 5e-5 and np.abs(np.abs(ours - given) - of("4 difference")[0]).max() < 2e-6
    raw, cells, after, i = np.fromfile(weights, dtype="<u4"), {}, [], 0                                                                # the crossbar after each load, read here once more
    while len(after) < 8:
        n, k = int(raw[i] & 0xFFFFFF), int(raw[i] >> 24)
        for word in raw[i + (4 if k not in cells else 1):i + 1 + n]:
            cells.setdefault(k, np.zeros((32, 32), int))[int(word) >> 25 & 31, int(word) >> 20 & 31] = int(word) >> 31
        after.append((k, cells[k].copy()))
        i += 1 + n
    for places, line in zip(steps["1 where in the file"], bits):
        for place, b in zip(places, line):
            load, crossbar, row, first = (int(v) for v in place.replace("-", " ").split()[1::2][:4])
            assert after[load][0] == crossbar and "".join(map(str, after[load][1][row, first:first + 16])) == b[:8][::-1] + b[11:][::-1]
    every = np.array([r[3:] for r in rows[part2 + 1:]], dtype=float).reshape(-1, 3, 18)
    assert (every[:, 0, 0] * 320 + every[:, 0, 1] == np.arange(102_400)).all() and [r[0] for r in rows[part2 + 1:part2 + 4]] == ["3 from weights (after SiLU)", "4 embedding value", "4 difference"]
    assert np.abs(every[:, 1, 2:] - team.reshape(-1, 16)).max() < 1e-6 and np.abs(np.abs(every[:, 0, 2:] - every[:, 1, 2:]) - every[:, 2, 2:]).max() < 2e-6
    assert (every[:, 2, 2:].max(0) == np.array(result["RESULT largest difference"], dtype=float)).all() and every[:, 2, 2:].max() < 0.001


def test_one_wrong_bit_in_the_bitstream_is_caught_when_the_chip_boots(tmp_path):
    import os
    import shutil

    from x2c import paths
    from x2c.verification import fabric_sim as FS
    bit = paths.ROOT / "chip_build" / "x2_engine3" / "x2_engine3.bit"
    if not (os.environ.get("X2C_FABULOUS_PYTHON") and shutil.which("iverilog") and bit.is_file()):
        pytest.skip("needs the built bitstream, Icarus and FABulous")
    data = bytearray(bit.read_bytes())
    k = next(i for i in range(len(data) // 2, len(data)) if data[i] and (i - 20) % 84 >= 4)      # in a frame's data, not its header
    data[k] ^= data[k] & -data[k]
    (tmp_path / "bad.bit").write_bytes(bytes(data))
    r = FS.load_like_the_chip(tmp_path / "bad.bit", tmp_path / "boot", FS.emulation_header(bit.parent))
    assert r["configured"] and not r["ok"] and r["differ"] == 1 and "wanted 1" in r["first_wrong"][0]


def _box_graph(coarse):
    """The end of a YOLO export: CONCATENATION(anchor - lt, rb + anchor, scores), one scale for its output."""
    from types import SimpleNamespace as NS
    fine = 0.004
    tens = [NS(scale=[s], zero_point=[z], shape=sh, constant=c) for s, z, sh, c in (
        (fine, -128, (1, 2, 2), True), (fine, -128, (1, 2, 2), False), (fine, -128, (1, 2, 2), False), (fine, -128, (1, 3, 2), False),
        (coarse, -128, (1, 2, 2), False), (coarse, -128, (1, 2, 2), False), (coarse, -128, (1, 3, 2), False), (coarse, -128, (1, 7, 2), False))]
    ops = [NS(type="SUB", inputs=[0, 1], outputs=[4]), NS(type="ADD", inputs=[2, 0], outputs=[5]),
           NS(type="QUANTIZE", inputs=[3], outputs=[6]), NS(type="CONCATENATION", inputs=[4, 5, 6], outputs=[7])]
    vals = {0: [[125, 50], [125, 50]], 1: [[25, 10], [50, 10]], 2: [[50, 10], [25, 10]], 3: [[5, 0], [0, 200], [225, 0]]}
    vals = {k: (np.array([v]) - 128).astype(np.int8) for k, v in vals.items()}
    return NS(tensors=tens, ops=ops, data=lambda i: vals[i]), vals.__getitem__


def test_boxes_are_read_before_a_coarse_last_rounding():
    from x2c import media
    g, get = _box_graph(coarse=0.306)
    at = media.yolo_box_tensors(g)
    assert (at["anchor"], at["lt"], at["rb"], at["scores"]) == (0, 1, 2, 3)
    d = media.yolo_fine_detections(g, get, at, (1.0, 0, 0), frame=100)
    assert [(k["class"], k["score"], k["box"]) for k in d] == [(2, 0.9, [40.0, 30.0, 70.0, 60.0]), (1, 0.8, [16.0, 16.0, 24.0, 24.0])]
    assert media.yolo_fine_detections(g, get, at, (0.5, 10, 0), frame=100)[0]["box"] == [60.0, 60.0, 120.0, 120.0]   # letterbox undone
    assert media.yolo_box_tensors(_box_graph(coarse=0.004)[0]) is None            # a finely scaled output is used as it is


def test_yolo26n_boxes_in_the_flow_are_fine_and_equal_tflite_s(tmp_path):
    from x2c import paths
    from x2c.commands.flow import flow
    from x2c.frontend.bmsemi_models import TEAM_TFLITE
    pytest.importorskip("PIL")
    if not (paths.BMSEMI / TEAM_TFLITE["yolo26n"]).is_file():
        pytest.skip("BMsemi_Model is not cloned here")
    rep = flow("yolo26n", layers="1", x2="fast", out=tmp_path)
    o = tmp_path / "output"
    dets, ref, raw = (json.loads((o / f).read_text()) for f in ("detections.json", "tflite_detections.json", "detections_model_output.json"))
    assert rep["ok"] and rep["output"]["equal_to_tflite"] and dets == ref and dets != raw
    assert sorted(d["name"] for d in dets) == ["bus"] + ["person"] * 4
    bus = next(d for d in dets if d["name"] == "bus")["box"]
    assert np.abs(np.array(bus) - [6, 137, 634, 447]).max() < 4                  # the bus of bus.jpg, 640 x 640


def _yolo_or_skip():
    import x2c.frontend.sources as S
    from x2c import paths
    from x2c.frontend.bmsemi_models import TEAM_TFLITE
    f = paths.BMSEMI / TEAM_TFLITE["yolo26n"]
    if not f.is_file():
        pytest.skip("BMsemi_Model is not cloned here")
    return S.load(f)


def test_yolo26n_s_circuits_for_a2_and_the_judge_equals_the_kernel():
    """No Verilog for these is in x2c: the golden function that judges A2 must itself equal x2c's exact kernel."""
    import x2c.verification.tflite as T
    from x2c.compiler import efpga as F
    from x2c.verification import gap_circuits as G
    g = _yolo_or_skip()
    jobs, by_index = G.work_list(F.plan(g)), {o.index: o for o in g.ops}
    assert {k: [s["op"] for s in v] for k, v in jobs.items()} == {"matmul8": [137, 139, 141, 321, 323, 325, 400, 413], "table8": [138, 159, 195, 322, 359, 360, 389, 417, 423]}
    r = np.random.default_rng(0)
    for s in (s for s in jobs["matmul8"] if s["does"] == "MAC"):  # one row times one column, through the golden function
        op = by_index[s["op"]]
        a, b = (r.integers(-128, 128, g.tensors[i].shape).astype(np.int8) for i in op.inputs[:2])
        want = T.execute(g, op, [a, b])[0]
        assert (F.run(s, [a, b]) == want).all()
        A, B = np.swapaxes(a, -1, -2) if s["adj_x"] else a, np.swapaxes(b, -1, -2) if s["adj_y"] else b
        row, col = A[0, 1, 3], B[0, 1, :, 5]
        n = len(row) + 1
        i = {"a": np.r_[row, 0], "b": np.r_[col, 0], "za": np.full(n, s["za"]), "zb": np.full(n, s["zb"]), "en": np.r_[np.ones(n - 1, int), 0], "first": np.eye(1, n, dtype=int)[0]}
        total = G.golden_products({k: v[:, None] for k, v in i.items()})[0]["sum"][-1, 0]
        assert F.output(F.one_pass(total, 0, s["M"][0], s["e"][0]), s) == want[0, 1, 3, 5]


def test_without_a_real_model_a_missing_circuit_is_not_written(tmp_path):
    from x2c.verification import gap_circuits as G
    rows, use = G.provide(_yolo_or_skip(), tmp_path)
    assert not use and all(r["source"] is None and "only A2" in r["why"] for r in rows) and not list(tmp_path.glob("*.v"))
    assert G.for_the_slot(rows, tmp_path) is None and G.for_the_slot([], tmp_path) is None


PORTS = "input clk, input en, input first, input signed [7:0] a, input signed [7:0] b, input signed [7:0] za, input signed [7:0] zb, output reg signed [31:0] sum"
WRONG = {"matmul8": f"module matmul8({PORTS}); always @(posedge clk) if (en) sum <= first ? a * b : sum + a * b; endmodule",          # no zero points, a clock early
         "table8": "module table8(input clk, input we, input [7:0] waddr, input [7:0] wdata, input [7:0] x, output reg [7:0] y);"
                   " always @(posedge clk) y <= x; endmodule"}


def test_a_wrong_a2_circuit_is_refused_and_logged(tmp_path):
    from x2c.agents.llm import Action
    from x2c.verification import gap_circuits as G
    import shutil
    if not (shutil.which("yosys") or shutil.which("yowasp-yosys")):
        pytest.skip("needs Yosys")

    class Bad:                                                   # always submits a wrong circuit and says it is right
        def start(self, goal, tool_schemas, system_prompt=None):
            self.v = next(v for k, v in WRONG.items() if k in goal)
            return Action("tool_calls", calls=[("submit_verilog", {"verilog": self.v})])

        def send_tool_results(self, results, force_final=False):
            return Action("final", text="verified!") if force_final else Action("tool_calls", calls=[("submit_verilog", {"verilog": self.v})])
    rows, use = G.provide(_yolo_or_skip(), tmp_path / "circuits", [Bad], tmp_path / "logs")
    assert not use and all(not r["ok"] and "refused by the checker" in r["why"] for r in rows) and G.for_the_slot(rows, tmp_path / "circuits") is None
    assert not list((tmp_path / "circuits").glob("*.v")) and len(list((tmp_path / "logs" / "a2_failed").glob("*.v"))) == 2
    if shutil.which("iverilog"):                                 # the data of a refused circuit is shown too: where it goes wrong
        from x2c.verification import dataflow as DF
        g = _yolo_or_skip()
        r = np.random.default_rng(0)
        vals = {i: r.integers(-128, 128, g.tensors[i].shape).astype(np.int8) for x in rows for o in g.ops if o.index in x["ops"] for i in (*o.inputs, *o.outputs)}
        done = DF.write(rows, g, vals.__getitem__, tmp_path / "circuits")
        assert len(done) == 2 and all(d["refused"] and d["right"] < d["values"] for d in done), done
        d = tmp_path / "circuits" / "dataflow"
        page = (d / done[0]["file"]).read_text()
        assert "REFUSED" in page and "**NO**" in page and "a (in)" in page and "$var" in (d / done[0]["wave"]).read_text()
        assert "REFUSED, not used" in (d / "DATA_FLOW.md").read_text()
    for r in rows:
        log = (tmp_path / "logs" / f"a2_{r['circuit']}.jsonl").read_text()
        assert '"kind": "tool_call"' in log and "module" in log and r["tries"][0]["last_mismatches"]


def test_products_that_are_nearly_right_are_refused():
    """Each is wrong in one way only; the judge on a real operation's numbers, and A4's cycles, must see it."""
    import shutil
    from x2c.agents import circuit_team as CT
    from x2c.verification import gap_circuits as G
    if not shutil.which("iverilog"):
        pytest.skip("needs Icarus Verilog")
    stages = "reg signed [{w}:0] p; reg e, f; always @(posedge clk) begin e <= en; f <= first; p <= {p}; if ({when}) sum <= {add}; end"
    whole = dict(w=17, p="{1'b0, 1'b0}", when="e", add="(f ? 0 : sum) + p")          # the product itself is A2's work: not written here
    P, bad, tried = G.run_products(f"module matmul8({PORTS}); {stages.format(**whole)} endmodule", 20, -128)
    assert (P == 0).all() and bad > 0 and tried == 4096                               # a product that is always 0
    early = [{"en": 1, "first": 1, "a": 5, "b": 7, "za": 0, "zb": 0}, {"en": 1, "first": 0, "a": 1, "b": 1, "za": 0, "zb": 0}, {"en": 0, "first": 0, "a": 9, "b": 9, "za": 0, "zb": 0}]
    n, broke = CT.attack("matmul8", WRONG["matmul8"], early)
    assert n == 3 and broke[0]["cycle"] == 1 and (broke[0]["expected"], broke[0]["got"]) == (35, 36)      # the sum came one clock early
    for cycles in ([{"en": 1}], [{**early[0], "a": 128}], [{**early[0], "en": 2}]):
        with pytest.raises(ValueError):
            CT.attack("matmul8", WRONG["matmul8"], cycles)


def test_a_real_agent_is_called_once_per_model_and_mapping_then_its_work_is_reused(tmp_path, monkeypatch):
    """A new model without a mapping file: A1 and A4 work in the first run; the second run calls no model."""
    import x2c.commands.flow as F
    from x2c.agents import circuit_team as CT
    from x2c.agents import mapping_tests as MT
    from x2c.compiler import mapping_writer as MW
    asked = []

    def fake(name, agent, model=None):                           # "real" models, without a network
        asked.append(agent)
        return {"A1": MW.MockMappingWriterLLM, "A4": MT.MockMappingTestLLM}[agent]() if agent != "A2" else None
    monkeypatch.setattr(F, "make_llm", fake)
    monkeypatch.setattr(CT, "real_crew", lambda model=None: None)      # the design team has tests of its own (MNIST's softmax needs matmul8)
    one = F.flow(str(MNIST), llm="openrouter", out=tmp_path / "1")
    assert one["ok"] and asked == ["A1", "A4"] and one["agents"]["A1"]["used"] and one["agents"]["A4"]["used"]
    assert (tmp_path / "1" / "agent_store" / "a4").is_dir() and (tmp_path / "1" / "agent_store" / "a1").is_dir()
    asked.clear()
    two = F.flow(str(MNIST), llm="openrouter", out=tmp_path / "2")
    assert two["ok"] and asked == [] and not any(a["used"] for a in two["agents"].values())
    assert "earlier run" in two["agents"]["A1"]["why"] and two["a4"]["planted_bugs_caught"] == one["a4"]["planted_bugs_caught"]


def test_a_stand_in_s_work_is_never_stored(tmp_path):
    from x2c.agents import store
    from x2c.commands.flow import flow
    assert flow(str(MNIST), llm="mock", out=tmp_path)["ok"] and not store.root().joinpath("a4").exists()


def test_an_operation_code_cannot_judge_is_no_work_for_a2():
    """op_mix has an ELU that x2c has no exact kernel for: A2 must not be asked (and paid) for it again and again."""
    import x2c.frontend.sources as S
    from x2c.compiler import efpga as F
    from x2c.verification import gap_circuits as G
    g = S.load(FIXTURES / "tflite" / "op_mix.tflite")
    elu = next(o for o in g.ops if o.type == "ELU")
    jobs = G.work_list(F.plan(g))
    assert elu.index not in [s["op"] for v in jobs.values() for s in v] and len(jobs["table8"]) >= 2


def test_a_reserved_word_is_told_to_a2_not_found_later():
    """Run 3: nemotron named its memory `table` (reserved); Yosys took it, Icarus did not, and A2 was never told why."""
    import shutil
    from x2c.verification.rtl import icarus_errors
    if not shutil.which("iverilog"):
        pytest.skip("needs Icarus Verilog")
    good = "module t(input clk, input [1:0] x, output reg [7:0] y); reg [7:0] mem [0:3]; always @(posedge clk) y <= mem[x]; endmodule"
    assert icarus_errors(good) == [] and "reserved word" in icarus_errors(good.replace("mem", "table"))[0]


def test_a2_s_stored_circuits_are_right_for_yolo26n(tmp_path, monkeypatch):
    """The circuits in agent_store/a2 are A2's (table8: run 3, matmul8: run 4 of "3 · Run a model"): every input of YOLO26n's own operations."""
    import shutil
    from x2c import paths
    from x2c.verification import gap_circuits as G
    if not shutil.which("iverilog"):
        pytest.skip("needs Icarus Verilog")
    monkeypatch.setenv("X2C_AGENT_STORE", str(paths.ROOT / "agent_store"))
    rows, use = G.provide(_yolo_or_skip(), tmp_path)
    assert [r["circuit"] for r in rows] == ["matmul8", "table8"]
    beside = {423, 139, 323, 400, 413}                            # an index, softmax and top-k: checked here, computed on the simulated chip, not in the chain
    for r in rows:
        assert r["ok"] and not r["tries"] and {i for i in r["ops"] if i not in use} <= beside, r


class _Says:
    """A scripted agent: makes these tool calls, then gives this answer."""
    def __init__(self, calls, answer):
        self.calls, self.answer = list(calls), answer

    def start(self, goal, tool_schemas, system_prompt=None):
        from x2c.agents.llm import Action
        self.goal = goal
        return Action("tool_calls", calls=[self.calls.pop(0)])

    def send_tool_results(self, results, force_final=False):
        from x2c.agents.llm import Action
        return Action("tool_calls", calls=[self.calls.pop(0)]) if self.calls and not force_final else Action("final", text=self.answer)


def _table_job():
    import shutil

    from x2c import paths
    from x2c.compiler import efpga as F
    from x2c.verification import gap_circuits as G
    if not (shutil.which("iverilog") and shutil.which("yosys")):
        pytest.skip("needs Yosys and Icarus")
    g = _yolo_or_skip()
    f = paths.ROOT / "agent_store" / "a2" / "table8.v"              # the committed one; the tests' own store is empty
    if not f.is_file():
        pytest.skip("A2's table8 is not in agent_store")
    text = f.read_text(encoding="utf-8")
    fat = text.replace("endmodule", "  (* keep *) reg [63:0] unused; always @(posedge clk) unused <= {unused[55:0], x ^ wdata};\nendmodule")
    return g, G.work_list(F.plan(g))["table8"], text, fat


def _crew(designs, attack, seen):
    from x2c.agents import circuit_team as CT
    left = {k: list(v) for k, v in designs.items()}

    def designer(name):
        def make(usd):
            a = _Says([("get_spec", {}), ("submit_verilog", {"verilog": left[name].pop(0)})], "done")
            seen.append(a)
            return a
        return name, make
    return {**CT.stand_ins("table8", ""), "A2": [designer(k) for k in designs],
            "A1": lambda usd: _Says([("chip_room", {})], '{"max_cells": 100, "max_pins": 36, "approach": "one memory"}'),
            "A3": lambda usd: _Says([("read_result", {})], '{"cause": "64 registers nobody reads", "advice": ["remove them"]}'),
            "A4": lambda usd: _Says([("read_circuit", {}), ("try_inputs", {"inputs": attack})], '{"broken": false, "summary": "tried"}')}


def test_the_design_team_keeps_the_smallest_right_circuit(tmp_path, monkeypatch):
    """A bloated stored circuit; one designer hands in a wrong version, the other a leaner one with A3's advice in its task."""
    from x2c.agents import circuit_team as CT
    g, ops, text, fat = _table_job()
    size = lambda b, v, w: {"cells": 200 if "unused" in v else 59, "ram": 16, "multipliers": 0, "pins": 34, "mhz": None}   # noqa: E731
    if not __import__("os").environ.get("X2C_TEAM_REAL_BUILD"):
        monkeypatch.setattr(CT, "measure", size)
    wrong, seen = text.replace("mem[x]", "x"), []
    cyc = [{"we": 1, "waddr": 5, "wdata": 9, "x": 5}, {"we": 0, "waddr": 0, "wdata": 0, "x": 5}]
    r = CT.design("table8", g, ops, _crew({"one": [wrong] * 2, "two": [text] * 2}, cyc, seen), tmp_path, stored=fat)
    assert r["ok"] and r["best"] != "v0_stored" and r["improved_stored"] and r["verilog"] == text and r["in_budget"]
    assert r["judge"]["size"]["cells"] < r["versions"][0]["judge"]["size"]["cells"]
    assert "remove them" in seen[0].goal and "64 registers" in seen[0].goal and "at most 100 logic cells" in seen[0].goal
    assert any("refused by the checker" in t["did"] for t in r["talk"]) and {t["agent"] for t in r["talk"]} == {"A1", "A2", "A3", "A4"}
    page = (tmp_path / "TEAM.md").read_text()
    assert "**(best)**" in page and "none broke it" in page and json.loads((tmp_path / "team.json").read_text())["best"] == r["best"]


def test_the_agents_page_counts_work_in_the_design_team():
    """Run 4 said "not used" for A1, A3 and A4, although they planned, explained and attacked in the design team."""
    from x2c.agents import circuit_team as CT
    from x2c.agents import flow_page as AP
    talk = [{"agent": a, "model": m, "did": "x", "cost_usd": 0.01, "log": f"r1_{a.lower()}.jsonl"} for a, m in (("A1", "gpt"), ("A2", "nemotron"), ("A4", "gpt"), ("A4", "gpt"))]
    who = {k: AP.unused("nothing to do") for k in ("A1", "A3", "A4", "fix")}
    who["A2"] = CT.agents_page_entry([{"circuit": "matmul8", "team": {"talk": talk}}], "right")
    for k in ("A1", "A3", "A4"):
        AP.in_the_team(who[k], [t for t in talk if t["agent"] == k])
    rows = {r.split(" | ")[0].strip("| "): r for r in AP.page(who, "openrouter").splitlines() if r.startswith("| ")}
    assert "USED in the design team, 2 turn(s): `r1_a4.jsonl`. Its own job was not needed: nothing to do | gpt |" in rows["A4"] and "USED in the design team, 1 turn(s)" in rows["A1"]
    assert "not used: nothing to do" in rows["A3"] and "not used" in rows["fix"]
    assert "USED      in the design team, 1 turn(s)" in AP.line("A1", who["A1"]) and "NOT USED" in AP.line("A3", who["A3"])
    assert "4 turn(s) of the design team; cost $0.0400" in AP.line("A2", who["A2"]) and "design `matmul8`" in AP.page(who, "openrouter")


def test_the_design_team_through_the_real_client(tmp_path, monkeypatch):
    """The paid run's own agents (real_crew: OpenAI's Agents SDK, each agent its model, a money limit) against an offline stand-in for
    OpenRouter: an answer without the tool is sent back, a wrong version gets another try, wrong inputs are refused, the cost is counted."""
    pytest.importorskip("agents")
    import x2c.agents.llm as h
    from tests.helpers import FakeModel, calls_so_far, texts_so_far
    from x2c.agents import circuit_team as CT
    g, ops, text, _ = _table_job()
    monkeypatch.setattr(CT, "measure", lambda b, v, w: {"cells": 59, "ram": 16, "multipliers": 0, "pins": 34, "mhz": None})
    cyc = [{"we": 1, "waddr": 5, "wdata": 9, "x": 5}, {"we": 0, "waddr": 0, "wdata": "0x0", "x": 5}]
    says = {"chip_room": [("tool", "chip_room", {}), ("text", 'My plan: {"max_cells": 90, "max_pins": 36, "approach": "one memory"}')],
            "get_spec": [("tool", "get_spec", {}), ("tool", "test_verilog", {"verilog": text.replace("mem[x]", "x")}),
                         ("tool", "submit_verilog", {"verilog": text.replace("mem[x]", "x")}), ("tool", "submit_verilog", {"verilog": text}), ("text", "It passed.")],
            "read_result": [("tool", "read_result", {}), ("text", '{"cause": "the memory", "advice": ["keep it"]}')],
            "read_circuit": [("tool", "read_circuit", {}), ("tool", "try_inputs", {"inputs": [{"we": 1}]}), ("tool", "try_inputs", {"inputs": cyc}),
                             ("text", '{"broken": false, "summary": "same address"}')]}

    def script(messages, req):
        tools = {t["function"]["name"] for t in req["tools"]}
        mine, done = next(v for k, v in says.items() if k in tools), calls_so_far(messages)
        return ("text", "About 90 cells.") if "chip_room" in tools and not done and not texts_so_far(messages) else mine[len(done)]
    monkeypatch.setenv("OPENROUTER_API_KEY", "offline")
    a2 = (h.AGENT_MODELS["A2"], h.AGENT_FALLBACKS["A2"][0])
    with FakeModel(script, prices={m: (100.0, 100.0) for m in a2}) as fm:
        monkeypatch.setattr(h, "OPENROUTER_URL", fm.url)
        r = CT.design("table8", g, ops, CT.real_crew(), tmp_path, rounds=1)
        asked = {q["model"] for q in fm.requests}
    assert r["ok"] and r["verilog"] == text and r["best"] == "v1_r1_a2_1" and r["by"] == a2[0] and r["plan"]["max_cells"] == 90 and r["plan"]["by"] == "A1"
    assert asked == {*a2, *(h.AGENT_MODELS[k] for k in ("A1", "A4"))} and not any(t["error"] for t in r["talk"]) and r["cost_usd"] > 0
    assert [(t["agent"], t["model"]) for t in r["talk"]] == [("A1", h.AGENT_MODELS["A1"]), ("A2", a2[0]), ("A4", h.AGENT_MODELS["A4"]), ("A2", a2[1])]
    assert r["attack_inputs"] == 2 and "submissions" in r["talk"][1] and r["talk"][1]["submissions"] == 2


def test_an_input_that_a4_finds_rejects_a_version_the_checker_passed(tmp_path, monkeypatch):
    """The checkers are made blind here; a circuit wrong only at address 77 must fall to A4's input, and never be delivered."""
    from x2c.agents import circuit_team as CT
    from x2c.agents import rtl_agent as RA
    from x2c.verification import gap_circuits as G
    g, ops, text, fat = _table_job()
    monkeypatch.setattr(CT, "measure", lambda b, v, w: {"cells": 59 if "77" in v else 200, "ram": 16, "multipliers": 0, "pins": 34, "mhz": None})
    monkeypatch.setattr(RA, "check", lambda op, v: {"status": "pass", "vectors": 1})
    monkeypatch.setattr(G, "_judge", lambda *a: ([{"op": 1, "ok": True, "inputs_tested": 256}], {}))
    monkeypatch.setattr("x2c.verification.rtl.check_bench", lambda *a, **k: {"status": "pass", "vectors": 1})
    bad = text.replace("mem[x]", "(x == 8'd77) ? 8'd0 : mem[x]")
    cyc = [{"we": 1, "waddr": 77, "wdata": 9, "x": 1}, {"we": 0, "waddr": 0, "wdata": 0, "x": 77}]
    r = CT.design("table8", g, ops, _crew({"one": [bad] * 2}, cyc, []), tmp_path, stored=fat, rounds=2)
    assert r["best"] == "v0_stored" and not r["improved_stored"]
    v = r["versions"][1]
    assert not v["judge"]["right"] and "A4 found" in v["judge"]["wrong"][0] and v["attack"]["broken"][0]["expected"] == 9
    alone = CT.design("table8", g, ops, _crew({"one": [bad] * 2}, cyc, []), tmp_path / "new", rounds=2)
    assert not alone["ok"] and alone["verilog"] is None and "no version is right" in (tmp_path / "new" / "TEAM.md").read_text()


def test_a_stored_circuit_that_does_not_do_stays_out_and_is_work_again(tmp_path, monkeypatch):
    """matmul8 at 12 MHz (the clock is 14), too big to build, or wrong for this model: not in the bitstream, and the next run with real
    models gives it to the team again."""
    from x2c.agents import circuit_team as CT
    from x2c.agents import store
    from x2c.verification import gap_circuits as G
    fast, slow, none = ({"judge": {"right": True, "size": {"cells": c, "mhz": mhz}}} for c, mhz in ((200, 14.5), (150, 12.0), (9, None)))
    assert CT.better(fast, slow) and not CT.better(slow, fast) and CT.better(none, fast)
    calls = []
    monkeypatch.setattr(CT, "design", lambda block, g, ops, crew, folder, stored, **k: calls.append((block, bool(stored))) or
                        {"verilog": None, "stopped_because": "this test", "best": None, "by": None, "judge": None, "cost_usd": 0, "versions": []})
    right = {"matmul8": True, "table8": True}
    monkeypatch.setattr(G, "_judge", lambda block, text, g, steps: ([{"op": s["op"], "ok": right[block], "why": "wrong here"} for s in steps], {s["op"]: None for s in steps}))
    g, path = _yolo_or_skip(), tmp_path / "circuits"
    for name, mhz in (("matmul8", 12.0), ("table8", None)):
        store.save("a2", f"{name}.v", f"module {name}; endmodule")
        store.save("a2", f"{name}.json", {"size": {"cells": 1, "mhz": mhz}})
    rows, _ = G.provide(g, path, log_path=tmp_path, crew=lambda block, stored: {"A2": []})
    assert calls == [("matmul8", True)] and G.for_the_slot(rows, path) is None                      # the fast enough one is not touched
    rows, _ = G.provide(g, path)                                                                    # no real models: reused, and said
    assert "12.0 MHz" in next(r for r in rows if r["circuit"] == "matmul8")["unfit"] and G.for_the_slot(rows, path) is None
    team = lambda: calls.clear() or G.provide(g, path, log_path=tmp_path, crew=lambda block, stored: {"A2": []})[0]                    # noqa: E731
    store.save("a2", "matmul8.json", {"size": {"error": "the chip build failed: 2300 of 2160 logic cells"}})
    assert G.for_the_slot(team(), path) is None and calls == [("matmul8", True)]
    store.save("a2", "matmul8.json", {"size": {"cells": 1, "mhz": 14.5}})
    assert G.for_the_slot(team(), path) == path / "matmul8.v" and not calls
    right["matmul8"] = False                                                                        # a model with other numbers finds a bug
    assert G.for_the_slot(team(), path) is None and calls == [("matmul8", True)]


def test_the_team_survives_dead_agents_and_stops_at_its_money(tmp_path, monkeypatch):
    from x2c.agents import circuit_team as CT
    g, ops, text, fat = _table_job()
    monkeypatch.setattr(CT, "measure", lambda b, v, w: {"cells": 59, "ram": 16, "multipliers": 0, "pins": 34, "mhz": None})


    class Dead:
        def start(self, *a, **k):
            raise RuntimeError("the provider is down")
    crew = {"A1": lambda u: Dead(), "A2": [("x", lambda u: Dead())], "A3": lambda u: Dead(), "A4": lambda u: Dead()}
    r = CT.design("table8", g, ops, crew, tmp_path, stored=text)
    assert r["best"] == "v0_stored" and r["plan"]["max_cells"] == 59 and all(t["error"] for t in r["talk"])
    r = CT.design("table8", g, ops, crew, tmp_path / "b", stored=text, max_usd=0.0)
    assert r["ok"] and "cost limit" in r["stopped_because"] and not any(t["agent"] == "A2" for t in r["talk"])
