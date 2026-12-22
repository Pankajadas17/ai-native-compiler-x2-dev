"""x2c flow: a model + its mapping file on the X2 crossbars, chained to the output; A1 writes a mapping file when there is
none, A4 tests the file's risky spots, A3 names a failure. Small fixture models (tests/fixtures.zip), no network."""
import copy
import json

import numpy as np
import pytest

from tests.helpers import FIXTURES

pytest.importorskip("ai_edge_litert")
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
    assert names == ["inputs", "mapping", "check", "reference", "a4-tests", "chain", "output"]
    assert (logs / "run_log.txt").read_text().count("PASS") == 7 and len(list((logs / "steps").glob("*.json"))) == 7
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


@pytest.mark.parametrize("model", [MNIST, MOBILENET])
def test_the_crossbar_program_file_alone_reproduces_every_layer(model, tmp_path):
    """2_crossbar_program.bin read back from disk: its cells give TFLite's values in every layer (1-bit cells)."""
    import x2c.compiler.maestro as M
    import x2c.frontend.sources as S
    import x2c.verification.tflite as T
    from x2c.compiler import hardware_files as H
    from x2c.compiler import mapping_writer as MW
    g, hw = S.load(model), _hw()
    m = M.parse(MW.write(g, "net", hw)["text"])
    it = T.interpreter(str(model))
    T.run_model(it, T.model_input(it, seed=3))
    r = H.make(g, m, "net", it, hw, tmp_path / "hardware", tmp_path / "logs")
    assert all(x["differ"] == 0 for x in r["layers"]) and len(r["layers"]) == len(m["layers"])
    assert r["program"]["cell_bits"] == 1 and "2_crossbar_program.bin" in (tmp_path / "hardware" / "README.md").read_text()
    if "error" in r["bitstream"]:                               # no chip tools here: said plainly, never a pass
        assert not r["ok"] and not (tmp_path / "hardware" / "1_efpga_bitstream.bit").exists()
    else:
        assert r["ok"] and (tmp_path / "hardware" / "1_efpga_bitstream.bit").stat().st_size == r["bitstream"]["bytes"]
        assert r["replay"]["reads_equal"] == r["replay"]["reads"] > 0


def test_a_damaged_program_file_is_caught(tmp_path):
    import x2c.compiler.maestro as M
    import x2c.frontend.sources as S
    from x2c.compiler import hardware_files as H
    from x2c.compiler import mapping_writer as MW
    g, hw = S.load(MNIST), _hw()
    H.write(g, M.parse(MW.write(g, "net", hw)["text"]), {**hw, "x2": {**hw["x2"], "cell_bits": 1}}, tmp_path, 63)
    f = tmp_path / H.PROGRAM
    good = H.read(tmp_path, hw)[1]
    data = bytearray(f.read_bytes())
    data[0] ^= 3                                                # the first cell write: RESET <-> SET
    f.write_bytes(bytes(data))
    assert (H.read(tmp_path, hw)[1][0] != good[0]).any()
    f.write_bytes(bytes(data[:-4]))
    with pytest.raises(ValueError, match="cut or damaged"):
        H.read(tmp_path, hw)
