"""The combined design x2_engine2_ops (engine + requant + ReLU + add, 36 pins) as a Yosys gate netlist, simulated with
a stand-in for the engine (tests/fixtures/engine_ops/stub_engine.v: accumulator n holds n * 123457 - 600000), so the
operator path, the byte sequencer, the residual and raw reads are checked without the X2 or the chip tools."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from x2c.verification.netsim import LOWER, Netlist

ROOT = Path(__file__).resolve().parents[1]
FILES = [ROOT / "hardware/designs/x2_engine2_ops.v", ROOT / "tests/fixtures/engine_ops/stub_engine.v",
         ROOT / "hardware/operators/requant_i32_i8.v", ROOT / "hardware/operators/relu8.v",
         ROOT / "hardware/operators/add8_sat.v"]


@pytest.fixture(scope="module")
def net(tmp_path_factory):
    from x2c.verification.rtl_check import _yosys
    try:
        exe = _yosys()
    except RuntimeError:
        pytest.skip("Yosys not found (uv run --with yowasp-yosys pytest)")
    d = tmp_path_factory.mktemp("ops")
    for f in FILES:
        shutil.copy(f, d / f.name)                      # yowasp-yosys reads files below its working folder
    names = " ".join(f.name for f in FILES)
    subprocess.run([exe, "-q", "-p", f"read_verilog {names}; hierarchy -top x2_engine2_ops; {LOWER}; write_json n.json"],
                   cwd=d, check=True, capture_output=True, text=True)
    return Netlist(json.loads((d / "n.json").read_text()), "x2_engine2_ops")


def word(n):
    return int(n) * 123457 - 600000


def rq(a):
    return int(np.clip((a * 19 + 512) >> 10, -128, 127))


def test_operator_reads_residual_and_raw_reads(net):
    rng = np.random.default_rng(1)
    L, T = 300, 22
    A, B, mA, mB, raw = (rng.integers(0, 16, L), rng.integers(0, 16, L), rng.integers(0, 2, L),
                         rng.integers(0, 4, L), rng.integers(0, 4, L))
    ins = {k: np.zeros((T, L), np.int64) for k in ("rst", "cmd_data", "cmd_hi", "cmd_strobe", "acc_clear",
                                                   "acc_sel", "byte_sel", "op_sel")}
    ins["rst"][0] = 1
    for t in range(1, 9):                               # read A in op mode, held 8 clocks (it becomes the residual)
        ins["acc_sel"][t], ins["byte_sel"][t], ins["op_sel"][t] = A, mA, 1
    ins["acc_sel"][9] = A                               # op_sel low: the residual is latched
    for t in range(10, 17):                             # read B (7 clocks)
        ins["acc_sel"][t], ins["byte_sel"][t], ins["op_sel"][t] = B, mB, 1
    for t in range(17, 20):                             # raw reads of B (acc_sel unchanged)
        ins["acc_sel"][t], ins["byte_sel"][t] = B, raw
    for t in range(20, 22):                             # raw reads of A: a new acc_sel shows one clock later
        ins["acc_sel"][t], ins["byte_sel"][t] = A, raw
    out = net.run(ins, T, L)["acc_byte"]
    s8 = lambda v: ((int(v) + 128) % 256) - 128
    for i in range(L):
        ra = rq(word(A[i])); ra = max(0, ra) if mA[i] & 1 else ra
        rb = rq(word(B[i])); rb = max(0, rb) if mB[i] & 1 else rb
        rb = int(np.clip(rb + ra, -128, 127)) if mB[i] & 2 else rb
        assert (s8(out[7, i]), s8(out[8, i]), s8(out[16, i])) == (ra, ra, rb), i
        assert int(out[18, i]) == (word(B[i]) >> (8 * int(raw[i]))) & 0xFF
        assert int(out[21, i]) == (word(A[i]) >> (8 * int(raw[i]))) & 0xFF
    assert not out[1:7].any() and not out[10:16].any()   # 0 until the 4 bytes are in (sel_r, raw_r, word, requant)


def test_the_combined_design_has_36_pins():
    from x2c.chip import fabric_budget as fb
    assert sum(p["width"] for p in fb.ops_ports()) == 36


def test_the_version_without_adder_reads_requant_and_relu(tmp_path):
    from x2c.verification.rtl_check import _yosys
    try:
        exe = _yosys()
    except RuntimeError:
        pytest.skip("Yosys not found (uv run --with yowasp-yosys pytest)")
    files = [ROOT / "hardware/designs/x2_engine2_rqrelu.v", *FILES[1:4]]
    for f in files:
        shutil.copy(f, tmp_path / f.name)
    subprocess.run([exe, "-q", "-p", f"read_verilog {' '.join(f.name for f in files)}; hierarchy -top x2_engine2_rqrelu; "
                    f"{LOWER}; write_json n.json"], cwd=tmp_path, check=True, capture_output=True, text=True)
    net = Netlist(json.loads((tmp_path / "n.json").read_text()), "x2_engine2_rqrelu")
    rng = np.random.default_rng(2)
    L, T = 200, 11
    A, m, raw = rng.integers(0, 16, L), rng.integers(0, 2, L), rng.integers(0, 4, L)
    ins = {k: np.zeros((T, L), np.int64) for k in ("rst", "cmd_data", "cmd_hi", "cmd_strobe", "acc_clear",
                                                   "acc_sel", "byte_sel", "op_sel")}
    ins["rst"][0] = 1
    for t in range(1, 8):
        ins["acc_sel"][t], ins["byte_sel"][t], ins["op_sel"][t] = A, m, 1
    for t in range(8, 11):
        ins["acc_sel"][t], ins["byte_sel"][t] = A, raw
    out = net.run(ins, T, L)["acc_byte"]
    s8 = lambda v: ((int(v) + 128) % 256) - 128
    for i in range(L):
        r = rq(word(A[i]))
        assert s8(out[7, i]) == (max(0, r) if m[i] else r)
        assert int(out[9, i]) == (word(A[i]) >> (8 * int(raw[i]))) & 0xFF
    assert not out[1:7].any()
