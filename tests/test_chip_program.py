"""The chip program (compiler/chip_program.py, x2c package): the exact bytes a host sends to the X2 engine.
The bytes are run on a Python model of the engine and two X2 blocks; every READ must equal the packer's model and the
host's rebuild must equal NumPy. With Icarus and the chip repo, one layer is also replayed on the engine RTL."""
import copy
import shutil

import numpy as np
import pytest

from x2c.chip.x2_golden import X2Config
from x2c.compiler import chip_program as cp
from x2c.compiler import chip_x2
from x2c.compiler import x2_pack as xp
from x2c.compiler.partition import load_hardware


@pytest.fixture(scope="module")
def hw1():
    hw = copy.deepcopy(load_hardware())
    hw["x2"]["cell_bits"] = 1
    return hw


def layer(hw, a, positions, seed):
    rng = np.random.default_rng(seed)
    W = rng.integers(-128, 128, (a["K"], a["C"] // a["groups"], a["R"], a["S"]))
    pkg = xp.pack_layer("t", a, W, hw)
    g, taps, _ = chip_x2.layer_shape(a)
    return pkg, W, rng.integers(0, 256, (positions, g, taps))


SHAPES = [{"K": 4, "C": 8, "R": 3, "S": 3, "groups": 1},          # row folds over 6 tiles
          {"K": 8, "C": 8, "R": 3, "S": 3, "groups": 8},          # depthwise
          {"K": 10, "C": 40, "R": 1, "S": 1, "groups": 1}]        # pointwise, 2 accumulators per tile


def test_command_word_round_trip():
    for args in [(0, 0, 0, 0, False, False), (3, 31, 31, 255, True, True), (2, 5, 17, 128, True, False)]:
        assert cp.decode_word(cp.cmd_word(*args)) == args
    with pytest.raises(ValueError):
        cp.cmd_word(2, 32, 0, 0)
    ops = [cp.op_cmd(1, 1, cp.cmd_word(2, 3, 4, 5, True)), cp.op_clear(1), cp.op_read(0, 7), cp.op_end()]
    assert cp.from_bytes(cp.to_bytes(ops)) == ops
    assert [cp.decode_op(v)["op"] for v in ops] == ["CMD", "CLEAR", "READ", "END"]
    assert cp.decode_op(ops[0])["block"] == 1 and cp.decode_op(ops[0])["slice"] == 1
    assert cp.to_bytes([cp.op_end()]) == b"\x00\x00\x00\xf0"                       # little-endian, END = 0xF


@pytest.mark.parametrize("a", SHAPES)
def test_the_bytes_compute_the_layer_exactly(hw1, a):
    pkg, W, X = layer(hw1, a, 5, 3)
    prog = cp.layer_program(pkg, X)
    got = cp.execute(cp.from_bytes(cp.to_bytes(prog.ops)), hw1, X2Config(tdc_time_out=63))
    assert got == cp.expected(pkg, X, prog)
    assert np.array_equal(cp.rebuild(pkg, X, prog, got), xp.reference(W, X, a))
    assert prog.ops[-1] == cp.op_end() and prog.counts["reads"] == len(prog.reads)
    assert set(prog.tile_blocks) == ({0, 1} if pkg.tiles > 1 else {0})          # tiles alternate over both X2 blocks


def test_each_block_keeps_its_own_order(hw1):
    """The merge only interleaves the two blocks: per block, the ops are exactly the single-queue order."""
    pkg, _, X = layer(hw1, SHAPES[0], 3, 4)
    prog = cp.layer_program(pkg, X)
    q, _, _ = cp._queues(pkg, X, lambda ti: ti % 2)
    for b in (0, 1):
        mine = [v for v in prog.ops[:-1] if (v >> 27) & 1 == b]
        assert mine == [op for op, _ in q[b]]


def test_a_wrong_byte_is_caught(hw1):
    pkg, _, X = layer(hw1, SHAPES[2], 3, 5)
    prog = cp.layer_program(pkg, X)
    exp = cp.expected(pkg, X, prog)
    i = next(i for i, v in enumerate(prog.ops) if cp.decode_op(v)["op"] == "CMD"
             and cp.decode_word(cp.decode_op(v)["word"])[0] == xp.MODE_COMPUTE)
    bad = list(prog.ops)
    bad[i] ^= 1 << 12                                                               # one pwm bit of one beat
    assert cp.execute(bad, hw1, X2Config(tdc_time_out=63)) != exp


def test_four_bit_cells_have_no_byte_program():
    pkg, _, X = layer(load_hardware(), SHAPES[2], 2, 6)
    with pytest.raises(ValueError, match="not a chip command"):
        cp.layer_program(pkg, X)


def test_the_engine_x2_settings_are_its_verilog_defaults():
    from x2c.commands.package import engine_x2_config
    c = engine_x2_config()
    assert (c.target_set1, c.target_reset2, c.tdc_time_out, c.tdc_dead_time) == (0x6472, 0x462B, 63, 2)


def test_package_writes_a_manifest_and_one_file_per_layer(tmp_path, hw1):
    from x2c.commands import package as P
    from x2c.compiler import int8_net as N
    w = np.stack([np.eye(5, dtype=np.int64), np.ones((5, 5), dtype=np.int64)])
    net = N.build_mnist("tiny", w[0], w[1], H=6, W=6)
    x = np.random.default_rng(1).integers(0, 2, size=net.input_shape)
    m = P.package(net, x, N.golden(net, x), tmp_path, say=lambda s: None)
    assert m["ok"] and len(m["layers"]) == 1
    row = m["layers"][0]
    assert (tmp_path / row["file"]).stat().st_size == row["counts"]["bytes"]
    chk = np.load(tmp_path / "check.npz")
    assert len(chk["edge__expected_reads"]) == row["counts"]["reads"]
    assert (tmp_path / "manifest.json").is_file()


def test_rtl_replay_of_one_layer(tmp_path, hw1):
    if not (shutil.which("iverilog") and shutil.which("vvp")):
        pytest.skip("Icarus not on PATH (Ubuntu terminal)")
    from x2c.commands import package as P
    try:
        rp = P.Replay(tmp_path, P.engine_x2_config())
    except (SystemExit, FileNotFoundError) as e:
        pytest.skip(f"chip repo / Icarus: {e}")
    pkg, _, X = layer(hw1, SHAPES[2], 2, 7)
    prog = cp.layer_program(pkg, X)
    vals, cycles, bad = rp.run("t", prog.ops)
    assert bad is None and cycles and vals == cp.expected(pkg, X, prog)
