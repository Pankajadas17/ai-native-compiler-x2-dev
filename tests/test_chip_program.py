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
          {"K": 10, "C": 40, "R": 1, "S": 1, "groups": 1},        # pointwise, 2 accumulators per tile
          {"K": 8, "C": 8, "R": 3, "S": 1, "groups": 2}]          # 2 groups of 4 outputs each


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


# ---------------------------------------------------------------- exact bit layout and limits (mutation testing)
def test_each_field_sits_at_its_documented_bits():
    assert [cp.cmd_word(1, 0, 0, 0), cp.cmd_word(0, 1, 0, 0), cp.cmd_word(0, 0, 1, 0), cp.cmd_word(0, 0, 0, 1),
            cp.cmd_word(0, 0, 0, 0, last=True), cp.cmd_word(0, 0, 0, 0, all_cols=True)] == \
        [1, 1 << 2, 1 << 7, 1 << 12, 1 << 20, 1 << 21]
    assert cp.cmd_word(3, 31, 31, 255, True, True) == (1 << 22) - 1
    assert cp.op_cmd(1, 0, 0) == 0x18000000 and cp.op_cmd(0, 1, 5) == 0x14000005 and cp.op_cmd(3, 2, 0) == 0x18000000
    assert cp.op_clear(1) == 0x28000000 and cp.op_clear(2) == 0x20000000
    assert cp.op_read(1, 7) == 0x3F000000 and cp.op_read(0, 0) == 0x30000000
    assert cp.op_end() == 0xF0000000
    assert cp.decode_op(0x3D000000) == {"op": "READ", "bank": 1, "acc": 5}
    assert cp.decode_op(0x28000000) == {"op": "CLEAR", "bank": 1}
    assert cp.decode_op(0x14000005) == {"op": "CMD", "block": 0, "slice": 1, "word": 5}
    assert cp.decode_word(0x3FFFFF) == (3, 31, 31, 255, True, True)


@pytest.mark.parametrize("bad", [(4, 0, 0, 0), (-1, 0, 0, 0), (0, 32, 0, 0), (0, -1, 0, 0), (0, 0, 32, 0),
                                 (0, 0, -1, 0), (0, 0, 0, 256), (0, 0, 0, -1)])
def test_command_fields_out_of_range_are_refused(bad):
    with pytest.raises(ValueError, match="out of range"):
        cp.cmd_word(*bad)


def test_the_limits_themselves_are_allowed_and_accumulators_are_0_to_7():
    assert cp.cmd_word(3, 0, 0, 0) == 3 and cp.cmd_word(0, 31, 0, 0) == 31 << 2
    assert cp.cmd_word(0, 0, 31, 0) == 31 << 7 and cp.cmd_word(0, 0, 0, 255) == 255 << 12
    for acc in (-1, 8):
        with pytest.raises(ValueError, match="accumulator"):
            cp.op_read(0, acc)


def test_bad_programs_are_refused():
    with pytest.raises(ValueError, match="unknown op 0x50000000"):
        cp.decode_op(0x50000000)
    with pytest.raises(ValueError, match="whole number"):
        cp.from_bytes(b"\x00\x00\x00\xf0\x00")
    assert cp.to_hex([1, 0xF0000000]) == "00000001\nf0000000\n"


class _FakeX2:
    """An X2 block that answers a COMPUTE word with count = pwm in the addressed column (and a READ with nothing):
    lets the test drive the engine's accumulation rule with chosen counts."""
    def __init__(self, cfg, rows, cols):
        pass

    def command(self, mode, row, col, pwm, last=False, all_cols=False):
        from types import SimpleNamespace as NS
        from x2c.chip.x2_golden import MODE_COMPUTE
        return [NS(mode=mode, col=col, count=pwm * (1 << row))] if last or mode != MODE_COMPUTE else None


def _engine_rule(hw, words):
    """The engine's accumulation (x2_engine2.v), written out: column c of a block = weight c // cpw, slot c % cpw;
    the lower half of the slots add, the upper half subtract, slot s weighs 2^((s % half) * cell_bits), input slice 1
    is shifted by SPLIT; reads are int32 (two's complement wrap)."""
    from x2c.chip.x2_golden import MODE_COMPUTE
    cb, cpw = hw["x2"]["cell_bits"], chip_x2.cells_per_weight(hw)
    acc, out = {0: {}, 1: {}}, []
    for kind, b, *rest in words:
        if kind == "cmd":
            sl, (mode, row, col, pwm) = rest
            if mode != MODE_COMPUTE:
                continue
            slot, w = col % cpw, col // cpw
            v = pwm * (1 << row) * 2 ** ((slot % (cpw // 2)) * cb + sl * cp.ENGINE_SPLIT[cb])
            acc[b][w] = acc[b].get(w, 0) + (-v if slot >= cpw // 2 else v)
        elif kind == "clear":
            acc[b] = {}
        else:
            v = acc[b].get(rest[0], 0) % (1 << 32)
            out.append(v - (1 << 32) if v >= 1 << 31 else v)
    return out


def test_execute_follows_the_engine_rule_slot_by_slot(hw1, monkeypatch):
    from x2c.chip import x2_golden
    from x2c.chip.x2_golden import MODE_COMPUTE
    monkeypatch.setattr(x2_golden, "X2Golden", _FakeX2)
    cpw = chip_x2.cells_per_weight(hw1)
    other = (MODE_COMPUTE + 1) % 4
    steps = []
    for b in (0, 1):
        steps.append(("clear", b))
        for col in range(min(32, 2 * cpw)):
            for sl in (0, 1):
                steps.append(("cmd", b, sl, (MODE_COMPUTE, col % 3, col, 1 + col + 7 * sl)))
        steps.append(("cmd", b, 0, (other, 0, 0, 200)))                    # not a compute: adds nothing
        steps += [("read", b, k) for k in range(2)]
    steps += [("read", 0, 0), ("clear", 0), ("read", 0, 0), ("read", 1, 1)]
    ops = []
    for s in steps:
        if s[0] == "cmd":
            m, r, c, p = s[3]
            ops.append(cp.op_cmd(s[1], s[2], cp.cmd_word(m, r, c, p, last=True)))
        else:
            ops.append(cp.op_clear(s[1]) if s[0] == "clear" else cp.op_read(s[1], s[2]))
    ops += [cp.op_end(), cp.op_read(0, 0)]                                     # nothing after END runs
    assert cp.execute(ops, hw1, X2Config(tdc_time_out=63)) == _engine_rule(hw1, steps)


def test_reads_wrap_like_an_int32(hw1, monkeypatch):
    from x2c.chip import x2_golden
    from x2c.chip.x2_golden import MODE_COMPUTE
    monkeypatch.setattr(x2_golden, "X2Golden", _FakeX2)
    half = chip_x2.cells_per_weight(hw1) // 2
    # count 255 * 2^9 in the top positive slot, input slice 1: 255 * 2^(9 + half - 1 + 8), between 2^31 and 2^32
    raw = 255 * 2 ** (9 + half - 1 + cp.ENGINE_SPLIT[1])
    pos = cp.op_cmd(0, 1, cp.cmd_word(MODE_COMPUTE, 9, half - 1, 255, last=True))
    neg = cp.op_cmd(1, 1, cp.cmd_word(MODE_COMPUTE, 9, 2 * half - 1, 255, last=True))         # the subtracting slot
    got = cp.execute([pos, cp.op_read(0, 0), neg, cp.op_read(1, 0), cp.op_end()], hw1, X2Config(tdc_time_out=63))
    wrap = (raw + (1 << 31)) % (1 << 32) - (1 << 31)
    assert (1 << 31) < raw < (1 << 32) and wrap == raw - (1 << 32) and got == [wrap, -wrap]


@pytest.mark.parametrize("a", SHAPES)
def test_read_map_places_every_read_like_rebuild(hw1, a):
    pkg, _, X = layer(hw1, a, 4, 8)
    prog = cp.layer_program(pkg, X)
    values = list(np.random.default_rng(1).integers(-1000, 1000, len(prog.reads)))
    g, _, outs = chip_x2.layer_shape(a)
    y = np.zeros((4, g * outs), dtype=np.int64)
    m = cp.read_map(pkg, prog)
    assert len(m) == len(prog.reads)
    for where, v in zip(m, values):
        if where is not None:
            y[where[0], where[1]] += v
    assert np.array_equal(y, cp.rebuild(pkg, X, prog, values))
    assert all(w is None or (0 <= w[1] < g * outs and w[0] == r[1]) for w, r in zip(m, prog.reads))
    used = {w[1] for w in m if w is not None}
    assert used == set(range(g * outs))                                       # every output channel gets reads


def test_counts_add_up(hw1):
    pkg, _, X = layer(hw1, SHAPES[2], 3, 9)
    prog = cp.layer_program(pkg, X)
    c = prog.counts
    kinds = [cp.decode_op(v)["op"] for v in prog.ops]
    assert c["ops"] == len(prog.ops) and c["bytes"] == 4 * len(prog.ops)
    assert c["clears"] == kinds.count("CLEAR") == pkg.tiles * 3 and c["reads"] == kinds.count("READ")
    assert c["program_commands"] + c["compute_beats"] == kinds.count("CMD") and c["mvms"] <= c["compute_beats"]
    nacc = hw1["x2"]["cols"] // chip_x2.cells_per_weight(hw1)
    assert c["reads"] == pkg.tiles * 3 * nacc and c["estimated_cycles"] > 0


def test_wrong_input_slices_are_refused(hw1):
    pkg, _, X = layer(hw1, SHAPES[2], 2, 6)
    pkg.input_split_bits = 4
    with pytest.raises(ValueError, match="the engine shifts by 8"):
        cp.layer_program(pkg, X)


def test_accumulators_start_at_zero_and_only_real_ones_can_be_read(hw1):
    nacc = hw1["x2"]["cols"] // chip_x2.cells_per_weight(hw1)
    assert cp.execute([cp.op_read(0, 0), cp.op_read(1, nacc - 1), cp.op_end()], hw1, X2Config(tdc_time_out=63)) == [0, 0]
    with pytest.raises(IndexError):
        cp.execute([cp.op_read(0, nacc)], hw1, X2Config(tdc_time_out=63))


def test_programming_is_sent_on_slice_0_and_one_slice_of_beats_per_position(hw1):
    pkg, _, X = layer(hw1, SHAPES[0], 3, 10)
    prog = cp.layer_program(pkg, X)
    q, _, _ = cp._queues(pkg, X, lambda ti: ti % 2)
    for b in (0, 1):
        for op, kind in q[b]:
            if kind == "program":
                assert cp.decode_op(op)["slice"] == 0
    assert pkg.input_split_bits == 8                                    # 1-bit cells: the whole byte in one slice
    beats = sum(len(xp.compute_beats(pkg, ti, X[p], 0)) for ti in range(pkg.tiles) for p in range(3))
    assert prog.counts["compute_beats"] == beats
    assert all(cp.decode_op(v)["slice"] == 0 for v in prog.ops if cp.decode_op(v)["op"] == "CMD")
