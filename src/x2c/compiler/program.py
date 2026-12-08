"""Merged modules: epilogue, chip_program."""
import numpy as np
import struct
from dataclasses import dataclass
from dataclasses import field
import x2c.compiler.x2 as xp
import x2c.verification.tflite as E
import x2c.verification.tflite as T


# ====================================================================================================
# epilogue: The conv epilogue on the chip: turn the X2's sum into the layer's finished INT8 value (requant, then a table).
# ====================================================================================================

def fits(L, rows=32):
    """(True, '') if one X2 tile holds an output's whole sum, else (False, why)."""
    a = L["attrs"]
    taps = (a["C"] // a["groups"]) * a["R"] * a["S"]
    if taps > rows:
        return False, f"{taps} inputs per output > {rows} rows: the sum is split over {-(-taps // rows)} tiles"
    if any(s > 0 for s in L["requant"]["shift"]):
        return False, "a requant multiplier above 1 (left shift): not in the epilogue"
    return True, ""


def table(g=None, logistic=None, mul=None, conv_out=None, lo=-128, hi=127):
    """The 256-entry INT8 table, index x + 128. SiLU from the model's own LOGISTIC and MUL ops (run by the INT8
    executor), else the clamp [lo, hi] (no activation, ReLU, ReLU6)."""
    x = np.arange(-128, 128, dtype=np.int8)
    if logistic is None:
        return np.clip(x.astype(np.int64), lo, hi).astype(np.int8)
    s = E.execute(g, logistic, [x])[0]
    ins = [x if i == conv_out else s for i in mul.inputs]
    return np.asarray(E.execute(g, mul, ins)[0], dtype=np.int8)


def params(L, tab):
    """Everything the operator needs for one layer: per output channel c, M, e; the layer's zo and table."""
    ok, why = fits(L)
    if not ok:
        raise ValueError(f"the epilogue cannot finish this conv: {why}")
    r = L["requant"]
    return {"c": [int(v) for v in T.offset_correction(L)], "M": [int(m) for m in r["M"]],
            "e": [-int(s) for s in r["shift"]], "zo": int(r["zp_out"]), "table": np.asarray(tab, np.int8)}


def requant(acc, M, e):
    """The operator's MBQM: floor shifts and adds only (equal to tflite_int8.multiply_by_quantized_multiplier)."""
    acc = np.asarray(acc, dtype=object)
    M, e = np.asarray(M, dtype=object), np.asarray(e, dtype=object)
    r = (acc * M + (1 << 30)) >> 31
    half = np.where(e > 0, np.left_shift(1, np.maximum(e - 1, 0).astype(np.int64)).astype(object), 0)
    return ((r + half - np.where((r < 0) & (e > 0), 1, 0)) >> e).astype(np.int64)


def apply(sums, p):
    """X2 sums (positions, K) -> finished INT8 values (positions, K), the operator's way."""
    acc = np.asarray(sums, dtype=np.int64) + np.asarray(p["c"], dtype=np.int64)
    acc = ((acc + (1 << 31)) % (1 << 32)) - (1 << 31)                      # the operator adds in 32 bits
    x = np.clip(p["zo"] + requant(acc, p["M"], p["e"]), -128, 127)
    return p["table"][x + 128]


# ====================================================================================================
# chip_program: Deployment package: the exact operations a host sends to the chip's X2 engine for one model, as bytes.
# ====================================================================================================

OP_CMD, OP_CLEAR, OP_READ, OP_SELECT, OP_END = 1, 2, 3, 4, 15
OP_NAMES = {OP_CMD: "CMD", OP_CLEAR: "CLEAR", OP_READ: "READ", OP_SELECT: "SELECT", OP_END: "END"}
ENGINE_DESIGN = "x2_engine2"          # the two-block engine with 1-bit cells (x2c build --example x2_engine2)
BUILT_ENGINE_BLOCKS = 2               # crossbars the built engine (x2_engine2.v) drives: the fabric's 2 RERAM BELs
# G87/G88: the hardware has hw x2.blocks crossbars (512). A crossbar b is addressed as pair b >> 1 (SELECT, sent only
# when the pair changes) and b & 1 (the block bit of CMD / CLEAR / READ, as before). A program on crossbars 0 and 1 has
# no SELECT, so its bytes are exactly the built engine's; SELECT is for the 512-crossbar interface (hardware team).
ENGINE_SPLIT = {1: 8, 4: 4}           # x2_engine2.v SPLIT: the shift of input slice 1 for each CELL_BITS
IDLE_CLOCKS = 8
HOST_PROTOCOL = {
    "CMD": "wait cmd_ready[block]=1; clock 1: cmd_data=word[11:0], cmd_hi=0, cmd_strobe=1; "
           "clock 2: cmd_data={block, slice, word[21:12]}, cmd_hi=1, cmd_strobe=1; then cmd_strobe=0",
    "CLEAR": f"wait idle[bank]=1 for {IDLE_CLOCKS} clocks; one clock: acc_sel={{bank,000}}, acc_clear=1",
    "READ": f"wait idle[bank]=1 for {IDLE_CLOCKS} clocks; acc_sel={{bank,acc}}; acc_byte with byte_sel=0,1,2,3 is the "
            "int32, least significant byte first (READ_REG=1 designs: wait one clock after acc_sel)",
    "SELECT": "set the crossbar-pair register to the op's pair (bits 0-26): the next CMD / CLEAR / READ address crossbars "
              "2*pair and 2*pair+1. Not in the built engine x2_engine2.v (pair 0 only); the 512-crossbar interface is the "
              "hardware team's",
    "END": "stop",
}


# ---------------------------------------------------------------- words and ops
def cmd_word(mode, row, col, pwm, last=False, all_cols=False):
    if not (0 <= mode < 4 and 0 <= row < 32 and 0 <= col < 32 and 0 <= pwm < 256):
        raise ValueError(f"X2 command out of range: mode {mode} row {row} col {col} pwm {pwm}")
    return mode | row << 2 | col << 7 | pwm << 12 | int(bool(last)) << 20 | int(bool(all_cols)) << 21


def decode_word(w):
    return (w & 3, (w >> 2) & 31, (w >> 7) & 31, (w >> 12) & 255, bool(w >> 20 & 1), bool(w >> 21 & 1))


def op_cmd(block, slc, word):
    return OP_CMD << 28 | (block & 1) << 27 | (slc & 1) << 26 | word


def op_clear(bank):
    return OP_CLEAR << 28 | (bank & 1) << 27


def op_read(bank, acc):
    if not 0 <= acc < 8:
        raise ValueError(f"accumulator {acc} out of range 0..7")
    return OP_READ << 28 | (bank & 1) << 27 | acc << 24


def op_select(pair):
    if not 0 <= pair < (1 << 27):
        raise ValueError(f"crossbar pair {pair} out of range")
    return OP_SELECT << 28 | pair


def op_end():
    return OP_END << 28


def decode_op(v):
    op = v >> 28
    if op == OP_CMD:
        return {"op": "CMD", "block": v >> 27 & 1, "slice": v >> 26 & 1, "word": v & 0x3FFFFF}
    if op == OP_CLEAR:
        return {"op": "CLEAR", "bank": v >> 27 & 1}
    if op == OP_READ:
        return {"op": "READ", "bank": v >> 27 & 1, "acc": v >> 24 & 7}
    if op == OP_SELECT:
        return {"op": "SELECT", "pair": v & ((1 << 27) - 1)}
    if op == OP_END:
        return {"op": "END"}
    raise ValueError(f"unknown op {v:#010x}")


def to_bytes(ops):
    return struct.pack(f"<{len(ops)}I", *ops)


def from_bytes(data):
    if len(data) % 4:
        raise ValueError("a program is a whole number of 32-bit words")
    return list(struct.unpack(f"<{len(data) // 4}I", data))


def to_hex(ops):
    return "".join(f"{v:08x}\n" for v in ops)


# ---------------------------------------------------------------- one layer -> ops
@dataclass
class LayerProgram:
    name: str
    ops: list                          # 32-bit ops, END last
    reads: list                        # per READ, in order: (tile, position, accumulator)
    tile_blocks: list                  # X2 crossbar of each tile (0 .. blocks-1)
    counts: dict = field(default_factory=dict)


def _queues(pkg, X, layout):
    """Per block: [(op, kind)] in the order that block needs them, and the reads [(tile, position, acc)] per block."""
    cb = pkg.hw["x2"]["cell_bits"]
    if cb != 1:
        raise ValueError(f"{pkg.name}: {cb}-bit cells: programming a level is not a chip command (x2_pack.WRITE_LEVEL); "
                         "byte programs exist for 1-bit cells only")
    if pkg.input_split_bits != ENGINE_SPLIT[cb]:
        raise ValueError(f"{pkg.name}: input slices of {pkg.input_split_bits} bits, the engine shifts by {ENGINE_SPLIT[cb]}")
    nacc = pkg.hw["x2"]["cols"] // xp.cells_per_weight(pkg.hw)
    n_slices = -(-8 // pkg.input_split_bits)
    q, reads, blocks = {0: [], 1: []}, {0: [], 1: []}, []
    state = {}
    for ti in range(pkg.tiles):
        b = layout(ti)
        blocks.append(b)
        q.setdefault(b, []); reads.setdefault(b, [])
        state.setdefault(b, np.zeros_like(pkg.cells[0]))
        for m, r, c, p, l, a in xp.program_commands(pkg, ti, state[b]):
            q[b].append((op_cmd(b, 0, cmd_word(m, r, c, p, l, a)), "program"))
        state[b] = pkg.cells[ti].copy()
        for pos in range(X.shape[0]):
            q[b].append((op_clear(b), "clear"))
            for si in range(n_slices):
                for m, r, c, pw, l, a in xp.compute_beats(pkg, ti, X[pos], si):
                    q[b].append((op_cmd(b, si, cmd_word(m, r, c, pw, l, a)), "last" if l else "beat"))
            for k in range(nacc):
                q[b].append((op_read(b, k), "read"))
                reads[b].append((ti, pos, k))
    return q, reads, blocks


def _merge(q, reads):
    """One host stream from the block queues: each step takes the op that can start first (a time estimate with the
    schedule's costs), so some blocks are programmed while others compute. Any merge that keeps each block's own order
    gives the same results; only the time differs. A SELECT goes in front of an op whose crossbar pair differs from the
    last one sent (never for crossbars 0 and 1: the built engine's bytes are unchanged)."""
    import heapq
    cost = {"program": xp.PROGRAM_CMD, "beat": xp.BEAT, "last": xp.BEAT + xp.MVM}
    host_time = {"program": 2, "beat": 2, "last": 2, "clear": IDLE_CLOCKS + 1, "read": IDLE_CLOCKS + 4}
    live = sorted(b for b in q if q[b])
    i, busy, ri, now = {b: 0 for b in live}, {b: 0 for b in live}, {b: 0 for b in live}, 0
    ops, order, pair = [], [], 0
    few = len(live) <= 2                                # the original rule, unchanged for the built engine
    heap = [] if few else [(0, b) for b in live]       # (busy, crossbar); stale entries are skipped
    queued = {b: 0 for b in live}                      # the busy time each crossbar's live heap entry carries
    while (any(i[b] < len(q[b]) for b in live) if few else heap):
        if few:
            start, b = min((max(now, busy[b]), b) for b in live if i[b] < len(q[b]))
        else:
            t, b = heapq.heappop(heap)
            if i[b] >= len(q[b]) or t != queued[b]:
                continue
            start = max(now, t)
            # stay on the selected pair while one of its crossbars can start as early (fewer SELECTs, same times)
            for c in (2 * pair, 2 * pair + 1):
                if c != b and c in i and i[c] < len(q[c]) and max(now, busy[c]) <= start and b >> 1 != pair:
                    heapq.heappush(heap, (t, b))
                    b, start = c, max(now, busy[c])
                    queued[c] = -1                    # its old heap entry is now stale
                    break
        op, kind = q[b][i[b]]
        i[b] += 1
        if b >> 1 != pair:
            pair = b >> 1
            ops.append(op_select(pair))
        ops.append(op)
        if kind == "read":
            order.append(reads[b][ri[b]])
            ri[b] += 1
        now = start + host_time[kind]
        busy[b] = start + cost.get(kind, host_time[kind])
        if not few and i[b] < len(q[b]):
            queued[b] = busy[b]
            heapq.heappush(heap, (busy[b], b))
    ops.append(op_end())
    return ops, order, now


def layer_program(pkg, X, layout=None, blocks=None):
    """The ops for one layer and its input patches X (positions, groups, taps) uint8: tile i on crossbar layout(i),
    by default i % blocks, blocks = the hardware's crossbars (hw x2.blocks, 512). blocks=BUILT_ENGINE_BLOCKS: bytes for
    the built two-crossbar engine (x2_engine2.v, RTL replays)."""
    n = int(blocks or pkg.hw["x2"].get("blocks", BUILT_ENGINE_BLOCKS))
    q, reads, used = _queues(pkg, np.asarray(X), layout or (lambda ti: ti % n))
    ops, order, est = _merge(q, reads)
    kinds = [k for b in q for _, k in q[b]]
    counts = {"ops": len(ops), "bytes": 4 * len(ops), "program_commands": kinds.count("program"),
              "compute_beats": kinds.count("beat") + kinds.count("last"), "mvms": kinds.count("last"),
              "clears": kinds.count("clear"), "reads": kinds.count("read"), "selects": sum(1 for v in ops if v >> 28 == OP_SELECT),
              "crossbars": len(set(used)), "estimated_cycles": est}
    return LayerProgram(pkg.name, ops, order, used, counts)


# ---------------------------------------------------------------- checks
def execute(ops, hw, cfg):
    """Run a program's BYTES on a Python model of the engine (x2_engine2.v rules) and its X2 crossbars (x2_golden), as
    many as the program addresses (SELECT picks the pair). Returns the int32 value of every READ, in order."""
    from x2c.chip.x2 import MODE_COMPUTE, X2Golden
    cb, cpw = hw["x2"]["cell_bits"], xp.cells_per_weight(hw)
    half, nacc, split = cpw // 2, hw["x2"]["cols"] // cpw, ENGINE_SPLIT[cb]
    blk, acc, pair = {}, {}, 0

    def block(b):
        if b not in blk:
            blk[b] = X2Golden(cfg, rows=hw["x2"]["rows"], cols=hw["x2"]["cols"])
            acc[b] = [0] * nacc
        return blk[b]
    out = []
    for v in ops:
        d = decode_op(v)
        if d["op"] == "SELECT":
            pair = d["pair"]
        elif d["op"] == "CMD":
            b = 2 * pair + d["block"]
            for r in block(b).command(*decode_word(d["word"])) or []:
                if r.mode != MODE_COMPUTE:
                    continue
                slot = r.col % cpw
                val = r.count << ((slot % half) * cb + d["slice"] * split)
                acc[b][r.col // cpw] += -val if slot >= half else val
        elif d["op"] == "CLEAR":
            block(2 * pair + d["bank"]); acc[2 * pair + d["bank"]] = [0] * nacc
        elif d["op"] == "READ":
            block(2 * pair + d["bank"])
            out.append(((acc[2 * pair + d["bank"]][d["acc"]] + (1 << 31)) % (1 << 32)) - (1 << 31))      # the engine's int32
        else:
            break
    return out


def expected(pkg, X, prog):
    """What every READ must return, from the packer's own model (x2_pack.run_layer + the engine rule)."""
    from x2c.commands.sim import engine_model
    _, _, counts = xp.run_layer(pkg, np.asarray(X), return_counts=True)
    per = [engine_model(pkg, counts[p]) for p in range(np.asarray(X).shape[0])]
    return [per[p][ti][k] for ti, p, k in prog.reads]


def rebuild(pkg, X, prog, values):
    """The host's side: the layer's sums (positions, K) from the read values (row folds add up)."""
    from x2c.commands.sim import engine_layout
    g, _, outs = xp.layer_shape(pkg.attrs)
    layout = engine_layout(pkg)
    y = np.zeros((np.asarray(X).shape[0], g * outs), dtype=np.int64)
    for (ti, p, k), v in zip(prog.reads, values):
        if k in layout[ti]:
            grp, ch = layout[ti][k]
            y[p, grp * outs + ch] += v
    return y


def read_map(pkg, prog):
    """Per READ: where its value goes in the layer output (or None: an accumulator with no weights in this tile)."""
    from x2c.commands.sim import engine_layout
    _, _, outs = xp.layer_shape(pkg.attrs)
    layout = engine_layout(pkg)
    return [None if k not in layout[ti] else [p, layout[ti][k][0] * outs + layout[ti][k][1]] for ti, p, k in prog.reads]
