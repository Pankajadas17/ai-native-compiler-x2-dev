"""What the eFPGA does after the crossbars, for a whole model (hardware/rtl/x2_engine3.v, its operations unit).

The crossbars multiply and add; everything else that computes is the eFPGA's:
  plan(g)      every operation of a .tflite model: which unit command does it, with which numbers (zero points, multipliers,
               shifts, 256-byte tables). The numbers are data for the unit, so one bitstream serves every model
  run(...)     one step computed the way the circuit computes it (32-bit adds that wrap, floor shifts, a table), to compare with
               TFLite. tests/test_efpga.py compares it with the Verilog itself
  words(...)   the unit's commands for the engine's pins, for the replay test bench (hardware/verify/x2_engine2_replay_tb.v)

A step is a dict: op, type, where, and for the unit's steps the numbers. where is one of
  crossbars  the crossbars' sums, then the unit: parts of a split sum, bias, requantization, activation (FIN, SUM)
  efpga      the unit alone: ADD, SUB, LUT (one input that changes), MAX, MAC (two inputs that change; needs the circuit matmul8)
  fused      nothing left to do: its work is in the table of an earlier step (SiLU after a conv)
  memory     only moves or re-labels bytes: which byte is sent when
  missing    no circuit computes it yet (why says what it is)"""
from pathlib import Path

import numpy as np

# for the people who drive the pins (efpga_numbers.json, weights_map.json)
WHERE = {"crossbars": "the crossbars multiply and add, then the eFPGA finishes the values (SUM, FIN)", "efpga": "the eFPGA alone",
         "fused": "nothing to do: it is in the table of the operation named by `into`", "memory": "only moves or re-labels bytes",
         "missing": "no circuit yet; `why` says what it is"}
PINS = {"unit": "op_sel = 1 for the whole command; op_sel = 0 for the engine's own CMD, CLEAR and READ (after a new acc_sel, READ needs one clock)",
        "command": "wait cmd_ready[0] = 1; if the command has data: one clock cmd_strobe = 1, cmd_hi = 0, cmd_data[7:0] = data; then one clock "
                   "cmd_strobe = 1, cmd_hi = 1, cmd_data = {operation, argument}; then cmd_strobe = 0",
        "result": "when cmd_ready[0] = 1 again: acc_byte (after SUM: 4 bytes, byte_sel = 0..3, low byte first)"}
COMMANDS = {"0 TAB": "table[argument] = data, for argument 0..255 (`table` below: these 256 bytes in hex; the input byte is the address)", "1 C": "byte argument[1:0] of c[argument[5:2]] = data (int32, low byte first)",
            "2 M": "the same of M", "3 E": "e[argument] = data; argument 16: zo, 17: za, 18: zb, 19: once",
            "4 FIN": "result = table[limit(zo + (sum + c[k]) x M[k] / 2^(31 + e[k]))]; sum = accumulator acc_sel, k = argument[3:0]; argument[4] = 1: the sum of MAC",
            "5 SUM": "result = sum + c[k], 32 bits: a part of a split sum added to the parts before it",
            "6 ADD": "a = data, b = argument, with c[0..1], M[0..2], e[0..2]", "7 SUB": "a - b, the same way", "8 LUT": "result = table[argument]",
            "9 MAX1": "first value = argument", "10 MAX": "next value = argument; result = table[largest]",
            "11 MAC1": "first product (data - za) x (argument - zb)", "12 MAC": "the next product, added"}

# the unit's commands (cmd_data[11:8] of the high beat with op_sel = 1)
TAB, C, M, E, FIN, SUM, ADD, SUB, LUT, MAX1, MAX, MAC1, MAC = range(13)
ZO, ZA, ZB, ONCE = 16, 17, 18, 19                       # arguments of E that load a register instead of a shift
CHANNELS = 16                                           # filters whose numbers the unit holds at once
DESIGN = "x2_engine3"
SLOT = "matmul8"                                        # the circuit agent A2 writes for the unit's slot
IDENTITY = np.arange(-128, 128, dtype=np.int8)
MAX_TABLES = 8                                          # a fixed input with more different values than this is an operand, not tables


def wrap32(v):
    return ((np.asarray(v, dtype=np.int64) + (1 << 31)) & 0xFFFFFFFF) - (1 << 31)


# ---------------------------------------------------------------- the arithmetic, as the circuit does it
def one_pass(s, c, m, e, once=False):
    """s + c (32 bits), times m / 2^31, divided by 2^e, both roundings TFLite's (once: a single rounding)."""
    m, e = np.asarray(m, dtype=np.int64), np.asarray(e, dtype=np.int64)
    x = wrap32(np.asarray(s, dtype=np.int64) + np.asarray(c, dtype=np.int64)) * m
    r = np.where(once & (e > 0), x >> 31, (x + (1 << 30)) >> 31)
    return np.where(e == 0, r, (r + (np.int64(1) << np.maximum(e - 1, 0)) - ((r < 0) & (not once))) >> e)


def output(t, step, table=None):
    """zero point, limit to INT8, table."""
    t8 = np.clip(step["zo"] + t, -128, 127)
    return np.asarray(step["table"] if table is None else table, dtype=np.int8)[t8 + 128]


def finish(sums, step):
    """Sums (..., filters) -> the layer's finished INT8 values."""
    return output(one_pass(sums, step["c"], step["M"], step["e"], step["once"]), step)


def run(step, ins):
    """One efpga step on whole tensors: the inputs that the .tflite op has -> its output (flat order kept)."""
    a = np.asarray(ins[0], dtype=np.int64)
    if step["does"] in ("ADD", "SUB"):
        b = np.asarray(ins[1], dtype=np.int64)
        c, m, e = step["c"], step["M"], step["e"]
        x1, x2 = one_pass(a << 20, c[0], m[0], e[0]), one_pass(b << 20, c[1], m[1], e[1])
        return output(one_pass(-x2 if step["does"] == "SUB" else x2, x1, m[2], e[2]), step)
    if step["does"] == "LUT":
        x = np.asarray(ins[step["changes"]], dtype=np.int64)
        if len(step["tables"]) == 1:
            return np.asarray(step["tables"][0], dtype=np.int8)[x + 128]
        which = np.broadcast_to(np.searchsorted(step["fixed"], np.asarray(ins[1 - step["changes"]], dtype=np.int64)), x.shape)
        return np.asarray(step["tables"], dtype=np.int8)[which, x + 128]
    if step["does"] == "MAX":
        if step["type"] == "MAX_POOL_2D":
            best = _windows(step, a).max(axis=(-1, -2))
        else:
            best = np.maximum(a, np.asarray(ins[1], dtype=np.int64)) if step["type"] == "MAXIMUM" else a.max(axis=tuple(step["axes"]), keepdims=step["keep_dims"])
        return np.asarray(step["table"], dtype=np.int8)[best + 128]
    b = np.asarray(ins[1], dtype=np.int64)                                                    # MAC: the slot's circuit, then FIN
    if step["type"] == "MUL":
        s = (a - step["za"]) * (b - step["zb"])
    else:
        A, B = a - step["za"], b - step["zb"]
        s = (np.swapaxes(A, -1, -2) if step["adj_x"] else A) @ (np.swapaxes(B, -1, -2) if step["adj_y"] else B)
    return output(one_pass(s, step["c"], step["M"], step["e"]), step)


def _windows(step, x):
    """MAX_POOL_2D: every output's window (..., rows, columns); places outside the picture never win."""
    (fh, fw), (sh, sw), (ph, pw), (Ho, Wo) = step["window"], step["stride"], step["pad"], step["out_hw"]
    xp = np.pad(x, ((0, 0), (ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2), (0, 0)), constant_values=-(1 << 40))
    return np.lib.stride_tricks.sliding_window_view(xp, (fh, fw), axis=(1, 2))[:, ::sh, ::sw][:, :Ho, :Wo]


# ---------------------------------------------------------------- the plan of a model
X2_OPS = ("CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED", "TRANSPOSE_CONV")
TABLE_OPS = ("LOGISTIC", "TANH", "RELU", "RELU6", "RELU_N1_TO_1", "LEAKY_RELU", "HARD_SWISH", "ELU")
MAX_OPS = ("MAX_POOL_2D", "MAXIMUM", "REDUCE_MAX")
DATA_MOVE = ("RESHAPE", "TRANSPOSE", "CONCATENATION", "STRIDED_SLICE", "PAD", "SLICE", "SPLIT", "SPLIT_V", "PACK",
             "UNPACK", "SQUEEZE", "EXPAND_DIMS", "TILE", "GATHER", "GATHER_ND", "SHAPE", "CAST", "DEPTH_TO_SPACE",
             "SPACE_TO_DEPTH", "MIRROR_PAD", "RESIZE_NEAREST_NEIGHBOR")
INT8 = ("int8", "uint8")
PICKING = "sorts, or works on indexes and real numbers instead of INT8 (in a detection model: the picking of the best boxes at the end)"
MISSING = {"SOFTMAX": "softmax: e to the power of each value, divided by their sum", "TOPK_V2": PICKING}


def _consumers(g):
    cons = {}
    for op in g.ops:
        for i in op.inputs:
            if i is not None and i >= 0:
                cons.setdefault(i, []).append(op)
    return cons


def _follows(cons, op):
    """The operation with one input right after a layer, when nothing else uses the layer's output: ("SiLU", [LOGISTIC, MUL]) or
    ("RELU", [op]) or None. Its table is loaded with the layer's numbers, so it costs nothing more."""
    out = op.outputs[0]
    use = cons.get(out, [])
    if len(use) == 2:                                 # SiLU: LOGISTIC(x) and MUL(x, LOGISTIC(x))
        lg = next((u for u in use if u.type == "LOGISTIC" and list(u.inputs[:1]) == [out]), None)
        mu = next((u for u in use if u.type == "MUL"), None)
        if lg and mu and set(mu.inputs) == {out, lg.outputs[0]} and len(cons.get(lg.outputs[0], [])) == 1:
            return "SiLU", [lg, mu]
    elif len(use) == 1 and use[0].type in TABLE_OPS and list(use[0].inputs[:1]) == [out]:
        return use[0].type, [use[0]]
    return None


def _table(g, op, x_at=0, fixed=None):
    """The 256 answers of an operation with one input that changes, from x2c's exact kernel (= TFLite's), index x + 128."""
    from x2c.verification import tflite as T
    shape = tuple(g.tensors[op.inputs[x_at]].shape)
    n = int(np.prod(shape)) or 1
    out = []
    for i in range(0, 256, n):
        x = np.resize(IDENTITY[i:i + n], n).reshape(shape)
        ins = [x] if fixed is None else [x, np.int8(fixed)] if x_at == 0 else [np.int8(fixed), x]
        out.append(np.asarray(T.execute(g, op, ins)[0]).ravel()[:min(n, 256 - i)])
    return np.concatenate(out).astype(np.int8)


def _silu(g, logistic, mul, conv_out):
    from x2c.compiler.program import table
    return table(g, logistic, mul, conv_out)


def _conv(g, op, after):
    """Numbers to finish a crossbar layer, or (None, why)."""
    from x2c.verification import tflite as T
    shape = list(g.tensors[T.data_in(op)].shape)
    L = T.conv_layer(g, op, T.layer_x(op, np.zeros([1] + shape[1:] if len(shape) == 4 else shape, dtype=np.int8)), compute=False)
    r = L["requant"]
    if any(s > 0 for s in r["shift"]):
        return None, "a multiplier above 1 (the unit only shifts right)"
    if any(not 0 <= m < 1 << 31 for m in r["M"]):
        return None, "a multiplier outside 31 bits"
    act = np.clip(IDENTITY.astype(np.int64), r["lo"], r["hi"]).astype(np.int8)
    kind = "none" if r["lo"] == -128 and r["hi"] == 127 else str(op.options.get("activation"))
    if after:
        kind, ops = after
        act = (_silu(g, *ops, op.outputs[0]) if kind == "SiLU" else _table(g, ops[0]))[act.astype(np.int64) + 128]
    return {"does": "FIN", "activation": kind, "c": [int(v) for v in T.offset_correction(L)], "M": [int(m) for m in r["M"]],
            "e": [-int(s) for s in r["shift"]], "zo": int(r["zp_out"]), "once": r["rounding"] == "single", "table": act}, None


def _add(g, op):
    from x2c.compiler import add8_rescale as A
    p = A.params_from_op(g, op)
    why = A.shared_unsupported(p)
    if why:
        return None, why
    return {"does": op.type, "c": [int(wrap32(-p["za"] << 20)), int(wrap32(-p["zb"] << 20))], "M": [p["m1"], p["m2"], p["mo"]],
            "e": [-p["s1"], -p["s2"], -p["so"]], "zo": p["zo"], "once": False,
            "table": np.clip(IDENTITY.astype(np.int64), p["lo"], p["hi"]).astype(np.int8)}, None


def _two_inputs(g, op):
    """MUL of two changing inputs and BATCH_MATMUL: the slot adds up (a - za) * (b - zb), FIN does the rest."""
    from x2c.verification import tflite as T
    (sa, za), (sb, zb), (so, zo) = (T._q(g, i) for i in (*op.inputs[:2], op.outputs[0]))
    m, s = T.quantize_multiplier(np.float64(sa) * np.float64(sb) / np.float64(so))
    if not -31 <= s <= 0:
        return None, "a multiplier above 1 (the unit only shifts right)"
    lo, hi = T._act_range(g, op.outputs[0], op.options.get("activation"))
    return {"does": "MAC", "needs": SLOT, "za": za, "zb": zb, "c": [0], "M": [int(m)], "e": [-int(s)], "zo": zo, "once": False,
            "adj_x": bool(op.options.get("adj_x")), "adj_y": bool(op.options.get("adj_y")),
            "table": np.clip(IDENTITY.astype(np.int64), lo, hi).astype(np.int8)}, None


def _maximum(g, op):
    from x2c.verification import tflite as T
    if op.type != "MAXIMUM" and T._q(g, op.inputs[0]) != T._q(g, op.outputs[0]):
        return None, "its input and output have different scales"
    lo, hi = T._act_range(g, op.outputs[0], op.options.get("activation"))
    s = {"does": "MAX", "table": np.clip(IDENTITY.astype(np.int64), lo, hi).astype(np.int8)}
    if op.type == "MAX_POOL_2D":
        o, (_, H, W, _), (Ho, Wo) = op.options, g.tensors[op.inputs[0]].shape, g.tensors[op.outputs[0]].shape[1:3]
        (fh, fw), (sh, sw) = o["filter"], o["stride"]
        same = o["padding"] == "SAME"
        s.update(window=[fh, fw], stride=[sh, sw], out_hw=[int(Ho), int(Wo)],
                 pad=[max((Ho - 1) * sh + fh - H, 0) if same else 0, max((Wo - 1) * sw + fw - W, 0) if same else 0])
    elif op.type == "REDUCE_MAX":
        n = len(g.tensors[op.inputs[0]].shape)
        s.update(axes=sorted(int(a) % n for a in np.atleast_1d(g.data(op.inputs[1]))), keep_dims=bool(op.options.get("keep_dims")))
    return s, None


def _step(g, op):
    """(numbers, None) of an operation that is not a crossbar layer, or (None, why)."""
    t, ins = op.type, [i for i in op.inputs if i is not None and i >= 0]
    out = g.tensors[op.outputs[0]]
    if out.dtype != "int8" or not out.scale or g.tensors[ins[0]].dtype not in INT8:
        return None, MISSING.get(t, PICKING)
    fixed = [k for k, i in enumerate(ins[:2]) if g.tensors[i].constant]
    if t in ("ADD", "SUB"):
        return _add(g, op)
    if t in ("MUL", "MINIMUM", "MAXIMUM") and len(fixed) == 1:
        values = np.unique(g.data(ins[fixed[0]]))
        if len(values) <= MAX_TABLES:                       # times (or limited by) a few fixed numbers: a table for each
            x_at = 1 - fixed[0]
            return {"does": "LUT", "changes": x_at, "fixed": [int(v) for v in values], "tables": [_table(g, op, x_at, v) for v in values]}, None
    if t in ("MUL", "BATCH_MATMUL"):
        return _two_inputs(g, op)
    if t == "QUANTIZE" or t in TABLE_OPS:
        return {"does": "LUT", "changes": 0, "fixed": [], "tables": [_table(g, op)]}, None
    if t in MAX_OPS:
        return _maximum(g, op)
    return None, MISSING.get(t, "no circuit for this operation yet")


def plan(g):
    """Every operation of the model, in the file's order."""
    cons, fused, steps = _consumers(g), {}, []
    for op in g.ops:
        s = {"op": int(op.index), "type": op.type, "in": [int(i) for i in op.inputs if i is not None and i >= 0], "out": int(op.outputs[0])}
        why = None
        try:
            if op.index in fused:
                s.update(where="fused", into=fused[op.index])
            elif op.type in X2_OPS:
                after = _follows(cons, op)
                n, why = _conv(g, op, after)
                s.update(where="crossbars", conv_out=s["out"], **(n or {}))
                if n and after:
                    fused.update({u.index: int(op.index) for u in after[1]})
                    s.update(out=int(after[1][-1].outputs[0]), with_ops=[int(u.index) for u in after[1]])
            elif op.type in DATA_MOVE:
                s.update(where="memory")
            else:
                n, why = _step(g, op)
                s.update(where="efpga" if n else "missing", **(n or {}))
        except (NotImplementedError, KeyError, ValueError, IndexError, TypeError) as e:           # said, never counted as done
            s.update(where="crossbars" if op.type in X2_OPS else "missing")
            why = f"{type(e).__name__}: {str(e)[:150]}"
        if why:
            s["why"] = why
        steps.append(s)
    return steps


def count(steps, slot=False):
    """How many operations are where. slot: matmul8 is built in."""
    here = [s for s in steps if s["where"] in ("crossbars", "efpga", "fused")]
    done = [s for s in here if "why" not in s and (slot or "needs" not in s)]
    return {"ops": len(steps), "crossbars": sum(s["where"] == "crossbars" for s in steps), "in_the_bitstream": len(done),
            "memory": sum(s["where"] == "memory" for s in steps), "need_the_slot": sum("needs" in s for s in steps),
            "missing": sum(s["where"] == "missing" for s in steps)}


# ---------------------------------------------------------------- numbers as a file, and back
def to_json(steps):
    """A table is written as the 256 bytes for the TAB command's argument 0, 1, ... 255 (here in Python its index is x + 128)."""
    text = lambda t: np.roll(np.asarray(t, dtype=np.int8), 128).tobytes().hex()                          # noqa: E731
    return [{k: text(v) if k == "table" else [text(t) for t in v] if k == "tables" else v for k, v in s.items()} for s in steps]


def from_json(steps):
    back = lambda h: np.roll(np.frombuffer(bytes.fromhex(h), dtype=np.int8), 128)                        # noqa: E731
    return [{k: back(v) if k == "table" else [back(t) for t in v] if k == "tables" else v for k, v in s.items()} for s in steps]


# ---------------------------------------------------------------- the commands, as words of the replay test bench (its op 5)
OP_UNIT = 5
NOTHING, ONE_BYTE, FOUR_BYTES = 0, 1, 2                 # what the bench reads afterwards


def word(code, arg=0, data=None, acc=0, read=NOTHING, settle=False):
    """One command: read its result (a signed byte / 32 bits), settle: first wait until crossbar acc[3]'s sums are final."""
    return (OP_UNIT << 28 | read << 26 | int(settle) << 25 | int(data is not None) << 24 | (acc & 15) << 20
            | ((data or 0) & 255) << 12 | code << 8 | arg & 255)


def load_table(table):
    """256 bytes, addressed by the input byte itself (0..255)."""
    return [word(TAB, x, int(np.asarray(table, dtype=np.int8)[(x ^ 128)])) for x in range(256)]


def load_c(k, c):
    return [word(C, k << 2 | i, int(c) >> 8 * i & 255) for i in range(4)]


def load_filter(k, c, m, e):
    return [*load_c(k, c), *(word(M, k << 2 | i, int(m) >> 8 * i & 255) for i in range(4)), word(E, k, int(e))]


def load_output(step):
    """Zero point and rounding of a layer."""
    return [word(E, ZO, step["zo"]), word(E, ONCE, int(step["once"]))]


def clocks(e, passes=1):
    """Clocks from a FIN or ADD command to its answer (the circuit's own state machine; e: the shift of each pass)."""
    shift = sum((max(v - 1, 0) >> 2) + (max(v - 1, 0) & 3) for v in np.atleast_1d(e))
    return 16 * passes + int(shift) + (4 if passes == 3 else 0) + 3


SITES = ("X20Y6/A", "X20Y14/A")                         # the chip's crossbars 0 and 1 (its src/fabric_wrapper.sv: reram_0, reram_1)


def sources(slot=None, pin_in=None):
    """The Verilog files of x2_engine3. slot: agent A2's matmul8 (None: the blank, which computes nothing). pin_in: a folder for the
    chip build's copy of x2_engine2.v, where each crossbar is held at its own place on the chip. To the placer the two are the same,
    and it did swap them (2026-12-24): the weights written into crossbar 0 were then computed on as crossbar 1's."""
    from x2c.agents import store
    from x2c.paths import ROOT
    rtl, table8 = ROOT / "hardware" / "rtl", store.file("a2", "table8.v")
    engine = rtl / "x2_engine2.v"
    if pin_in:
        parts = engine.read_text(encoding="utf-8").split("(* keep *)\n    RERAM_CIM_32x32 #(")
        if len(parts) != 3:
            raise ValueError("x2_engine2.v no longer has its two crossbars as expected")
        engine = Path(pin_in) / "x2_engine2.v"
        engine.parent.mkdir(parents=True, exist_ok=True)
        engine.write_text(parts[0] + "".join(f'(* keep, BEL = "{site}" *)\n    RERAM_CIM_32x32 #({p}' for site, p in zip(SITES, parts[1:])), encoding="utf-8")
    return [rtl / "x2_engine3.v", engine, rtl / "max8.v", table8 if table8.is_file() else ROOT / "agent_store" / "a2" / "table8.v",
            slot or rtl / f"{SLOT}_blank.v"]
