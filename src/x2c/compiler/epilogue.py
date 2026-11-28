"""The conv epilogue on the chip: turn the X2's sum into the layer's finished INT8 value (requant, then a table).

After a conv, the host has the X2's sum  s = sum(u * w)  per output channel and finishes it in software:
    acc = s + c_k                                  c_k = -(128 + zp_in) * sum(w_k) + bias_k   (offset_correction)
    x   = clip(zo + MBQM(acc, M_k, shift_k))       TFLite's per-channel requantization, INT8
    y   = SiLU(x) = MUL(x, LOGISTIC(x))            when the conv is followed by SiLU (87 of YOLO26n's 102 convs)
This module does the same with only what an eFPGA operator can hold (hardware/operators/x2_epilogue.v):

  * MBQM for shift <= 0 is two adds and two shifts, no branches (proved equal to TFLite's C code on 3,020,706 cases,
    tests/test_epilogue.py; formal proof for all inputs: x2c formal):
        r = (acc * M + 2^30) >> 31                 (SaturatingRoundingDoublingHighMul; >> is the floor shift)
        x = (r + 2^(e-1) - [r < 0]) >> e           (RoundingDivideByPOT, e = -shift; nothing when e = 0)
  * an element-wise INT8 -> INT8 op is a function of the one value, so SiLU (or ReLU, or nothing) is a 256-entry table
    per layer, made by running TFLite's own LOGISTIC and MUL (verification/tflite_exec.py) on all 256 inputs.

The chip can finish a conv only if ONE tile holds the whole sum of an output (C/groups x R x S <= 32 X2 rows);
otherwise the sum is split into row folds that the host adds (chip_program.rebuild). YOLO26n: 16 of 102 convs fit,
25.1 % of the conv output values.
"""
import numpy as np

from x2c.verification import tflite_exec as E
from x2c.verification import tflite_int8 as T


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
