"""Merged modules: x2_facts, x2_golden, x2_check."""
import json
import random
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import List
from typing import NamedTuple
from typing import Tuple
from x2c import paths


# ====================================================================================================
# x2_facts: One place for every X2 / chip number the compiler uses that is NOT confirmed on silicon, and the path to replace it later.
# ====================================================================================================

ROOT = paths.ROOT
OVERRIDES = ROOT / "config" / "x2_overrides.json"
STATUSES = ("decision", "model", "measured", "missing")
BM_INT4 = ("BMsemi_Model projects/2_building_blocks/TCAM_Search_FPGA/zcu106_tcam_rag_flow/README.md, "
           "'Model INT4 RRAM Programming Accuracy', commit 0dfebff")

FACTS = {
    "cell_bits": {
        "value": 4, "status": "decision", "unit": "bits per X2 cell",
        "source": ("project decision 2026-11-13 (BMsemi DeepGate 4-bit banks), backed by the team's INT4 ReRAM programming study "
                   "(16 conductance levels, 5-95 uS: " + BM_INT4 + "); the chip repo's behavioral X2 computes 1-bit"),
        "used_by": ["config/hardware_config.json x2.cell_bits", "compiler/x2.cells_per_weight"],
        "replace_when": "the team confirms the silicon cell precision"},
    "clock_mhz": {
        "value": 14.0, "status": "decision", "unit": "MHz",
        "source": ("highest clock every chip design meets: min nextpnr Fmax = 14.2 MHz (x2_engine2_ops, the engine + "
                   "requant + ReLU + add, 2026-11-27, read and requant registered); x2_engine2_4bit 14.45 (2026-11-16), "
                   "x2_engine2 16.67, x2_engine 17.51, relu8 151.5, add8_sat 42.2. requant_i32_i8 "
                   "has no register-to-register path through its multiplier, so nextpnr gives it no Fmax"),
        "used_by": ["verification/chip_chain.judge (timing check)", "compiler/x2_schedule (latency in microseconds)"],
        "replace_when": "a new design is slower, or the team fixes the system clock"},
    "program_cycles_per_cell": {
        "value": 365, "status": "measured", "unit": "clock cycles per SET/RESET command",
        "source": "least-squares fit to the 4 X2 engine simulations (BM behavioral X2: PROGRAM_DELAY 360 + command overhead)",
        "used_by": ["compiler/x2_schedule.tile_costs"], "replace_when": "silicon programming time is known"},
    "mvm_cycles": {
        "value": 511, "status": "measured", "unit": "clock cycles per MVM (plus beat_cycles per input row)",
        "source": "same fit (BM behavioral X2: COMPUTE_DELAY 450 + results)", "used_by": ["compiler/x2_schedule.tile_costs"],
        "replace_when": "silicon compute time is known"},
    "beat_cycles": {
        "value": 3, "status": "measured", "unit": "clock cycles per input row of an MVM", "source": "same fit (3.1)",
        "used_by": ["compiler/x2_schedule.tile_costs"], "replace_when": "silicon compute time is known"},
    "blocks": {
        "value": 512, "status": "decision", "unit": "X2 crossbars (32 x 32) the compiler maps and schedules onto",
        "source": ("the hardware design (user, 2026-12-07, marked important): 512 X2 crossbars, not 2. The chip repo's FABulous "
                   "fabric still instantiates 2 RERAM_CIM_32x32 BELs (.FABulous/bel.txt X20Y6, X20Y14): that is "
                   "x2.fabric_bels, which the built engine (x2_engine2.v) and its bitstream drive"),
        "used_by": ["config/hardware_config.json x2.blocks", "compiler/x2 (resident set, schedule)", "compiler/partition",
                    "agents/mapping_agent (A1)"],
        "replace_when": "the hardware team gives the final crossbar count or the chip repo instantiates them"},
    "cell_compute_4bit": {
        "value": None, "status": "missing", "unit": "how a 4-bit cell contributes to a column count",
        "source": ("not modelled by the chip repo (its X2 counts a binary cell as on/off). x2c assumes count = sum of "
                   "pwm * level, which is what compiler/x2_pack's 4-bit packing relies on; it cannot be checked in simulation"),
        "used_by": ["compiler/x2_pack (4-bit packing)", "hardware/rtl/x2_engine*_4bit.v"],
        "replace_when": "the team gives the 4-bit cell transfer function or a 4-bit X2 model"},
    "verify_pulses_per_cell": {
        "value": 2.665, "status": "model", "unit": "program-and-verify pulses per 4-bit cell (mean; max 8)",
        "source": ("the team's verify-and-pulse model fitted to measured SET/RESET conductance steps, 16,000 trials: "
                   "mean 2.665 pulses, max 8 (" + BM_INT4 + ")"),
        "used_by": ["compiler/x2_schedule.validate_schedule (silicon_estimate)"],
        "replace_when": "silicon programming time per cell is measured"},
    "int4_code_accuracy": {
        "value": {"0-13": [0.878, 0.923], "14": 0.363, "15": 0.052, "overall": 0.81275}, "status": "model",
        "unit": "share of 4-bit cells that end on the requested level, per code (codes 0-13: the range given)",
        "source": "same model: codes 0-13 mostly 87.8 % to 92.3 %, code 14 36.3 %, code 15 5.2 %, overall 81.275 % (" + BM_INT4 + ")",
        "used_by": ["chip/x2.programming_accuracy (deploy report)"],
        "replace_when": "silicon characterisation of the programmed levels exists"},
    "silicon_variation": {
        "value": None, "status": "missing", "unit": "per-cell conductance spread / noise",
        "source": ("unknown beyond programming accuracy (int4_code_accuracy); every check here is exact digital simulation"),
        "used_by": [], "replace_when": "silicon characterisation exists (then add a noise model to chip/x2.py)"},
    "error_bits_exposed": {
        "value": 2, "status": "model", "unit": "bits of the X2's 3-bit error code visible on the fabric",
        "source": "RERAM_CIM_32x32 primitive has ERROR0/ERROR1 only", "used_by": [],
        "replace_when": "the primitive exposes the third bit"},
}


class FactMissing(RuntimeError):
    pass


def programming_accuracy(level_arrays, cell_bits):
    """How many programmed 4-bit cells sit on the levels the team's programming study finds unreliable (codes 14 and 15),
    and the fewest cells expected to land on a wrong level (each code's best accuracy). None for 1-bit cells."""
    if cell_bits != 4:
        return None
    import numpy as np
    acc = FACTS["int4_code_accuracy"]["value"]
    counts = np.zeros(16, dtype=np.int64)
    for a in level_arrays:
        counts += np.bincount(np.asarray(a, dtype=np.int64).ravel(), minlength=16)[:16]
    cells = int(counts.sum())
    wrong = float(counts[:14].sum() * (1 - acc["0-13"][1]) + counts[14] * (1 - acc["14"]) + counts[15] * (1 - acc["15"]))
    weak = int(counts[14] + counts[15])
    return {"cells": cells, "cells_code14": int(counts[14]), "cells_code15": int(counts[15]),
            "weak_share_percent": round(100 * weak / cells, 3) if cells else 0.0,
            "expected_wrong_cells_at_least": round(wrong), "expected_wrong_percent_at_least": round(100 * wrong / cells, 2) if cells else 0.0,
            "warning": (f"{weak} cells use codes 14/15, which the team's programming study lands only 36 % / 5 % of the time"
                        if weak else None),
            "mitigation": "keep levels within 0-13 (a narrower conductance range) or program with more verify pulses; not done here",
            "source": BM_INT4}


def load_overrides(path=None):
    """{} when the file does not exist. Raises ValueError for anything malformed (never applied silently)."""
    p = Path(path or OVERRIDES)
    if not p.is_file():
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{p}: must be an object of fact name -> {{value, status, source}}")
    for k, v in data.items():
        if k not in FACTS:
            raise ValueError(f"{p}: unknown fact '{k}' (known: {sorted(FACTS)}); add it to chip/x2.py FACTS first")
        if not (isinstance(v, dict) and "value" in v and v.get("status") in STATUSES and isinstance(v.get("source"), str) and v["source"]):
            raise ValueError(f"{p}: '{k}' needs value, status (one of {STATUSES}) and a non-empty source")
    return data


def facts(path=None):
    out = {k: dict(v) for k, v in FACTS.items()}
    for k, v in load_overrides(path).items():
        out[k].update(v, overridden_by=Path(path or OVERRIDES).name)
    return out


def value(name, path=None):
    f = facts(path)[name]
    if f["value"] is None:
        raise FactMissing(f"X2 fact '{name}' is missing: {f['source']}. Add it in config/x2_overrides.json "
                          f"(see chip/x2.py) when {f['replace_when']}.")
    return f["value"]


def summary(path=None):
    """What a report should say about the numbers it used."""
    return {k: {"value": v["value"], "status": v["status"], **({"overridden_by": v["overridden_by"]} if "overridden_by" in v else {})}
            for k, v in facts(path).items()}


# ====================================================================================================
# x2_golden: Python golden model of one X2 block (BM Labs sky130_bmlabs_reram__cim32x32).
# ====================================================================================================

MODE_RESET, MODE_READ, MODE_COMPUTE, MODE_SET = 0, 1, 2, 3
MODE_NAMES = {MODE_RESET: "RESET", MODE_READ: "READ", MODE_COMPUTE: "COMPUTE", MODE_SET: "SET"}
LEVEL_MASK = (1 << 14) - 1


@dataclass(frozen=True)
class X2Config:
    """The eight X2 parameters. On the chip they come from the bitstream (93 config bits)."""
    target_set1: int = 0
    target_set2: int = 0
    target_reset1: int = 0
    target_reset2: int = 0
    no_of_clk_cycles: int = 0
    counter_value: int = 0
    tdc_time_out: int = 0
    tdc_dead_time: int = 0

    WIDTHS = {"target_set1": 16, "target_set2": 16, "target_reset1": 16, "target_reset2": 16,
              "no_of_clk_cycles": 10, "counter_value": 10, "tdc_time_out": 7, "tdc_dead_time": 2}

    def __post_init__(self):
        for name, width in self.WIDTHS.items():
            v = getattr(self, name)
            if not (0 <= v < (1 << width)):
                raise ValueError(f"{name}={v} does not fit in {width} bits")

    def as_list(self):
        return [getattr(self, n) for n in self.WIDTHS]

    @property
    def ceiling(self):
        return ((self.tdc_time_out & 0x3F) << 8) | 0xFF


class Result(NamedTuple):
    mode: int
    col: int
    count: int
    last: bool

    def packed(self):
        """21-bit result word {mode[1:0], column[4:0], count[13:0]}."""
        return (self.mode << 19) | (self.col << 14) | self.count


def unpack_result(word):
    return Result((word >> 19) & 0x3, (word >> 14) & 0x1F, word & 0x3FFF, False)


@dataclass
class X2Golden:
    cfg: X2Config
    rows: int = 32
    cols: int = 32
    pwm_bits: int = 8
    initial_cell_level: int = 0x0E23
    state: List[List[int]] = field(init=False)
    level: List[List[int]] = field(init=False)

    def __post_init__(self):
        self.reset_block()

    # -- block reset (rst_i) ---------------------------------------------------
    def reset_block(self):
        self.state = [[0] * self.cols for _ in range(self.rows)]
        self.level = [[self.initial_cell_level] * self.cols for _ in range(self.rows)]
        self.previous_read_pwm = 0
        self._clear_stream()

    def _clear_stream(self):
        self.s_rows, self.s_cols, self.s_pwm, self.s_all = set(), set(), {}, False

    # -- arithmetic ------------------------------------------------------------
    def clamp(self, raw):
        return min(raw, self.cfg.ceiling)

    def _programmed_level(self, set_cell, pwm):
        a, b = ((self.cfg.target_set1, self.cfg.target_set2) if set_cell
                else (self.cfg.target_reset1, self.cfg.target_reset2))
        midpoint = ((a + b) >> 1) & LEVEL_MASK
        return (midpoint + pwm) & LEVEL_MASK

    # -- one command beat ------------------------------------------------------
    def command(self, mode, row, col, pwm, last=False, all_cols=False):
        """Apply one accepted command beat. Returns the results it produces (maybe none)."""
        self._check(row, col, pwm)
        if mode == MODE_COMPUTE:
            self.s_rows.add(row)
            self.s_cols.add(col)
            self.s_pwm[row] = pwm
            self.s_all = self.s_all or bool(all_cols)
            if not last:
                return []
            rows, pwms = sorted(self.s_rows), dict(self.s_pwm)
            out_cols = list(range(self.cols)) if self.s_all else sorted(self.s_cols)
            self._clear_stream()
            res = []
            for i, c in enumerate(out_cols):
                acc = sum(pwms[r] for r in rows if self.state[r][c])
                res.append(Result(MODE_COMPUTE, c, self.clamp(acc), i == len(out_cols) - 1))
            return res

        self._clear_stream()  # a non-COMPUTE command cancels an unfinished stream
        if mode == MODE_READ:
            self.previous_read_pwm = pwm
            return [Result(MODE_READ, col, self.clamp(self.level[row][col] + pwm), True)]
        if mode in (MODE_SET, MODE_RESET):
            set_cell = mode == MODE_SET
            self.state[row][col] = 1 if set_cell else 0
            self.level[row][col] = self._programmed_level(set_cell, pwm)
            readback = self.clamp(self.level[row][col] + self.previous_read_pwm)
            return [Result(mode, col, readback, True)]
        raise ValueError(f"unknown mode {mode}")

    def _check(self, row, col, pwm):
        if not (0 <= row < self.rows and 0 <= col < self.cols):
            raise ValueError(f"row/col out of range: {row}, {col}")
        if not (0 <= pwm < (1 << self.pwm_bits)):
            raise ValueError(f"pwm {pwm} does not fit in {self.pwm_bits} bits")

    # -- convenience -------------------------------------------------------------
    def program_weights(self, weights, pwm=0):
        """weights[row][col] in {0,1}: SET where 1, RESET where 0 (only cells that differ)."""
        res = []
        for r, row in enumerate(weights):
            for c, w in enumerate(row):
                if w not in (0, 1):
                    raise ValueError("X2 cells are binary: weights must be 0 or 1")
                if w != self.state[r][c]:
                    res += self.command(MODE_SET if w else MODE_RESET, r, c, pwm)
        return res

    def matvec_beats(self, x, cols=None):
        """Command beats for one COMPUTE stream. x[row] = pwm, None = row not selected.

        cols=None -> all columns (compute_all_columns). Otherwise the stream carries one
        column per beat, so if there are more columns than rows the last row is repeated
        (same pwm) to carry the extra columns.
        """
        rows = [(r, v) for r, v in enumerate(x) if v is not None]
        if not rows:
            raise ValueError("COMPUTE needs at least one row")
        if cols is None:
            pairs = [(r, v, 0) for r, v in rows]
            all_cols = True
        else:
            cols = list(cols)
            if not cols:
                raise ValueError("cols must not be empty")
            n = max(len(rows), len(cols))
            rows = rows + [rows[-1]] * (n - len(rows))
            pairs = [(r, v, cols[min(i, len(cols) - 1)]) for i, (r, v) in enumerate(rows)]
            all_cols = False
        return [(MODE_COMPUTE, r, c, v, i == len(pairs) - 1, all_cols) for i, (r, v, c) in enumerate(pairs)]

    def matvec(self, x, cols=None):
        out = []
        for beat in self.matvec_beats(x, cols):
            out += self.command(*beat)
        return out

def from_profile(profile, cfg):
    """Build a golden model sized from config/chip_profile.json."""
    x2 = profile["x2"]
    init = x2["behavioral_model"]["parameters"].get("INITIAL_CELL_LEVEL", 0x0E23)
    return X2Golden(cfg, rows=x2["rows"], cols=x2["cols"], pwm_bits=x2["pwm_bits"], initial_cell_level=init)


# ====================================================================================================
# x2_check: Scenarios, vector files and comparison for checking X2Golden against the BM Labs model.
# ====================================================================================================

Beat = Tuple[int, int, int, int, bool, bool]

# Configuration used by the vendor testbench (sky130_bmlabs_reram__cim32x32_tb.sv).
VENDOR_CFG = X2Config(target_set1=0x6472, target_set2=0x0003, target_reset1=0x000B,
                      target_reset2=0x462B, no_of_clk_cycles=5, counter_value=5,
                      tdc_time_out=62, tdc_dead_time=2)
# All parameters 0: what the chip repo's reram_cim_32x32 example design programs.
ZERO_CFG = X2Config()


@dataclass
class Scenario:
    name: str
    purpose: str
    cfg: X2Config
    beats: List[Beat]
    numeric_check: dict = None  # optional: {"W": ..., "xs": [...], "expect": [...]}
    plusargs: tuple = ()        # extra testbench arguments, e.g. ("+WBNOISE=1",)

    def expected(self, golden_cls=X2Golden):
        g = golden_cls(self.cfg)
        out = []
        for b in self.beats:
            out += g.command(*b)
        return out


def _prog(w, r, c, pwm=0):
    return (MODE_SET if w else MODE_RESET, r, c, pwm, False, False)


def _read(r, c, pwm):
    return (MODE_READ, r, c, pwm, False, False)


def _stream(x, cols=None):
    return X2Golden(ZERO_CFG).matvec_beats(x, cols)


def scenario_directed():
    b = [
        _read(0, 0, 0), _read(31, 31, 200),                 # initial level 0x0E23 + pwm
        _prog(1, 0, 0, 5), _read(0, 0, 7), _prog(1, 0, 1, 9),  # SET readback uses previous READ pwm (7)
        _prog(0, 0, 1, 3), _read(0, 1, 0),                    # RESET
        _prog(1, 1, 0), _prog(1, 2, 0), _prog(1, 2, 1), _prog(1, 3, 31),
    ]
    b += _stream([10, None, None, None])                      # one row, all columns
    b += _stream([10, 20, 30, 40], cols=[0])                  # four rows, one column
    b += _stream([10, 20, 30, 40], cols=[1, 0, 31])           # three columns, given out of order
    b += _stream([None, None, 255, None], cols=[0, 1, 2, 3, 4, 5])  # more columns than rows
    # same row twice in one stream: the later pwm wins
    b += [(MODE_COMPUTE, 1, 0, 50, False, False), (MODE_COMPUTE, 1, 0, 60, True, False)]
    # an unfinished stream is cancelled by a READ; the next stream starts clean
    b += [(MODE_COMPUTE, 2, 0, 99, False, True), _read(2, 0, 1)]
    b += _stream([None, 11, None, None], cols=[0])
    return Scenario("directed", "each rule of the model once (read, set/reset readback, "
                    "stream rules, cancel)", VENDOR_CFG, b)


def scenario_binary_matmul(seed=2026, n_vectors=4):
    rnd = random.Random(seed)
    W = [[rnd.randint(0, 1) for _ in range(32)] for _ in range(32)]
    xs = [[rnd.randint(0, 255) for _ in range(32)] for _ in range(n_vectors)]
    b = [_prog(1, r, c) for r in range(32) for c in range(32) if W[r][c]]
    for x in xs:
        b += _stream(x)
    expect = [[sum(x[r] * W[r][c] for r in range(32)) for c in range(32)] for x in xs]
    return Scenario("binary_matmul_32x32", "full 32x32 array, 0/1 weights, y = x @ W for "
                    f"{n_vectors} random 8-bit input vectors", VENDOR_CFG, b,
                    {"W": W, "xs": xs, "expect": expect})


def scenario_zero_params():
    b = [_read(0, 0, 0)]
    b += [_prog(1, r, 0) for r in range(4)]
    b += _stream([100, 100, 100, 100], cols=[0])              # 400 > ceiling 255
    b += _stream([100, 100, None, None], cols=[0])            # 200 fits
    return Scenario("zero_parameters", "all eight X2 parameters 0 (as in the repo's example "
                    "design): ceiling = 255, so larger counts saturate", ZERO_CFG, b)


def scenario_random(seed=7, n_ops=120):
    rnd = random.Random(seed)
    cfg = X2Config(target_set1=rnd.randrange(1 << 16), target_set2=rnd.randrange(1 << 16),
                   target_reset1=rnd.randrange(1 << 16), target_reset2=rnd.randrange(1 << 16),
                   no_of_clk_cycles=rnd.randrange(8), counter_value=rnd.randrange(8),
                   tdc_time_out=rnd.choice([20, 40, 63]), tdc_dead_time=rnd.randrange(4))
    b = []
    for _ in range(n_ops):
        k = rnd.random()
        r, c, p = rnd.randrange(32), rnd.randrange(32), rnd.randrange(256)
        if k < 0.35:
            b.append(_prog(rnd.randint(0, 1), r, c, p))
        elif k < 0.55:
            b.append(_read(r, c, p))
        elif k < 0.65:  # unfinished stream, cancelled by the next non-compute command
            b.append((MODE_COMPUTE, r, c, p, False, rnd.random() < 0.5))
            b.append(_read(r, c, p))
        else:
            x = [rnd.randrange(256) if rnd.random() < 0.4 else None for _ in range(32)]
            if all(v is None for v in x):
                x[r] = p
            cols = None if rnd.random() < 0.3 else rnd.sample(range(32), rnd.randint(1, 6))
            b += _stream(x, cols)
    return Scenario("random_mixed", f"{n_ops} random operations, random parameters "
                    "(ceiling, targets, dead time)", cfg, b)


def scenario_wishbone_noise(seed=11, n_ops=120):
    """The X2 IP has two interfaces (950101a+). In direct mode (interface_sel = 0) random Wishbone traffic, including
    writes to the IP's address, must not change any direct-interface result: same commands, same golden results."""
    sc = scenario_random(seed, n_ops)
    return Scenario("wishbone_noise", "direct mode ignores random Wishbone traffic", sc.cfg, sc.beats,
                    plusargs=("+WBNOISE=1",))


def all_scenarios():
    return [scenario_directed(), scenario_binary_matmul(), scenario_zero_params(), scenario_random(),
            scenario_wishbone_noise()]


# ---------------------------------------------------------------- files
def write_vectors(path, sc):
    lines = ["CFG " + " ".join(str(v) for v in sc.cfg.as_list())]
    lines += ["B %d %d %d %d %d %d" % (m, r, c, p, int(l), int(a)) for m, r, c, p, l, a in sc.beats]
    Path(path).write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")


def write_results(path, results):
    Path(path).write_text("".join(f"R {x.mode} {x.col} {x.count} {int(x.last)}\n" for x in results),
                          encoding="ascii", newline="\n")


def parse_log(text):
    results, failures, done = [], [], None
    for line in text.splitlines():
        f = line.split()
        if not f:
            continue
        if f[0] == "R" and len(f) == 5:
            results.append(Result(int(f[1]), int(f[2]), int(f[3]), f[4] == "1"))
        elif f[0] == "F":
            failures.append(line[2:])
        elif f[0] == "DONE" and len(f) == 4:
            done = {"beats": int(f[1]), "results": int(f[2]), "cycles": int(f[3])}
    return results, failures, done


def compare(sc, sim_text, golden_cls=X2Golden):
    expected = sc.expected(golden_cls)
    actual, failures, done = parse_log(sim_text)
    mism = []
    for i, (e, a) in enumerate(zip(expected, actual)):
        if e != a:
            mism.append({"index": i, "expected": _fmt(e), "simulated": _fmt(a)})
    if len(expected) != len(actual):
        mism.append({"index": min(len(expected), len(actual)),
                     "expected": f"{len(expected)} results", "simulated": f"{len(actual)} results"})
    problems = list(failures)
    if done is None:
        problems.append("simulation log has no DONE line (crashed or timed out?)")
    elif done["beats"] != len(sc.beats):
        problems.append(f"bench sent {done['beats']} of {len(sc.beats)} beats")
    numeric = None
    if sc.numeric_check:
        numeric = _numeric(sc, actual)
    ok = not mism and not problems and (numeric is None or numeric["ok"])
    return {"scenario": sc.name, "purpose": sc.purpose, "pass": ok,
            "beats": len(sc.beats), "expected_results": len(expected), "simulated_results": len(actual),
            "mismatches": mism[:20], "mismatch_count": len(mism), "bench_problems": problems,
            "cycles": done["cycles"] if done else None, "numeric_check": numeric}


def _numeric(sc, actual):
    """Independent check: simulated COMPUTE counts equal x @ W computed with plain Python."""
    comp = [x.count for x in actual if x.mode == MODE_COMPUTE]
    want = [v for row in sc.numeric_check["expect"] for v in row]
    return {"what": "simulated COMPUTE counts == x @ W", "ok": comp == want,
            "vectors": len(sc.numeric_check["xs"]), "values": len(want), "max_value": max(want)}


def _fmt(r):
    return f"{MODE_NAMES[r.mode]} col={r.col} count={r.count} last={int(r.last)}"
