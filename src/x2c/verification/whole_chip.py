"""The simulated chip, fast enough for a whole model (verification/whole_model runs one on it).

The slow simulation (verification/chip_run, in Icarus Verilog) computes about a thousand clocks of the chip per second, and one picture
through YOLO26n takes the chip about 20 billion. Here the same chip is computed in another way (hardware/verify/whole_chip.cpp):
  fabric      the chip's own fabric Verilog with the bitstream's configuration bits in it, as in the slow simulation (fabric_sim.bake). Yosys
              turns it into single gates, registers and memories. A gate works on one bit and a processor on 256 at once: every signal
              holds the bits of 256 chips, so one pass over the gates is one clock of 256 chips
  crossbars   a copy of the chip team's crossbar as the eFPGA sees it, clock by clock
  the board   the steps of the replay test bench at the chip's pins
Two checks say if it may stand for the real parts:
  same_as_slow   one program on both simulations: every event at the pins and at the crossbars must have the same value at the same clock
  written        every word of the weights file through the Wishbone port of the chip team's own crossbar Verilog (Verilator): the cells
                 it then holds are the cells that this simulation computes with; and it computes once after every load
Simulation of the digital design; not timing-annotated, NOT silicon."""
import ctypes
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from x2c.paths import ROOT

LANES = 256                                  # chips at once: the bits of one AVX2 register
SOURCE = ROOT / "hardware" / "verify" / "whole_chip.cpp"
PORT = (ROOT / "hardware" / "verify" / "crossbar_port.sv", ROOT / "hardware" / "verify" / "crossbar_port.cpp")
TOP = "chip"
# Yosys' gates as C++ on rows of bits
GATES = {"$_AND_": ("A & B", "AB"), "$_OR_": ("A | B", "AB"), "$_XOR_": ("A ^ B", "AB"), "$_NOT_": ("~A", "A"), "$_BUF_": ("A", "A"), "$_ANDNOT_": ("A & ~B", "AB"), "$_ORNOT_": ("A | ~B", "AB"),
         "$_NAND_": ("~(A & B)", "AB"), "$_NOR_": ("~(A | B)", "AB"), "$_XNOR_": ("~(A ^ B)", "AB"), "$_MUX_": ("A ^ ((A ^ B) & S)", "ABS")}
HEAD = """// written by x2c (verification/whole_chip.py): the configured fabric as gates, registers and memories, one row of LANES bits per signal
#include <cstdint>
#include <cstring>
typedef uint64_t V __attribute__((vector_size(LANES / 8)));
static const V ZERO = V{}, ONES = ~V{};
static inline bool any(const V& v) { uint64_t r = 0; for (int i = 0; i < LANES / 64; i++) r |= v[i]; return r != 0; }
"""
MEMORY = """
// a memory is read again only when its address or its contents have changed. All chips have their own contents and their own address
template <int BITS, int GROUP> static inline void read(State& s, const V* a) {
  if (s.known[GROUP]) { V d = ZERO; for (int i = 0; i < BITS; i++) d |= a[i] ^ s.at[GROUP][i]; if (!any(d)) return; }
  for (int i = 0; i < BITS; i++) s.at[GROUP][i] = a[i];
  s.known[GROUP] = true;
  V one[1 << BITS]; one[0] = ONES;                                   // one[j]: which chips read word j
  for (int i = 0; i < BITS; i++) for (int j = (1 << i) - 1; j >= 0; j--) { one[j | 1 << i] = one[j] & a[i]; one[j] = one[j] & ~a[i]; }
  for (const int* r = READERS[GROUP]; *r >= 0; r++) for (int b = 0; b < WIDTH; b++) {
    V v = ZERO; for (int j = 0; j < (1 << BITS) && j < DEPTH; j++) v |= one[j] & s.mem[MEMORY_OF[*r]][j][b];
    s.rd[*r][b] = v;
  }
}
static inline bool write(State& s, int m, int bits, int width, const V& on, const V* a, const V* w) {
  if (!any(on)) return false;
  for (int j = 0; j < (1 << bits) && j < DEPTH; j++) {
    V hit = on; for (int i = 0; i < bits; i++) hit &= (j >> i & 1) ? a[i] : ~a[i];
    if (any(hit)) for (int b = 0; b < width; b++) s.mem[m][j][b] ^= (s.mem[m][j][b] ^ w[b]) & hit;
  }
  for (int r = 0; r < N_READ; r++) if (MEMORY_OF[r] == m) s.known[GROUP_OF[r]] = false;
  return true;
}
"""


class CannotBuild(Exception):
    """A tool is missing or refuses: said in CHECKS.md, never counted as right."""


# ---------------------------------------------------------------- the fabric as C++
def _yosys(fabric, chip, work):
    """The configured fabric (Verilog) as a file of gates, D flip-flops and memories."""
    script = f"""read_verilog -sv {fabric} {chip}
hierarchy -top {TOP}
proc
setattr -mod -unset keep_hierarchy
flatten
opt_expr -full
opt_clean -purge
opt -full
memory_collect
opt_clean -purge
alumacc
techmap
simplemap
opt -full
dfflegalize -cell $_DFF_P_ x
opt_expr
opt_merge
opt_clean -purge
abc -g AND,OR,XOR,ANDNOT,ORNOT,MUX
opt_clean -purge
check -assert
write_json {work / 'gates.json'}
"""
    (work / "gates.ys").write_text(script)
    r = subprocess.run(["yosys", "-q", "-l", str(work / "gates.log"), str(work / "gates.ys")], capture_output=True, text=True)
    if r.returncode:
        raise CannotBuild(f"Yosys: {(r.stdout + r.stderr).strip()[-300:]}")
    return json.loads((work / "gates.json").read_text())["modules"][TOP]


def to_cpp(module, clock="clk"):
    """The gates as C++: struct State (registers, memories), outputs(state, pins, out) and edge(state, pins): one rising clock edge, true if anything moved."""
    pins = {d: [(n, p["bits"]) for n, p in module["ports"].items() if p["direction"] == d] for d in ("input", "output")}
    if [d for d in {p["direction"] for p in module["ports"].values()} if d not in pins]:
        raise CannotBuild("the fabric has a port that is both input and output")
    clk = dict(pins["input"])[clock][0]
    at, start = {}, {}
    for d in ("input", "output"):
        k = 0
        for n, bits in pins[d]:
            start[n] = k
            for i, b in enumerate(bits):
                if d == "input":
                    at[b] = f"in[{k + i}]"
            k += len(bits)
    made, registers, memories, readers = {}, [], [], []                      # made: net -> how it is computed
    for name, c in module["cells"].items():
        kind, k = c["type"], c["connections"]
        if kind in GATES:
            made[k["Y"][0]] = (kind, [k[p][0] for p in GATES[kind][1]])
        elif kind == "$_DFF_P_":
            if k["C"] != [clk]:
                raise CannotBuild(f"register {name} has another clock than {clock}")
            at[k["Q"][0]] = f"s.ff[{len(registers)}]"
            registers.append(k["D"][0])
        elif kind == "$mem_v2":
            p = {a: int(v, 2) if v and set(v) <= {"0", "1"} else v for a, v in c["parameters"].items()}
            if p["RD_CLK_ENABLE"] or p["WR_PORTS"] != 1 or not p["WR_CLK_ENABLE"] or not p["WR_CLK_POLARITY"] or k["WR_CLK"] != [clk] or len(set(k["WR_EN"])) != 1:
                raise CannotBuild(f"memory {name} is of a kind that this simulation does not know")
            bits, width = len(k["WR_ADDR"]), p["WIDTH"]
            for r in range(p["RD_PORTS"]):
                for i, b in enumerate(k["RD_DATA"][r * width:(r + 1) * width]):
                    made[b] = ("read", len(readers), i)
                readers.append((len(memories), tuple(k["RD_ADDR"][r * bits:(r + 1) * bits])))
            memories.append({"size": p["SIZE"], "width": width, "on": k["WR_EN"][0], "at": k["WR_ADDR"], "data": k["WR_DATA"]})
        elif kind != "$scopeinfo":
            raise CannotBuild(f"cell {kind}: this simulation does not know it")
    groups = defaultdict(list)                                               # memories that are read at the same address: looked up together
    for r, (_, address) in enumerate(readers):
        groups[address].append(r)
    order, group_of = list(groups), {r: g for g, rs in enumerate(groups.values()) for r in rs}
    ref = lambda b: "ONES" if b == "1" else "ZERO" if isinstance(b, str) else at.get(b, f"n{b}")                                 # noqa: E731  (x and z: 0)

    def lines(wanted):
        """What has to be computed, in order, to know these nets."""
        out, state, read = [], {}, set()
        for t in wanted:
            stack = [(t, False)]
            while stack:
                b, back = stack.pop()
                if isinstance(b, str) or b in at or state.get(b) == 2:
                    continue
                if b not in made:
                    raise CannotBuild(f"net {b} of the fabric is driven by nothing")
                how = made[b]
                if not back:
                    if state.get(b) == 1:
                        raise CannotBuild("the fabric's logic has a loop")
                    state[b] = 1
                    stack.append((b, True))
                    stack += [(x, False) for x in (readers[how[1]][1] if how[0] == "read" else how[1])]
                    continue
                state[b] = 2
                if how[0] == "read":
                    g = group_of[how[1]]
                    if g not in read:
                        read.add(g)
                        out.append(f"{{ const V a[] = {{{', '.join(map(ref, order[g]))}}}; read<{len(order[g])}, {g}>(s, a); }}")
                    out.append(f"const V n{b} = s.rd[{how[1]}][{how[2]}];")
                else:
                    form, names = GATES[how[0]]
                    out.append(f"const V n{b} = " + re.sub("[ABS]", lambda m: ref(how[1][names.index(m[0])]), form) + ";")
        return out
    n_in, n_out = (sum(len(b) for _, b in pins[d]) for d in ("input", "output"))
    width, depth = max((m["width"] for m in memories), default=1), max((m["size"] for m in memories), default=1)
    L = [HEAD, f"enum {{ N_FF = {len(registers)}, N_MEM = {max(1, len(memories))}, N_READ = {len(readers)}, N_GROUP = {len(order)}, N_IN = {n_in}, N_OUT = {n_out}, WIDTH = {width}, DEPTH = {depth} }};",
         "struct State { V ff[N_FF + 1], mem[N_MEM][DEPTH][WIDTH], rd[N_READ + 1][WIDTH], at[N_GROUP + 1][16]; bool known[N_GROUP + 1]; };",
         "static const int MEMORY_OF[] = {" + "".join(f"{m}, " for m, _ in readers) + "-1}, GROUP_OF[] = {" + "".join(f"{group_of[r]}, " for r in range(len(readers))) + "-1};",
         *(f"static const int READERS{g}[] = {{{', '.join(map(str, rs))}, -1}};" for g, rs in enumerate(groups.values())),
         "static const int* const READERS[] = {" + "".join(f"READERS{g}, " for g in range(len(order))) + "nullptr};", MEMORY]
    wanted = [b for _, bits in pins["output"] for b in bits]
    L += ["static void outputs(State& s, const V* in, V* out) {", *("  " + x for x in lines(wanted)), *(f"  out[{i}] = {ref(b)};" for i, b in enumerate(wanted)), "}"]
    wanted = [*registers, *(b for m in memories for b in (m["on"], *m["at"], *m["data"]))]
    L += ["static bool edge(State& s, const V* in) {", *("  " + x for x in lines(wanted)), "  const V d[] = {" + "".join(f"{ref(b)}, " for b in registers) + "ZERO}; V moved = ZERO; bool wrote = false;"]
    L += [f"  {{ const V a[] = {{{', '.join(map(ref, m['at']))}}}, w[] = {{{', '.join(map(ref, m['data']))}}}; wrote |= write(s, {i}, {len(m['at'])}, {m['width']}, {ref(m['on'])}, a, w); }}" for i, m in enumerate(memories)]
    L += ["  for (int i = 0; i < N_FF; i++) { moved |= d[i] ^ s.ff[i]; s.ff[i] = d[i]; }", "  return any(moved) || wrote;", "}"]
    L += [f"enum {{ {'I' if d == 'input' else 'O'}_{n} = {start[n]} }};" for d in ("input", "output") for n, _ in pins[d]]
    facts = {"gates": sum(v[0] != "read" for v in made.values()), "registers": len(registers), "memories": len(memories)}
    return "\n".join(L) + "\n", facts


def _compiler():
    for c in ("g++", "c++", "clang++"):
        if shutil.which(c):
            return c
    raise CannotBuild("no C++ compiler (g++) is on PATH")


def _processor():
    """What this computer's processor can do: the simulation is compiled for exactly that, so another computer builds its own."""
    try:
        return next(x for x in Path("/proc/cpuinfo").read_text().splitlines() if x.startswith(("flags", "Features")))
    except (OSError, StopIteration):
        return platform.machine()


def build(design, fabric, work, settings):
    """The fast chip for a design whose bitstream is baked into `fabric` (fabric_sim.bake). settings: (dead time, counter limit), what the
    bitstream tells the crossbars. Returns Chips. Everything is written to work/; built again only if something it is made of changed."""
    from x2c.verification import fabric_sim as FS
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(b"".join([Path(fabric).read_bytes(), SOURCE.read_bytes(), Path(__file__).read_bytes(), f"{LANES} {_processor()}".encode()])).hexdigest()
    lib, stamp, facts = work / f"whole_chip_{key[:12]}.so", work / "whole_chip.sha256", work / "whole_chip.json"
    if not (lib.is_file() and stamp.is_file() and stamp.read_text() == key and facts.is_file()):
        compiler = _compiler()
        if not shutil.which("yosys"):
            raise CannotBuild("yosys is not on PATH (OSS CAD Suite)")
        text, found = to_cpp(_yosys(fabric, FS.bare(design, fabric, work / "chip.v"), work))
        (work / "fabric.inc").write_text(text)
        r = subprocess.run([compiler, "-std=c++17", "-O2", "-march=native", "-shared", "-fPIC", f"-DLANES={LANES}", f'-DFABRIC="{work / "fabric.inc"}"', "-o", str(lib), str(SOURCE)], capture_output=True, text=True)
        if r.returncode:
            raise CannotBuild(f"{compiler}: {r.stderr.strip()[:300]}")
        facts.write_text(json.dumps(found))
        stamp.write_text(key)
        (work / "gates.json").unlink(missing_ok=True)                        # 4 MB that nobody reads
    return Chips(lib, settings, json.loads(facts.read_text()))


# ---------------------------------------------------------------- the chip, from Python
class _Settings(ctypes.Structure):
    _fields_ = [("dead", ctypes.c_int32), ("ceiling", ctypes.c_int32)]


class _Layer(ctypes.Structure):
    _fields_ = [(n, ctypes.c_int32) for n in ("inputs", "filters", "finish", "zo", "once")] + [(n, ctypes.c_void_p) for n in ("c", "M", "e", "table")]


LOAD = np.dtype([("block", "<i4"), ("n_rows", "<i4"), ("cells", "<u4", 32), ("row", "<i4", 32), ("input", "<i4", 32), ("filter", "<i4", 2), ("first", "<i4", 2), ("last", "<i4", 2)])
COMMAND = np.dtype([("op", "u1"), ("bytes", "u1"), ("arg", "u1"), ("data", "u1"), ("has_data", "u1"), ("pad", "u1", 3), ("arg_from", "<i4"), ("data_from", "<i4")])
THREADS = os.cpu_count() or 1


def _p(a):
    return None if a is None else a.ctypes.data_as(ctypes.c_void_p)


class Chips:
    """The compiled simulation. Every call starts with chips that are switched on and reset, their registers and memories holding anything before that."""

    def __init__(self, lib, settings, facts=None):
        self.lib, self.settings, self.facts = ctypes.CDLL(str(lib)), _Settings(*settings), facts or {}
        i32, i64, p = ctypes.c_int32, ctypes.c_int64, ctypes.c_void_p
        self.lib.replay.argtypes = [p, i64, _Settings, p, p, p, ctypes.c_char_p, p]
        self.lib.layer.argtypes = [ctypes.POINTER(_Layer), p, i32, p, i64, i64, i64, _Settings, ctypes.c_uint64, p, p, p, p]
        self.lib.program.argtypes = [p, i32, p, i32, i64, p, i32, p, i32, i32, _Settings, ctypes.c_uint64, p, p, p]
        if self.lib.lanes() != LANES:
            raise CannotBuild("the compiled simulation is for another number of chips")

    def _call(self, f, *a):
        why = ctypes.create_string_buffer(240)
        if f(*a, why):
            raise RuntimeError(f"the simulated chip stopped: {why.value.decode()}")

    def replay(self, words, recording=None):
        """A program of the replay test bench. Returns its answers and the clocks it took."""
        w = np.asarray(words, dtype=np.uint32)
        answers, n, clocks = np.zeros(len(w) + 1, dtype=np.int64), np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.int64)
        self._call(self.lib.replay, _p(w), len(w), self.settings, _p(answers), _p(n), _p(clocks), str(recording).encode() if recording else None)
        return answers[:int(n[0])].tolist(), int(clocks[0])

    def layer(self, loads, u, filters, numbers=None, pool=None):
        """A crossbar layer. loads: LOAD records in the file's order; u: (inputs, places) bytes for the crossbars; numbers: the step of
        efpga_numbers.json that finishes it (None: the eFPGA gives the sums). Returns (values (filters, places), clocks one chip needs)."""
        u, places = np.ascontiguousarray(u, dtype=np.uint8), u.shape[1]
        y, sums = (np.zeros((filters, places), dtype=np.int8), None) if numbers else (None, np.zeros((filters, places), dtype=np.int32))
        keep = [np.asarray(numbers[k], dtype=np.int64).astype(np.int32) for k in ("c", "M", "e")] + [np.roll(np.asarray(numbers["table"], dtype=np.int8), 128).copy()] if numbers else [None] * 4
        L = _Layer(u.shape[0], filters, int(bool(numbers)), numbers["zo"] if numbers else 0, int(numbers["once"]) if numbers else 0, *map(_p, keep))

        def one(cut):
            seed, (a, b, first, last) = cut
            spent = np.zeros(3, dtype=np.int64)
            self._call(self.lib.layer, ctypes.byref(L), _p(loads[a:b]), b - a, _p(u), places, first, last, self.settings, seed + 1, _p(y), _p(sums), _p(spent))
            return spent
        cuts = list(enumerate(shares(loads, places, 4 * THREADS if pool else 1)))
        spent = sum(pool.map(one, cuts) if pool else map(one, cuts))
        return (y if numbers else sums), int(spent[0])

    def program(self, setup, body, x, want, answers, pool=None):
        """An operation without crossbars: setup once, then body for each item. x: (inputs, items) bytes; want: the numbers of the answers to
        give back. Returns (answers (wanted, items), clocks one chip needs)."""
        items = x.shape[1]
        batches = -(-items // LANES)
        x = np.concatenate([x, np.repeat(x[:, :1], batches * LANES - items, axis=1)], axis=1)                    # chips without an item of their own do the first one again
        x = np.ascontiguousarray(x.reshape(len(x), batches, LANES).transpose(1, 0, 2), dtype=np.uint8)
        z, want = np.zeros((batches, len(want), LANES), dtype=np.int32), np.asarray(want, dtype=np.int32)

        def one(cut):
            seed, (a, b) = cut
            spent = np.zeros(3, dtype=np.int64)
            self._call(self.lib.program, _p(setup), len(setup), _p(body), len(body), b - a, _p(x[a:b]), x.shape[1], _p(want), len(want), answers, self.settings, seed + 1, _p(z[a:b]), _p(spent))
            return spent
        size = -(-batches // (4 * THREADS if pool else 1))
        cuts = list(enumerate((a, min(batches, a + size)) for a in range(0, batches, size)))
        spent = sum(pool.map(one, cuts) if pool else map(one, cuts))
        return z.transpose(1, 0, 2).reshape(len(want), -1)[:, :items], int(spent[0]) * items // (batches * LANES)


def shares(loads, places, count):
    """The work of a layer in about `count` parts: (first load, last load + 1, first place, last place + 1). A split sum stays in one part."""
    groups, begin, open_ = [], 0, set()
    for i, r in enumerate(loads):
        for k, last in zip(r["filter"].tolist(), r["last"].tolist()):
            if k >= 0:
                open_.discard(k) if last else open_.add(k)
        if not open_:
            groups.append((begin, i + 1))
            begin = i + 1
    size, cuts, begin = -(-len(loads) // min(count, max(1, len(groups)))), [], 0
    for _, end in groups:
        if end - begin >= size:
            cuts.append((begin, end))
            begin = end
    if begin < len(loads):
        cuts.append((begin, len(loads)))
    batches = -(-places // LANES)
    step = -(-batches // max(1, min(batches, -(-count // len(cuts))))) * LANES
    return [(a, b, p, min(places, p + step)) for a, b in cuts for p in range(0, places, step)]


# ---------------------------------------------------------------- may it stand for the real parts?
def _segments(recording):
    """The events of a recording (dataflow.listener), cut where weights were written: that takes other clocks in the two simulations."""
    out = [[]]
    with open(recording, encoding="utf-8") as f:
        for line in f:
            e = line.split()
            if e[0] != "W":
                out[-1].append((int(e[1]), e[0], *map(int, e[2:])))
            elif out[-1]:
                out.append([])
    return [sorted((e[0] - s[0][0], *e[1:]) for e in s) for s in out if s]


def same_as_slow(slow, fast):
    """Two recordings of one program: {"events", "same", "first_different"}. Same: the same event with the same value at the same clock (counted
    from the last time that weights were written)."""
    a, b, same, first = _segments(slow), _segments(fast), 0, None
    for i in range(max(len(a), len(b))):
        x, y = a[i] if i < len(a) else [], b[i] if i < len(b) else []
        if x == y:
            same += len(x)
            continue
        k = next((k for k, (e, f) in enumerate(zip(x, y)) if e != f), min(len(x), len(y)))
        same += k
        first = first or f"after {i} loads, event {k + 1}: slow {x[k] if k < len(x) else 'nothing'}, fast {y[k] if k < len(y) else 'nothing'} (clock, what, values)"
    return {"events": sum(map(len, a)), "same": same, "first_different": first, "ok": first is None and same > 0}


def port(work):
    """The chip team's crossbar as a program (Verilator), or CannotBuild."""
    from x2c.chip.flow import INPUT_FILES, ChipRepo
    _compiler()
    for tool in ("verilator", "make"):
        if not shutil.which(tool):
            raise CannotBuild(f"{tool} is not on PATH (OSS CAD Suite)")
    work, model = Path(work), Path(ChipRepo().path(INPUT_FILES["x2_behavioral"]))
    work.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(b"".join(p.read_bytes() for p in (model, *PORT))).hexdigest()
    exe, stamp = work / "obj" / "crossbar_port", work / "crossbar_port.sha256"
    if not (exe.is_file() and stamp.is_file() and stamp.read_text() == key):
        r = subprocess.run(["verilator", "--cc", "--exe", "--build", "-j", str(THREADS), "--timing", "--sched-zero-delay", "-O3", "-Wno-fatal", "-Wno-lint", "-Wno-style", "--timescale", "1ns/1ps",
                            "--top-module", "crossbar_port", "-CFLAGS", "-O2", "-MAKEFLAGS", "OPT_FAST=-O2", "-Mdir", str(work / "obj"), "-o", "crossbar_port", str(model), *map(str, PORT)], capture_output=True, text=True)
        (work / "verilator.log").write_text(r.stdout + r.stderr)
        if r.returncode or not exe.is_file():
            raise CannotBuild("Verilator: " + next((x for x in (r.stderr + r.stdout).splitlines() if "rror" in x), "no program came out")[:300])
        stamp.write_text(key)
    return exe


def written(weights, cells, work, crossbars=2):
    """The whole weights file through the Wishbone port of the chip team's own crossbar. cells: {load: the 32 x 32 cells that verification
    computes with}. Returns {"loads", "words", "answers_right", "loads_right", "sums", "sums_right", "clocks", "ok", "first_wrong"}."""
    from x2c.compiler.hardware_files import SETTINGS
    exe, work = port(work), Path(work)
    middle = sum((v & 0xFFFF) + (v >> 16) for v in SETTINGS[:2]) // 4 + 0xFF                       # between the levels of a written 1 and a written 0

    def one(b):
        r = subprocess.run([str(exe), str(weights), str(b), str(work / f"crossbar{b}.bin"), str(middle)], capture_output=True, text=True)
        found = dict(zip((w := r.stdout.split())[::2], map(int, w[1::2]))) if r.returncode == 0 else {}
        if not found:
            raise RuntimeError(f"the crossbar's Wishbone port, crossbar {b}: {(r.stdout + r.stderr).strip()[-300:] or 'stopped'}")
        return found, np.fromfile(work / f"crossbar{b}.bin", dtype=[("cells", "<u4", 32), ("inputs", "u1", 32), ("sums", "<u2", 32)])
    with ThreadPoolExecutor(crossbars) as pool:
        parts = list(pool.map(one, range(crossbars)))
    want = [np.stack([cells[n] for n in range(b, len(cells), crossbars)]).astype(np.uint8) for b in range(crossbars)]
    out = {"loads": len(cells), "words": sum(f["cells"] + f["settings"] for f, _ in parts), "cells": sum(f["cells"] for f, _ in parts), "answers_right": sum(f["right"] for f, _ in parts),
           "clocks": sum(f["clocks"] for f, _ in parts), "loads_right": 0, "sums": 0, "sums_right": 0, "first_wrong": None}
    for b, ((_, got), w) in enumerate(zip(parts, want)):
        n = min(len(got), len(w))
        held = np.unpackbits(got["cells"][:n].copy().view(np.uint8).reshape(n, 32, 4), axis=-1, bitorder="little")
        right = (held == w[:n]).all((1, 2)) if len(got) == len(w) else np.zeros(n, dtype=bool)
        sums = np.einsum("nr,nrc->nc", got["inputs"][:n].astype(np.int64), w[:n].astype(np.int64)) == got["sums"][:n]
        out["loads_right"] += int(right.sum())
        out["sums"] += sums.size
        out["sums_right"] += int(sums.sum())
        if out["first_wrong"] is None and not (right.all() and sums.all() and len(got) == len(w)):
            k = int(np.argmin(right & sums.all(1))) if n else 0
            out["first_wrong"] = f"load {k * crossbars + b} (crossbar {b}): " + (f"{len(got)} loads came out, the file has {len(w)}" if len(got) != len(w) else f"{int((held[k] != w[k]).sum())} cells and {int((~sums[k]).sum())} sums are wrong")
    out["ok"] = out["first_wrong"] is None and out["answers_right"] == out["cells"] > 0 and out["loads_right"] == out["loads"]
    for b in range(crossbars):
        (work / f"crossbar{b}.bin").unlink(missing_ok=True)
    return out
