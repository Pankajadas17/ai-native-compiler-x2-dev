"""
The frozen fabric profile, and what a mapping plan uses of it: resources, pins and how data crosses the pins (G19).

Frozen target (team spec, 2026-11-26): classic_fabric_reram from mole99/sky130-reram-fpga (SKY130), pinned to the commit
recorded in specifications/chip_profile.json. Budget: 2160 LUT4+FF logic cells, 36 I/O buffers, 36 RAM 32x4, 18 MACC
8x8/20, 2 ReRAM 32x32, 4 global buffers, 1 system reset. check_profile() proves the numbers parsed from the chip repo
are the same, so a changed fabric is noticed instead of silently used.

Pins: the 28 entries all[0]..all[27] in the example constraints.pcf are example assignments, NOT the I/O capacity (36)
and NOT a 28-bit bus. Clock, reset, enable and data lines all take physical I/O sites, so a plan counts every port of
the design that faces the pins, by role, and says how each data stream crosses them:
  parallel     every bit has its own pin, one transfer per word
  serialized   a word is sent in several beats over a narrower bus
  multiplexed  many values share one bus; select lines pick which one is on it

Where the numbers come from:
  logic cells, MACC, RAM, X2 blocks, GBUF ... measured per block from real chip builds (fabric_costs, summed = ESTIMATE)
  pins of the X2 engine ......................... parsed from the engine's Verilog ports (35), cross-checked with the
                                                  build's IOBUF count
  pins of the operators in the same design ...... parsed from hardware/designs/x2_engine2_ops.v, the engine with
                                                  requant, ReLU and add on its result path: the engine's 35 + op_sel
                                                  = 36 of 36 (its build measures the rest: x2c build --example
                                                  x2_engine2_ops)
  operators WITHOUT the engine .................. each standalone design keeps its own measured pins, so they add up
"""
import re
from pathlib import Path

from x2c import paths
from x2c.chip import fabric_costs

FROZEN = {
    "fabric": "classic_fabric_reram",
    "repo": "mole99/sky130-reram-fpga",
    "pdk": "sky130A",
    "resources": {"logic_cells": 2160, "pins": 36, "ram32x4": 36, "macc": 18, "x2_blocks": 2, "gbuf": 4, "sys_reset": 1},
    "pin_note": "constraints.pcf all[0]..all[27] are example pin assignments: not the I/O capacity (36 IOBUF sites) "
                "and not a 28-bit data bus. Clock, reset, control and data lines all use I/O sites.",
    "source": "team spec 2026-11-26; numbers re-derived from the chip repo by x2c chip profile (check_profile)",
}

ENGINE_FILE = paths.ROOT / "hardware" / "designs" / "x2_engine2_4bit.v"
ENGINE_MODULE = "x2_engine2_4bit"
OPS_FILE = paths.ROOT / "hardware" / "designs" / "x2_engine2_ops.v"
OPS_MODULE = "x2_engine2_ops"
OPERATORS = ("requant", "relu", "add")
OPS_STREAM = {"stream": "INT8 results out (operators)", "kind": "multiplexed", "bus": "acc_byte", "bus_bits": 8,
              "select": {"acc_sel": 4}, "positions": 16, "mode": "op_sel",
              "how": "op_sel = 1: the design reads the 4 bytes of accumulator acc_sel itself; acc_byte then carries one "
                     "INT8 result (requant, + ReLU, + residual: chosen by byte_sel) 4 clocks later"}

# How each data stream of the X2 engine crosses the pins (from the header of hardware/designs/x2_engine2.v).
# engine_protocol() checks every width here against the parsed ports, so a changed engine cannot drift silently.
ENGINE_STREAMS = [
    {"stream": "commands in (program cells, compute with an input slice)", "kind": "serialized", "bus": "cmd_data",
     "bus_bits": 12, "word_bits": 22, "beats": 2, "beat_select": "cmd_hi", "handshake": ["cmd_strobe", "cmd_ready"],
     "how": "a 22-bit command goes over the 12-bit bus in 2 strobes: low 12 bits, then a high beat with command bits "
            "21:12, the input slice bit and the block bit"},
    {"stream": "results out (accumulators)", "kind": "multiplexed", "bus": "acc_byte", "bus_bits": 8,
     "select": {"acc_sel": 4, "byte_sel": 2}, "positions": 64, "status": ["idle"], "clear": "acc_clear",
     "how": "acc_sel picks one of 2 banks x 8 accumulators, byte_sel one of its 4 bytes: 64 byte positions share 8 pins"},
]


# ---------------------------------------------------------------- frozen profile vs the chip repo
def check_profile(profile):
    """Differences between FROZEN and a chip profile parsed from the chip repo ([] = the same fabric and budget)."""
    errs = []
    fab = profile.get("fabric", {})
    if fab.get("name") != FROZEN["fabric"]:
        errs.append(f"fabric is '{fab.get('name')}', the frozen target is '{FROZEN['fabric']}'")
    parsed = {fabric_costs.NAMES.get(k, k): v for k, v in (fab.get("resources") or {}).items()}
    for k, want in FROZEN["resources"].items():
        if parsed.get(k) != want:
            errs.append(f"{k}: the chip repo gives {parsed.get(k)}, the frozen budget is {want}")
    io = profile.get("io", {})
    if io.get("iobuf_sites") is not None and io["iobuf_sites"] != FROZEN["resources"]["pins"]:
        errs.append(f"IOBUF sites {io['iobuf_sites']} != {FROZEN['resources']['pins']}")
    return errs


# ---------------------------------------------------------------- ports and their pins
_DECL = re.compile(r"^\s*(input|output|inout)\s+(?:wire\s+|reg\s+|logic\s+)?(?:\[\s*(\d+)\s*:\s*(\d+)\s*\]\s*)?(\w+)\s*$")
_NAME = re.compile(r"^\s*(\w+)\s*$")


def ports(text, module):
    """Ports of a Verilog-2001 module header -> [{name, direction, width, role}]. 'input wire a, b' gives b the same
    direction and width as a."""
    m = re.search(r"\bmodule\s+" + module + r"\b\s*(?:#\s*\(.*?\)\s*)?\((.*?)\)\s*;", text, re.S)
    if not m:
        raise ValueError(f"module {module}: header not found")
    header = re.sub(r"//[^\n]*", "", m.group(1))
    out, direction, width = [], None, 1
    for piece in header.split(","):
        d = _DECL.match(piece)
        if d:
            direction = d.group(1)
            width = abs(int(d.group(2)) - int(d.group(3))) + 1 if d.group(2) is not None else 1
            name = d.group(4)
        else:
            n = _NAME.match(piece)
            if not n or direction is None:
                if piece.strip():
                    raise ValueError(f"module {module}: cannot read port '{piece.strip()}'")
                continue
            name = n.group(1)
        out.append({"name": name, "direction": direction, "width": width, "role": role(name, direction)})
    if not out:
        raise ValueError(f"module {module}: no ports")
    return out


def role(name, direction):
    n = name.lower()
    if n in ("clk", "clock") or n.endswith("_clk"):
        return "clock"
    if n in ("rst", "reset", "rst_n", "resetn") or n.endswith("_rst"):
        return "reset"
    if n.endswith("_sel") or n.startswith("sel"):
        return "select"
    if n.endswith(("_data", "_in", "_byte", "_out")) or n in ("a", "b", "x", "y", "din", "dout", "q", "d"):
        return "data_in" if direction == "input" else "data_out"
    return "control"


def engine_ports(path=ENGINE_FILE):
    return ports(Path(path).read_text(encoding="utf-8"), ENGINE_MODULE)


def ops_ports(path=OPS_FILE):
    return ports(Path(path).read_text(encoding="utf-8"), OPS_MODULE)


def engine_protocol(port_list=None, streams=None):
    """ENGINE_STREAMS (or streams), checked against the design's real ports. Raises if a width or a name no longer matches."""
    port_list = port_list or engine_ports()
    w = {p["name"]: p["width"] for p in port_list}
    for s in (streams or ENGINE_STREAMS):
        names = {s["bus"]: s["bus_bits"], **s.get("select", {})}
        for extra in s.get("handshake", []) + s.get("status", []) + [s.get("beat_select"), s.get("clear"), s.get("mode")]:
            if extra:
                names.setdefault(extra, w.get(extra))
        for name, bits in names.items():
            if name not in w:
                raise ValueError(f"engine protocol: port '{name}' is not a port of {ENGINE_MODULE}")
            if bits is not None and w[name] != bits:
                raise ValueError(f"engine protocol: {name} is {w[name]} bits, the protocol says {bits}")
        if s["kind"] == "serialized" and s["beats"] * s["bus_bits"] < s["word_bits"]:
            raise ValueError(f"{s['stream']}: {s['beats']} beats x {s['bus_bits']} bits cannot carry {s['word_bits']} bits")
        if s["kind"] == "multiplexed" and 2 ** sum(s["select"].values()) != s["positions"]:
            raise ValueError(f"{s['stream']}: select lines give {2 ** sum(s['select'].values())} positions, not {s['positions']}")
    return [dict(s) for s in (streams or ENGINE_STREAMS)]


def _by_role(port_list):
    out = {}
    for p in port_list:
        out[p["role"]] = out.get(p["role"], 0) + p["width"]
    return dict(sorted(out.items()))


def io_plan(blocks, costs=None):
    """Pins the design holding these blocks needs, by role, and how each stream crosses them."""
    budget = FROZEN["resources"]["pins"]
    if "x2_engine" in blocks:
        with_ops = any(b in OPERATORS for b in blocks) and OPS_FILE.is_file()
        pl = ops_ports() if with_ops else engine_ports()
        used = sum(p["width"] for p in pl)
        design = "engine_ops" if with_ops else "x2_engine"
        measured = ((costs or {}).get("blocks", {}).get(design, {}).get("used") or {}).get("pins")
        protocol = engine_protocol(pl, ENGINE_STREAMS + ([OPS_STREAM] if with_ops else []))
        return {"used": used, "budget": budget, "free": budget - used, "fits": used <= budget,
                "ports": pl, "by_role": _by_role(pl), "protocol": protocol,
                "design": OPS_MODULE if with_ops else ENGINE_MODULE,
                "operators": {b: 0 for b in blocks if b != "x2_engine"},
                "build_cross_check": {f"iobuf_used_in_{design}_build": measured,
                                      "same": measured is None or measured == used},
                "basis": ("pins parsed from x2_engine2_ops.v: the engine with the operators on its result path "
                          "(the engine's 35 + op_sel)") if with_ops else "engine pins parsed from its Verilog ports"}
    costs = costs or fabric_costs.load()
    per, unknown = {}, []
    for b in blocks:
        c = costs.get("blocks", {}).get(b, {})
        pins = (c.get("used") or {}).get("pins") if c.get("status") == "measured" else None
        if pins is None:
            unknown.append(b)
        else:
            per[b] = pins
    used = sum(per.values())
    return {"used": used, "budget": budget, "free": budget - used, "fits": used <= budget and not unknown,
            "operators": per, "unknown": unknown, "protocol": [],
            "basis": "no X2 engine: each operator keeps the pins of its own measured design, so they add up (parallel)"}


# ---------------------------------------------------------------- which blocks a plan needs
NO_LOGIC_OPS = {"flatten": "addressing only: no logic on the fabric"}


def blocks_for_plan(g, targets):
    """{node: target} -> (blocks, uncosted). blocks: measured eFPGA designs the plan needs, each once (time-shared);
    uncosted: eFPGA nodes no measured block implements (listed, never guessed)."""
    from x2c.compiler.ir import MATRIX_OPS
    need, uncosted = [], []
    for n in g.nodes:
        t = targets.get(n.name)
        if t == "x2" and n.op in MATRIX_OPS:
            need += ["x2_engine", "requant"]       # every X2 layer: engine accumulates, requant back to INT8
        elif t == "efpga":
            if n.op == "add":
                need.append("add")
            elif n.op in NO_LOGIC_OPS:
                continue
            elif n.op == "shape_preserving" and (n.attrs or {}).get("kind") == "relu":
                need.append("relu")
            else:
                kind = (n.attrs or {}).get("kind")
                why = ("SiLU: no eFPGA block yet (only ReLU is built)" if kind == "silu"
                       else f"{kind} pooling: no eFPGA block yet" if n.op == "pool" and kind
                       else f"{kind}: no eFPGA block yet" if kind
                       else f"{(n.attrs or {}).get('source_op')}: no eFPGA block yet" if n.op == "other"
                       else {"shape_preserving": "norm / activation: kind not recorded in the artifact (ReLU would be 'relu')",
                             "pool": "no pooling block has been built yet"}.get(n.op, "no measured eFPGA block for this op yet"))
                uncosted.append({"node": n.name, "op": n.op, "why": why})
    return list(dict.fromkeys(need)), uncosted


def efpga_view(g, targets, costs=None):
    """What the plan uses of the frozen fabric: resources (measured blocks, summed), pins by role and the transfer
    protocol of each stream, and the nodes no measured block covers."""
    costs = costs or fabric_costs.load()
    blocks, uncosted = blocks_for_plan(g, targets)
    est = fabric_costs.estimate(blocks, costs) if blocks else {"used": {}, "over": {}, "missing_blocks": [], "fits": True}
    budget = dict(FROZEN["resources"])
    used = {k: v for k, v in est["used"].items() if k != "pins"}
    over = {k: f"{v} > {budget[k]}" for k, v in used.items() if k in budget and v > budget[k]}
    pins = io_plan(blocks, costs) if blocks else {"used": 0, "budget": budget["pins"], "free": budget["pins"],
                                                  "fits": True, "protocol": [], "basis": "no eFPGA blocks"}
    if not pins["fits"] and pins["used"] > budget["pins"]:
        over["pins"] = f"{pins['used']} > {budget['pins']}"
    return {"fabric": FROZEN["fabric"], "blocks": blocks, "used": used, "budget": budget, "over": over,
            "pins": pins, "missing_blocks": est.get("missing_blocks", []), "uncosted_nodes": uncosted,
            "fits": not over and not est.get("missing_blocks") and pins["fits"],
            "complete": not uncosted and not est.get("missing_blocks"),
            "basis": est.get("basis", "") + "; budget = frozen fabric profile"}


def summary_line(v):
    u, b = v["used"], v["budget"]
    parts = [f"{k} {u[k]}/{b[k]}" for k in ("logic_cells", "macc", "ram32x4", "x2_blocks", "gbuf") if k in u]
    p = v["pins"]
    line = (f"eFPGA: {', '.join(v['blocks']) or 'no blocks'} | " + ", ".join(parts)
            + f" | pins {p['used']}/{p['budget']}" + (f" ({p['free']} free)" if p.get("free") is not None else "")
            + f" | fits: {'yes' if v['fits'] else 'NO'}")
    if v["over"]:
        line += " | over: " + ", ".join(f"{k} {x}" for k, x in v["over"].items())
    if v["uncosted_nodes"]:
        line += f" | not costed: {len(v['uncosted_nodes'])} node(s)"
    return line
