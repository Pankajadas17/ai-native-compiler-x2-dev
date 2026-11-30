"""Merged modules: fabric_profile, fabric_costs, fabric_budget."""
import json
import re
import sys
import time
from collections import Counter
from collections import OrderedDict
from pathlib import Path
from x2c import paths
from x2c.chip.flow import ChipRepo
from x2c.chip.flow import INPUT_FILES


# ====================================================================================================
# fabric_profile: Build the chip profile from the chip repo's own files.
# ====================================================================================================

SCHEMA = "bm_verif.chip_profile/1"
X2_PRIMITIVE = "RERAM_CIM_32x32"
_TILE = re.compile(r"^#Tile_X(\d+)Y(\d+)\s*$")


# ---------------------------------------------------------------- BEL database
def parse_bels(text):
    """bel.txt rows: site,X,Y,letter,TYPE,ports... ; '#Tile_XnYm' comment per tile."""
    counts, sites, xs, ys = Counter(), {}, set(), set()
    for line in text.splitlines():
        m = _TILE.match(line)
        if m:
            xs.add(int(m.group(1)))
            ys.add(int(m.group(2)))
            continue
        if not line or line.startswith("#"):
            continue
        f = line.split(",")
        if len(f) < 5 or not f[4]:
            continue
        counts[f[4]] += 1
        sites.setdefault(f[4], []).append(f"{f[0]}/{f[3]}")
    if not xs:
        raise ValueError("bel.txt: no '#Tile_XnYm' lines found")
    return {"resources": dict(sorted(counts.items())), "sites": sites,
            "grid": {"columns": max(xs) + 1, "rows": max(ys) + 1}}


def parse_bel_cfg(text, bel_type):
    """CFG entries of the FIRST BEL of bel_type in bel.v2.txt -> (n_bits, {field: width})."""
    inside, cfg = False, []
    for line in text.splitlines():
        if line.startswith("BelBegin,"):
            inside = line.split(",")[3] == bel_type
            continue
        if inside and line.startswith("BelEnd"):
            break
        if inside and line.startswith("CFG,"):
            cfg.append(line.split(",", 1)[1])
    if not cfg:
        raise ValueError(f"bel.v2.txt: no CFG entries for {bel_type}")
    widths = Counter(re.sub(r"\[\d+\]$", "", c) for c in cfg)
    return len(cfg), dict(sorted(widths.items()))


# ---------------------------------------------------------------- pin file
def parse_pcf(text):
    """set_io NAME SITE lines, grouped by the comment heading above them."""
    groups, heading = OrderedDict(), "ungrouped"
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("#"):
            heading = line.lstrip("#").strip() or heading
            continue
        parts = line.split()
        if len(parts) == 3 and parts[0] == "set_io":
            groups.setdefault(heading, OrderedDict())[parts[1]] = parts[2]
    if not groups:
        raise ValueError("constraints.pcf: no set_io lines")
    return groups


# ---------------------------------------------------------------- Verilog primitive
_PORT = re.compile(r"^\s*(?:\(\*.*?\*\)\s*)?(input|output|inout)\s+(?:wire\s+|logic\s+)?(?:\[[^\]]+\]\s*)?(\w+)", re.M)
_PARAM = re.compile(r"parameter\s+(?:\w+\s+)?\[\s*(\d+)\s*:\s*(\d+)\s*\]\s*(\w+)")


def parse_primitive(text, module):
    m = re.search(r"module\s+" + module + r"\b(.*?)\bendmodule", text, re.S)
    if not m:
        raise ValueError(f"module {module} not found")
    body = re.sub(r"//[^\n]*", "", m.group(1))
    ports = [(d, n) for d, n in _PORT.findall(body)]
    params = {n: int(hi) - int(lo) + 1 for hi, lo, n in _PARAM.findall(body)}
    if not ports:
        raise ValueError(f"module {module}: no ports parsed")
    return ports, params


def group_buses(ports):
    """MODE0, MODE1 -> MODE width 2. Single wires stay as they are. Checks bits are contiguous."""
    bits, single = {}, OrderedDict()
    for d, n in ports:
        m = re.match(r"^([A-Z_]+?)(\d+)$", n)
        if m:
            bits.setdefault(m.group(1), (d, []))[1].append(int(m.group(2)))
        else:
            single[n] = d
    buses = OrderedDict()
    for base, (d, idx) in bits.items():
        if sorted(idx) != list(range(len(idx))):
            raise ValueError(f"bus {base}: bits {sorted(idx)} are not 0..n-1")
        buses[base] = {"direction": d, "width": len(idx)}
    return buses, single


# ---------------------------------------------------------------- behavioral model
def parse_behavioral(text, module="sky130_bmlabs_reram__cim32x32"):
    m = re.search(r"module\s+" + module + r"\s*#\((.*?)\)\s*\(", text, re.S)
    params = {}
    if m:
        for name, value in re.findall(r"parameter\s+[^=]*?(\w+)\s*=\s*([^,\n]+)", m.group(1)):
            params[name] = _verilog_int(value.strip())
    modes = {name: int(v, 2) for name, v in
             re.findall(r"localparam\s+logic\s*\[1:0\]\s*MODE_(\w+)\s*=\s*2'b([01]{2})", text)}
    fmt = None
    fm = re.search(r"Data format is\s*\{([^}]*)\}", text)
    if fm:
        fmt = []
        for field in fm.group(1).split(","):
            g = re.match(r"\s*(\w+)\s*\[(\d+):(\d+)\]", field)
            if g:
                fmt.append({"field": g.group(1), "width": int(g.group(2)) - int(g.group(3)) + 1})
    return {"module": module, "parameters": params, "modes": dict(sorted(modes.items(), key=lambda kv: kv[1])),
            "result_format_msb_first": fmt}


def _verilog_int(s):
    m = re.match(r"(\d+)'([bhd])([0-9a-fA-F_]+)$", s)
    if m:
        return int(m.group(3).replace("_", ""), {"b": 2, "h": 16, "d": 10}[m.group(2)])
    try:
        return int(s)
    except ValueError:
        return s


# ---------------------------------------------------------------- the profile
def build_chip_profile(repo=None):
    repo = repo if isinstance(repo, ChipRepo) else ChipRepo(repo)
    bels = parse_bels(repo.read_text(INPUT_FILES["bels"]))
    n_cfg, cfg_fields = parse_bel_cfg(repo.read_text(INPUT_FILES["bels_v2"]), X2_PRIMITIVE)
    pins = parse_pcf(repo.read_text(INPUT_FILES["pins"]))
    ports, prim_params = parse_primitive(repo.read_text(INPUT_FILES["x2_primitive"]), X2_PRIMITIVE)
    buses, single = group_buses(ports)
    behav = parse_behavioral(repo.read_text(INPUT_FILES["x2_behavioral"]))

    general = pins.get("All I/Os", OrderedDict())
    io_sites = bels["sites"].get("IOBUF", [])
    x2_sites = bels["sites"].get(X2_PRIMITIVE, [])
    profile = {
        "schema": SCHEMA,
        "status": "derived_from_chip_repo",
        "source": repo.provenance(),
        "fabric": {
            "name": "classic_fabric_reram",
            "grid": bels["grid"],
            "resources": bels["resources"],
        },
        "io": {
            "iobuf_sites": len(io_sites),
            "iobuf_site_list": io_sites,
            "general_pins": list(general),
            "general_pin_sites": dict(general),
            "other_pin_groups": {k: dict(v) for k, v in pins.items() if k != "All I/Os"},
        },
        "x2": {
            "primitive": X2_PRIMITIVE,
            "count": bels["resources"].get(X2_PRIMITIVE, 0),
            "sites": x2_sites,
            "rows": 2 ** buses["ROW_INDEX"]["width"],
            "cols": 2 ** buses["COL_INDEX"]["width"],
            "rows_cols_basis": "2 ** width(ROW_INDEX), 2 ** width(COL_INDEX) in the Yosys primitive",
            "pwm_bits": buses["PWM_DATA"]["width"],
            "result_bits": buses["RESULT_DATA"]["width"],
            "buses": buses,
            "single_wires": single,
            "parameters": prim_params,
            "config_bits_per_block": n_cfg,
            "config_fields": cfg_fields,
            "behavioral_model": behav,
        },
        "not_in_repo": [
            "INT8 activation/weight -> PWM value and count -> output scaling (team answer needed)",
            "meaning of the eight X2 parameters (TARGET_SET1 ... TDC_DEAD_TIME) as numbers to choose",
            "analog effects: the behavioral model says they are not simulated",
        ],
    }
    _self_check(profile)
    return profile


def _self_check(p):
    """Cross-checks between independent files; raise if the repo disagrees with itself."""
    x2 = p["x2"]
    errors = []
    if x2["count"] != len(x2["sites"]):
        errors.append("X2 count != number of X2 sites")
    if set(x2["config_fields"]) != set(x2["parameters"]):
        errors.append(f"bitstream CFG fields {sorted(x2['config_fields'])} != primitive parameters {sorted(x2['parameters'])}")
    elif any(x2["config_fields"][k] != x2["parameters"][k] for k in x2["parameters"]):
        errors.append("bitstream CFG widths != primitive parameter widths")
    if x2["config_bits_per_block"] != sum(x2["parameters"].values()):
        errors.append("X2 config bits != sum of parameter widths")
    fmt = x2["behavioral_model"]["result_format_msb_first"]
    if fmt and sum(f["width"] for f in fmt) != x2["result_bits"]:
        errors.append("behavioral result format width != primitive RESULT_DATA width")
    io_sites = set(p["io"]["iobuf_site_list"])
    for group in [p["io"]["general_pin_sites"]] + list(p["io"]["other_pin_groups"].values()):
        bad = sorted(n for n, site in group.items() if site not in io_sites)
        if bad:
            errors.append(f"pins on non-IOBUF sites: {bad}")
    if errors:
        raise ValueError("chip repo is inconsistent: " + "; ".join(errors))


# ====================================================================================================
# fabric_costs: Measured eFPGA cost of each building block A1 can place on the fabric, taken from real chip builds
# ====================================================================================================

ROOT = paths.ROOT
OUT = ROOT / "specifications" / "fabric_costs.json"
BLOCKS = {                       # what the eFPGA can host -> the design that implements it (built and checked)
    "x2_engine": "x2_engine2_4bit",              # both X2 blocks, 4-bit cells, 3-stage read pipeline
    "relu": "chain_relu8",                       # ReLU / ReLU6 clamp on INT8
    "add": "chain_add8_sat",                     # residual add, saturating INT8
    "requant": "chain_requant_i32_i8",           # int32 accumulator -> int8 (multiplier, shift, zero point)
    "engine_ops": "x2_engine2_ops",              # engine + requant + relu + add in ONE design (36 pins): measured together
    "engine_rqrelu": "x2_engine2_rqrelu",        # engine + requant + relu (no add) in one design (36 pins)
    "engine_epi": "x2_engine2_epi1",             # 1-bit engine + the conv epilogue (requant + SiLU table), 36 pins
                                                 # (with the 4-bit engine: 2601/2160 cells, does not fit)
}
COMBINED = (("engine_ops", ("requant", "relu", "add")), ("engine_rqrelu", ("requant", "relu")))
OPERATORS = ("requant", "relu", "add")
ADDITIVE = ("FABULOUS_LC", "MACC_8x8_20", "RAM_32x4_2R_1W", "RERAM_CIM_32x32", "SYS_RESET")
NAMES = {"FABULOUS_LC": "logic_cells", "IOBUF": "pins", "MACC_8x8_20": "macc", "RAM_32x4_2R_1W": "ram32x4",
         "RERAM_CIM_32x32": "x2_blocks", "GBUF": "gbuf", "SYS_RESET": "sys_reset"}


def _fmax(design_dir):
    pnr = design_dir / "pnr.log"
    if not pnr.is_file():
        return None
    from x2c.verification.chain import final_timing
    t = final_timing(pnr.read_text(errors="replace"))
    return min((v["fmax_mhz"] for v in t.values()), default=None)


def measure(root=ROOT):
    """Costs from chip_build/; None for a block whose build is missing or failed."""
    root = Path(root)
    out, budget = {}, {}
    for block, design in BLOCKS.items():
        d = root / "chip_build" / design
        rep = d / "flow_report.json"
        if not rep.is_file():
            out[block] = {"design": design, "status": "not built", "how": f"Ubuntu: x2c build --example {design}"
                          if not design.startswith("chain_") else f"Ubuntu: x2c chain --op {design[6:]} --target chip --runner native"}
            continue
        r = json.loads(rep.read_text(encoding="utf-8"))
        u = r.get("utilisation") or {}
        if r.get("status") != "ok" or not u:
            out[block] = {"design": design, "status": f"build {r.get('status')}"}
            continue
        for k, v in u.items():
            if isinstance(v, dict) and v.get("available") is not None:
                budget[NAMES.get(k, k)] = v["available"]
        out[block] = {"design": design, "status": "measured",
                      "used": {NAMES.get(k, k): v.get("used") for k, v in u.items() if isinstance(v, dict)},
                      "fmax_mhz": _fmax(d),
                      "timing": None if _fmax(d) is not None else "combinational block (no clocked path in nextpnr's report)",
                      "built": time.strftime("%Y-%m-%d", time.localtime(rep.stat().st_mtime))}
    return {"source": "chip_build/<design>/flow_report.json + pnr.log (nextpnr's model of the chip, not silicon)",
            "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "budget": budget, "blocks": out}


def load(root=ROOT):
    """Per block: the fresh measurement where chip_build/ has a successful build of it, else the stored table's value
    (specifications/fabric_costs.json). A machine with only some designs built (or a copy where the tests built a
    few) keeps the known costs of the rest instead of losing them."""
    m = measure(root)
    p = Path(root) / "specifications" / "fabric_costs.json"
    stored = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None
    measured = {k: b for k, b in m["blocks"].items() if b.get("status") == "measured"}
    if stored is None:
        return m
    if not measured:
        return stored
    blocks = {**m["blocks"], **stored.get("blocks", {}), **measured}
    return {**stored, "source": "chip_build/ where a block is built (nextpnr's model), else the stored table",
            "budget": {**stored.get("budget", {}), **m["budget"]}, "blocks": blocks,
            "measured_blocks": sorted(measured)}


def estimate(blocks, costs=None):
    """Resource use of one design holding these blocks (each once, time-shared) and whether it fits the budget."""
    costs = costs or load()
    ops = set(blocks) - {"x2_engine", "engine_ops", "engine_rqrelu", "engine_epi"}
    if "x2_engine" in blocks and ops <= set(OPERATORS):
        for name, holds in COMBINED:                                   # a real combined design that holds them all
            combined = costs["blocks"].get(name) or {}
            if ops <= set(holds) and combined.get("status") == "measured":
                used = {k: v for k, v in combined["used"].items() if v is not None}
                budget = costs.get("budget", {})
                over = {k: f"{v} > {budget[k]}" for k, v in used.items() if k in budget and v > budget[k]}
                return {"blocks": list(blocks), "used": used, "budget": budget, "fits": not over, "over": over,
                        "missing_blocks": [], "fmax_upper_bound_mhz": combined.get("fmax_mhz"),
                        "basis": f"MEASURED: {combined['design']} (engine + {' + '.join(holds)} in one design, built on the chip)"}
    total, fmax, missing = {}, [], []
    for b in [x for x in blocks if x != "engine_ops"]:
        c = costs["blocks"].get(b)
        if not c or c.get("status") != "measured":
            missing.append(b)
            continue
        for k, v in c["used"].items():
            if v is None:
                continue
            raw = {n: r for r, n in NAMES.items()}.get(k, k)
            if raw in ADDITIVE:
                total[k] = total.get(k, 0) + v
            elif k == "pins":
                total[k] = c["used"][k] if b == "x2_engine" or "pins" not in total else total[k]
            else:
                total[k] = max(total.get(k, 0), v)
        if c.get("fmax_mhz"):
            fmax.append(c["fmax_mhz"])
    budget = costs.get("budget", {})
    over = {k: f"{v} > {budget[k]}" for k, v in total.items() if k in budget and v > budget[k]}
    return {"blocks": list(blocks), "used": total, "budget": budget, "fits": not over and not missing, "over": over,
            "missing_blocks": missing, "fmax_upper_bound_mhz": min(fmax) if fmax else None,
            "basis": "MEASURED per block, summed (ESTIMATE); pins assumed = engine's (operators on its result path)"}


def blocks_for(net):
    """eFPGA blocks a deployed INT8 network would need if its host steps moved onto the fabric."""
    from x2c.compiler import int8_net as N
    need, unknown = ["x2_engine"], []
    for s in net.steps:
        if isinstance(s, N.Layer):
            need += ["requant"] + (["relu"] if s.lo == 0 and s.requant is None else [])
        elif s[0] == "add":
            need.append("add")
        else:
            unknown.append(s[0])
    return list(dict.fromkeys(need)), sorted(set(unknown))


def main_costs(argv=None):
    import argparse
    argparse.ArgumentParser(prog="x2c chip costs", description="Measured fabric cost per block (engine, relu, add, "
                            "requant, the combined designs) from chip_build/<design>/ -> specifications/fabric_costs.json; "
                            "without builds, the stored table.").parse_args(argv)
    m = measure()
    if not any(b.get("status") == "measured" for b in m["blocks"].values()):
        print("no chip builds in chip_build/ here (run this in Ubuntu after the builds); stored table:")
        m = load()
    else:
        OUT.write_text(json.dumps(m, indent=1) + "\n", encoding="utf-8")
        print(f"written: {OUT.relative_to(ROOT).as_posix()}")
    print(f"{'block':10s} {'design':24s} {'cells':>6s} {'pins':>5s} {'macc':>5s} {'x2':>3s} {'fmax MHz':>9s}  status")
    for b, c in m["blocks"].items():
        u = c.get("used", {})
        print(f"{b:10s} {c['design']:24s} {u.get('logic_cells', '-')!s:>6s} {u.get('pins', '-')!s:>5s} {u.get('macc', '-')!s:>5s} "
              f"{u.get('x2_blocks', '-')!s:>3s} {c.get('fmax_mhz') or ('comb.' if c.get('timing') else '-')!s:>9s}  {c['status']}")
    e = estimate(["x2_engine", *OPERATORS], m)
    print(f"\nengine + relu + add + requant in one design ({'MEASURED' if e['basis'].startswith('MEASURED') else 'ESTIMATE'}): "
          f"{e['used']}  budget {e['budget']}  "
          f"fits={e['fits']}{' over: ' + str(e['over']) if e['over'] else ''}"
          f"{' missing: ' + str(e['missing_blocks']) if e['missing_blocks'] else ''}")
    return 0


# ====================================================================================================
# fabric_budget: The frozen fabric profile, and what a mapping plan uses of it: resources, pins and how data crosses the pins (G19).
# ====================================================================================================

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
OPS_STREAM = {"stream": "INT8 results out (operators)", "kind": "multiplexed", "bus": "acc_byte", "bus_bits": 8,
              "select": {"acc_sel": 4}, "positions": 16, "mode": "op_sel",
              "how": "op_sel = 1: the design reads the 4 bytes of accumulator acc_sel itself; acc_byte then carries one "
                     "INT8 result (requant, + ReLU, + residual: chosen by byte_sel) 7 clocks later"}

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
    parsed = {NAMES.get(k, k): v for k, v in (fab.get("resources") or {}).items()}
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
    costs = costs or load()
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
    costs = costs or load()
    blocks, uncosted = blocks_for_plan(g, targets)
    est = estimate(blocks, costs) if blocks else {"used": {}, "over": {}, "missing_blocks": [], "fits": True}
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
