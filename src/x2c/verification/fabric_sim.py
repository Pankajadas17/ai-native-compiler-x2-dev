"""Configured-fabric simulation: a design's real bitstream loaded into the chip's real fabric RTL.

Every other engine check runs the engine's own Verilog. This one runs what the chip would actually be after
configuration: the fabric of sky130-reram-fpga (classic_fabric_reram, its tiles, switch matrices, LUTs, flip-flops,
IO buffers and the two X2 tiles), with the configuration bits of OUR bitstream baked in, and the chip team's
behavioral X2 macro connected to the fabric's X2 ports exactly as src/fabric_wrapper.sv connects the real macros.

Steps (all output under chip_build/fabric_sim/; the chip repository is only read):
1. tiles   the tile Verilog (switch matrix, config memory, tile) is generated with FABulous, the same calls and the same
           version as the chip's librelane FABulous plugin. The chip repository keeps only the fabric's top-level netlist.
2. bake    Yosys reads the fabric with EMULATION on and the design's emulation header (<design>.vh, made with its
           bitstream): every configuration bit becomes a constant. Each tile is optimised on its own, so the
           unconfigured routing disappears and the configured fabric is small enough to simulate.
3. wrap    a module named like the engine (x2_engine2, or x2_engine3 with its operations unit) with the engine's
           ports: each port is the fabric pad its design.pcf names; the X2 settings come out of the fabric's configuration bits, not from parameters.
4. run     the same replay testbench as the RTL replay (x2c package --sim --engine fabric) or the engine testbench.

Evidence level: configured-fabric RTL simulation with the chip team's behavioral X2. Not timing-annotated, not silicon.
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from x2c.paths import ROOT

FABULOUS_REV = "9e2c46bfbd211f5492d71ab286cc89216f4e5697"   # the FABulous revision librelane_plugin_fabulous 1.15.1 pins
FABULOUS_PIP = f"git+https://github.com/FPGA-Research/FABulous@{FABULOUS_REV}"
FABRIC = "classic_fabric_reram"
WORK = ROOT / "chip_build" / "fabric_sim"
X2_TILES = {"Tile_X20Y6": "reram_0", "Tile_X20Y14": "reram_1"}      # as in src/fabric_wrapper.sv
EVIDENCE = ("configured-fabric RTL simulation: the real fabric RTL with this bitstream's configuration bits, the chip "
            "team's behavioral X2; not timing-annotated, not silicon")

GEN_TILES = r'''
import os, pathlib, sys
from fabulous.fabric_generator.parser import parse_csv
from fabulous.fabric_generator.gen_fabric.gen_switchmatrix import genTileSwitchMatrix
from fabulous.fabric_generator.gen_fabric.gen_configmem import generate_tile_config_mem
from fabulous.fabric_generator.code_generator.code_generator_Verilog import VerilogCodeGenerator
from fabulous.fabric_generator.gen_fabric.gen_tile import generateSuperTile, generateTile
from fabulous.fabric_definition.define import ConfigBitMode, MultiplexerStyle
from fabulous.fabric_definition.configmem import ConfigMem
from fabulous.fabulous_settings import init_context

fab_dir = pathlib.Path(sys.argv[1]).resolve()
os.chdir(fab_dir)
os.environ["FAB_PROJ_DIR"] = "."
init_context(api_mode=True)
fabric = parse_csv.parseFabricCSV(fab_dir / (fab_dir.name + ".csv"))
out = []

def gen(tile, d, fix_mem=False):
    w = VerilogCodeGenerator(); w.outFileName = d / f"{tile.name}_switch_matrix.v"
    genTileSwitchMatrix(w, tile, switch_matrix_debug_signal=False, multiplexer_style=MultiplexerStyle.CUSTOM)
    out.append(w.outFileName)
    if fix_mem:      # as the plugin: supertile tiles miss these after parsing
        tile.config_mem = ConfigMem.default(0, frame_bits_per_row=32, max_frames_per_col=20, source=tile.config_mem.source)
    w = VerilogCodeGenerator(); w.outFileName = d / f"{tile.name}_ConfigMem.v"
    generate_tile_config_mem(w, tile, config_bit_mode=ConfigBitMode.FRAME_BASED)
    out.append(w.outFileName)
    w = VerilogCodeGenerator(); w.outFileName = d / f"{tile.name}.v"
    generateTile(w, tile, disable_user_clk=True, config_bit_mode=ConfigBitMode.FRAME_BASED)
    out.append(w.outFileName)
    out.extend(pathlib.Path(b.src) for b in tile.bels)

in_super = {t.name for st in fabric.superTileDic.values() for t in st.tiles}
for name, tile in fabric.tileDic.items():
    if name not in in_super:
        gen(tile, pathlib.Path(tile.tileDir).resolve().parent)
for name, st in fabric.superTileDic.items():
    for t in st.tiles:
        gen(t, pathlib.Path(t.tileDir).resolve().parent, fix_mem=True)
    w = VerilogCodeGenerator(); w.outFileName = pathlib.Path(st.tileDir).resolve().parent / f"{name}.v"
    generateSuperTile(w, st, disable_user_clk=True, config_bit_mode=ConfigBitMode.FRAME_BASED)
    out.append(w.outFileName)
names = []
for p in out:
    p = os.path.realpath(p)
    if os.path.isfile(p) and p not in names:
        names.append(p)
pathlib.Path("tile_sources.txt").write_text("\n".join(names) + "\n")
'''


def _sha(paths):
    h = hashlib.sha256()
    for p in paths:
        h.update(Path(p).read_bytes())
    return h.hexdigest()


def fabulous_python():
    """A Python that can import FABulous: X2C_FABULOUS_PYTHON, else this one if it has it."""
    exe = os.environ.get("X2C_FABULOUS_PYTHON") or sys.executable
    r = subprocess.run([exe, "-c", "import fabulous"], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit("FABulous is not installed (needed once, to generate the fabric's tile Verilog). Ubuntu terminal:\n"
                         "  python3 -m venv ~/.fabenv\n"
                         f"  ~/.fabenv/bin/pip install '{FABULOUS_PIP}'\n"
                         "  export X2C_FABULOUS_PYTHON=~/.fabenv/bin/python")
    return exe


def generate_tiles(repo_root, work=WORK, say=print):
    """Tile Verilog of the real fabric, generated once into work/src (a copy of the chip's ip/ and fabrics/)."""
    src = work / "src"
    stamp = src / "stamp.json"
    csv = Path(repo_root) / "fabrics" / FABRIC / f"{FABRIC}.csv"
    key = {"fabulous": FABULOUS_REV, "fabric_csv": _sha([csv]), "folder": str(src)}      # the file list has full paths
    if stamp.is_file() and json.loads(stamp.read_text()) == key and (src / "fabrics" / FABRIC / "tile_sources.txt").is_file():
        return [Path(l) for l in (src / "fabrics" / FABRIC / "tile_sources.txt").read_text().split()]
    say("  generating the fabric's tile Verilog with FABulous (once)")
    shutil.rmtree(src, ignore_errors=True)
    src.mkdir(parents=True)
    for d in ("ip", "fabrics"):
        shutil.copytree(Path(repo_root) / d, src / d, ignore=shutil.ignore_patterns(".git"))
    script = work / "gen_tiles.py"
    script.write_text(GEN_TILES)
    r = subprocess.run([fabulous_python(), str(script), str(src / "fabrics" / FABRIC)], capture_output=True, text=True)
    (work / "gen_tiles.log").write_text(r.stdout + r.stderr)
    if r.returncode:
        raise SystemExit(f"FABulous tile generation failed (see {work / 'gen_tiles.log'}):\n{r.stderr[-1500:]}")
    stamp.write_text(json.dumps(key))
    return [Path(l) for l in (src / "fabrics" / FABRIC / "tile_sources.txt").read_text().split()]


def library_sources(repo_root, tiles):
    """Primitive models, custom cells and the generated tiles, each once (by real path)."""
    src = WORK / "src"
    files = sorted(src.glob("ip/*/primitives/*/fabulous/*.v")) + list(tiles) + [
        src / "ip" / "fabulous-tiles" / "models_pack.v", src / "ip" / "fabulous-tiles" / "custom.v"]
    seen = []
    for f in files:
        p = os.path.realpath(f)
        if p not in seen:
            seen.append(p)
    return seen


def emulation_header(design_dir):
    vh = sorted(Path(design_dir).glob("*.vh"))
    if not vh:
        raise SystemExit(f"{design_dir}: no emulation header (*.vh): build the design first (x2c build --example ...)")
    return vh[0]


def wrong_bitstreams(design):
    """[(what it is, its emulation header)]: configurations of the fabric that must NOT work as this design."""
    vh = emulation_header(ROOT / "chip_build" / design).read_text()
    wrong = [("empty configuration (all bits 0)", re.sub(r"'b[01]+", lambda m: "'b" + "0" * (len(m.group(0)) - 2), vh))]
    other = ROOT / "chip_build" / "chain_relu8"
    if other.is_dir() and list(other.glob("*.vh")):
        wrong.append(("another design's bitstream (the relu8 operator)", emulation_header(other).read_text()))
    return wrong


def bake(design, repo_root, say=print, vh=None, out=None):
    """Yosys: the fabric with this design's configuration bits as constants, optimised tile by tile."""
    vh = Path(vh) if vh else emulation_header(ROOT / "chip_build" / design)
    top = Path(repo_root) / "user_designs" / "fabrics" / FABRIC / "macro" / "sky130A" / "fabulous" / f"{FABRIC}.v"
    tiles = generate_tiles(repo_root, say=say)
    lib = library_sources(repo_root, tiles)
    out = Path(out) if out else WORK / design
    out.mkdir(parents=True, exist_ok=True)
    key = _sha([vh, top, *lib])
    netlist, stampf = out / "configured_fabric.v", out / "configured_fabric.sha256"
    if netlist.is_file() and stampf.is_file() and stampf.read_text() == key:
        return netlist
    say(f"  baking {vh.name} into the fabric RTL (Yosys)")
    (out / "top_cfg.v").write_text(vh.read_text() + "\n" + top.read_text())
    tile_names = sorted({c for line in (Path(repo_root) / "fabrics" / FABRIC / f"{FABRIC}.csv").read_text().splitlines()
                         if not line.startswith(("Fabric", "Parameters", "Tile,", "Supertile,", "#", ","))
                         for c in line.split(",") if re.fullmatch(r"[A-Za-z]\w*", c)} - {"NULL", "ConfigBitMode",
                         "GenerateDelayInSwitchMatrix", "MultiplexerStyle", "SuperTileEnable", "DisableUserCLK"})
    keep = " ".join(f"$paramod*{t}" for t in tile_names)
    ys = out / "bake.ys"
    ys.write_text(f"read_verilog -sv -DEMULATION {' '.join(lib)} {out / 'top_cfg.v'}\n"
                  f"hierarchy -top {FABRIC}\nproc\nsetattr -mod -set keep_hierarchy 1 {keep}\nflatten\n"
                  "opt_expr -full\nopt_clean -purge\nopt -full\nopt_clean -purge\ntee -o " + str(out / "bake_stat.txt") +
                  f" stat\nwrite_verilog -noattr {netlist}\n")
    r = subprocess.run(["yosys", "-q", "-l", str(out / "bake.log"), str(ys)], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(f"Yosys bake failed (see {out / 'bake.log'}):\n{(r.stdout + r.stderr)[-1500:]}")
    stampf.write_text(key)
    (out / "top_cfg.v").unlink(missing_ok=True)       # the header + fabric top: only needed while baking
    return netlist


def _ports(netlist):
    text = Path(netlist).read_text()
    m = re.search(rf"^module {FABRIC}\((.*?)\);", text, re.S | re.M)
    names = [p.strip() for p in m.group(1).split(",")]
    body = text[m.end():text.index("endmodule", m.end())]
    dirs = {}
    for d, w, n in re.findall(r"^\s*(input|output)\s*(\[\d+:\d+\])?\s*(\w+);", body, re.M):
        dirs[n] = (d, w)
    return [(n, *dirs[n]) for n in names]


def _pcf(path):
    pins = {}
    for line in Path(path).read_text().splitlines():
        m = re.match(r"\s*set_io\s+(\w+)(?:\[(\d+)\])?\s+X(\d+)Y(\d+)/(\w)", line)
        if m:
            pins[(m.group(1), int(m.group(2) or 0))] = f"Tile_X{m.group(3)}Y{m.group(4)}_{m.group(5)}"
    return pins


ENGINE_PORTS = [("clk", "in", 1), ("rst", "in", 1), ("cmd_data", "in", 12), ("cmd_hi", "in", 1),
                ("cmd_strobe", "in", 1), ("cmd_ready", "out", 2), ("acc_clear", "in", 1), ("idle", "out", 2),
                ("acc_sel", "in", 4), ("byte_sel", "in", 2), ("acc_byte", "out", 8)]
UNIT_PORTS = [*ENGINE_PORTS, ("op_sel", "in", 1)]                      # x2_engine3: the engine and its operations unit
X2_IN = ["CMD_READY", "BUSY", "COMMAND_ACCEPTED", "COMPUTE_PENDING", "ERROR_VALID", "OPERATION_DONE",
         "PROGRAM_READBACK_ACTIVE", "RESULT_VALID", "RESULT_LAST"]
X2_OUT = [("CLK", 1), ("RST", 1), ("CMD_VALID", 1), ("MODE", 2), ("ROW_INDEX", 5), ("COL_INDEX", 5), ("PWM_DATA", 8),
          ("COMPUTE_LAST", 1), ("COMPUTE_ALL_COLUMNS", 1), ("RESULT_READY", 1), ("TARGET_SET1", 16),
          ("TARGET_SET2", 16), ("TARGET_RESET1", 16), ("TARGET_RESET2", 16), ("NO_OF_CLK_CYCLES", 10),
          ("COUNTER_VALUE", 10), ("TDC_TIME_OUT", 7), ("TDC_DEAD_TIME", 2)]


def _instance(design, netlist):
    """The configured fabric in its place: (the engine's name, its ports, the Verilog lines). Each port sits on the pad that design.pcf names,
    and the pins of the two crossbars are the wires reram_0_... and reram_1_... (declared by the caller, who puts the crossbars there)."""
    pins = _pcf(ROOT / "chip_build" / design / "design.pcf")
    name, engine_ports = ("x2_engine3", UNIT_PORTS) if ("op_sel", 0) in pins else ("x2_engine2", ENGINE_PORTS)
    ports = _ports(netlist)
    names = {p[0] for p in ports}
    L, conn = [], {}
    for n, d, w in engine_ports:
        for i in range(w):
            pad = pins.get((n, i))
            if pad is None:
                raise SystemExit(f"{design}: design.pcf has no pad for {n}[{i}]")
            sig = f"{n}[{i}]" if w > 1 else n
            if d == "in":
                conn[f"{pad}_OUT_top"] = sig
            else:
                L.append(f"  wire {pad}_IN_top_w; assign {sig} = {pad}_IN_top_w;")
                conn[f"{pad}_IN_top"] = f"{pad}_IN_top_w"
    for tile, inst in X2_TILES.items():
        for s in X2_IN:
            conn[f"{tile}_EXT_{s}"] = f"{inst}_{s}"
        for i in range(21):
            conn[f"{tile}_EXT_RESULT_DATA{i}"] = f"{inst}_rd_d[{i}]"
        for i in range(3):
            conn[f"{tile}_EXT_ERROR{i}"] = f"{inst}_err_d[{i}]"
        for field, width in X2_OUT:                      # fabric -> X2: the fields of src/fabric_wrapper.sv
            for i in range(width):
                n = f"{tile}_EXT_{field}{i if width > 1 else ''}"
                if n not in names:
                    raise SystemExit(f"the fabric has no port {n}")
                conn[n] = f"{inst}_{field}[{i}]"
    for n, d, w in ports:
        if n not in conn and d == "input":
            conn[n] = "32'b0" if n == "FrameData" else "20'b0" if n == "FrameStrobe" else "1'b0"
    return name, engine_ports, [*L, f"  {FABRIC} fabric (", ",\n".join(f"    .{n}({conn[n]})" for n, d, w in ports if n in conn), "  );"]


def _port_list(ports):
    return ",\n".join(f"  {'input' if d == 'in' else 'output'} wire {f'[{w-1}:0] ' if w > 1 else ''}{n}" for n, d, w in ports)


def bare(design, netlist, out):
    """A module `chip`: the configured fabric alone. Its ports are the engine's pins and the pins of the two crossbars (verification/whole_chip)."""
    _, engine_ports, fabric = _instance(design, netlist)
    crossbars = [p for inst in X2_TILES.values() for p in (*((f"{inst}_{s}", "in", 1) for s in X2_IN), (f"{inst}_rd_d", "in", 21), (f"{inst}_err_d", "in", 3),
                                                           *((f"{inst}_{field}", "out", width) for field, width in X2_OUT))]
    Path(out).write_text("\n".join([f"// Generated by x2c (verification/fabric_sim.py) for {design}: the CONFIGURED fabric, its crossbars' pins as ports",
                                    "module chip (", _port_list([*engine_ports, *crossbars]), ");", *fabric, "endmodule"]) + "\n")
    return Path(out)


def wrapper(design, netlist, out=None):
    """A module x2_engine2 (or x2_engine3) with the engine's ports, made of the configured fabric and two behavioral X2 macros."""
    name, engine_ports, fabric = _instance(design, netlist)
    L = ["`timescale 1ns/1ps",
         f"// Generated by x2c (verification/fabric_sim.py) for {design}: the engine's ports on the CONFIGURED fabric.",
         "// Pads from chip_build/<design>/design.pcf; X2 macros wired as sky130-reram-fpga src/fabric_wrapper.sv.",
         f"module {name} #(parameter integer CELL_BITS = 1, parameter integer READ_REG = 0,",
         "  parameter [15:0] TARGET_SET1 = 0, TARGET_SET2 = 0, TARGET_RESET1 = 0, TARGET_RESET2 = 0,",
         "  parameter [9:0] NO_OF_CLK_CYCLES = 0, COUNTER_VALUE = 0, parameter [6:0] TDC_TIME_OUT = 0,",
         "  parameter [1:0] TDC_DEAD_TIME = 0) (", _port_list(engine_ports), ");"]
    for inst in X2_TILES.values():
        L.append(f"  wire [20:0] {inst}_rd; wire [2:0] {inst}_err;")
        for s in X2_IN:
            L.append(f"  wire {inst}_{s}_m; wire {inst}_{s}; assign #1 {inst}_{s} = {inst}_{s}_m;")
        L.append(f"  wire [20:0] {inst}_rd_d; assign #1 {inst}_rd_d = {inst}_rd; wire [2:0] {inst}_err_d; "
                 f"assign #1 {inst}_err_d = {inst}_err;")
        L += [f"  wire [{width-1}:0] {inst}_{field};" for field, width in X2_OUT]
    L += fabric
    for tile, inst in X2_TILES.items():
        f = lambda s: f"{inst}_{s}"
        L.append(f"""  // the crossbar's Wishbone pins are not the eFPGA's: idle, unless x2c_wishbone (below) drives them by name
  reg {f('wb_sel')} = 0, {f('wb_stb')} = 0, {f('wb_we')} = 0; reg [31:0] {f('wb_dat')} = 0; wire [31:0] {f('wb_q')}; wire {f('wb_ack')};
  sky130_bmlabs_reram__cim32x32 {inst} (
    .interface_sel({f('wb_sel')}), .i_Levelsh_enable(1'b0),  // 0 = direct interface (X2 IP 950101a+)
    .clk_i({f('CLK')}), .rst_i({f('RST')}), .i_cmd_valid({f('CMD_VALID')}), .o_cmd_ready({f('CMD_READY_m')}),
    .i_mode({f('MODE')}), .i_row_index({f('ROW_INDEX')}), .i_col_index({f('COL_INDEX')}), .i_pwm_data({f('PWM_DATA')}),
    .i_compute_last({f('COMPUTE_LAST')}), .i_compute_all_columns({f('COMPUTE_ALL_COLUMNS')}),
    .i_target_set1({f('TARGET_SET1')}), .i_target_set2({f('TARGET_SET2')}), .i_target_reset1({f('TARGET_RESET1')}),
    .i_target_reset2({f('TARGET_RESET2')}), .i_no_of_clk_cycles({f('NO_OF_CLK_CYCLES')}),
    .i_counter_value({f('COUNTER_VALUE')}), .i_tdc_time_out({f('TDC_TIME_OUT')}), .i_tdc_dead_time({f('TDC_DEAD_TIME')}),
    .o_busy({f('BUSY_m')}), .o_command_accepted({f('COMMAND_ACCEPTED_m')}), .o_compute_pending({f('COMPUTE_PENDING_m')}),
    .o_error({f('err')}), .o_error_valid({f('ERROR_VALID_m')}), .o_operation_done({f('OPERATION_DONE_m')}),
    .o_program_readback_active({f('PROGRAM_READBACK_ACTIVE_m')}), .o_result_valid({f('RESULT_VALID_m')}),
    .i_result_ready({f('RESULT_READY')}), .o_result_data({f('rd')}), .o_result_last({f('RESULT_LAST_m')}),
    .wbs_stb_i({f('wb_stb')}), .wbs_cyc_i({f('wb_stb')}), .wbs_we_i({f('wb_we')}), .wbs_sel_i(4'hF), .wbs_dat_i({f('wb_dat')}),
    .wbs_adr_i(32'h3000_0004), .wbs_dat_o({f('wb_q')}), .wbs_ack_o({f('wb_ack')}),
    .ScanInCC(1'b0), .ScanInDL(1'b0), .ScanInDR(1'b0), .ScanOutCC(), .TM(1'b0),
    .Iref(), .Vcc_read(), .Vcomp(), .Bias_comp2(), .Vcc_wl_read(), .Vcc_wl_set(), .Vbias(), .Vcc_wl_reset(), .Vcc_set(), .dc_bias());""")
    # The X2 settings must come out of the bitstream with the values the testbench expects.
    checks = " || ".join(f"reram_0_{p} !== {p}" for p in ("TARGET_SET1", "TARGET_SET2", "TARGET_RESET1", "TARGET_RESET2",
                                                         "NO_OF_CLK_CYCLES", "COUNTER_VALUE", "TDC_TIME_OUT", "TDC_DEAD_TIME"))
    L.append(f"  initial begin #5; if ({checks}) $display(\"FABRIC_X2_SETTINGS_MISMATCH\"); "
             f"else $display(\"FABRIC_X2_SETTINGS_OK\"); end")
    L.append("endmodule")
    out = Path(out) if out else WORK / design
    f = out / "x2_engine2_on_fabric.v"
    f.write_text("\n".join(L) + "\n")
    return f


def prepare(design, repo_root=None, say=print, vh=None, out=None):
    """Sources that replace the engine RTL with the configured fabric: [configured netlist, wrapper]."""
    from x2c.chip.flow import ChipRepo
    root = Path(repo_root) if repo_root else ChipRepo().root
    for tool in ("yosys", "iverilog", "vvp"):
        if not shutil.which(tool):
            raise SystemExit(f"{tool} not on PATH (Ubuntu terminal, OSS CAD Suite)")
    net = bake(design, root, say=say, vh=vh, out=out)
    return [net, wrapper(design, net, out=out)]


def bit_names(repo_root=None):
    """{(tile 'X2Y5', bit index): [feature names]} from the chip's own bitstream specification (bitStreamSpec.bin, the
    file its bitstream generator reads; part of the pinned chip repository)."""
    import pickle
    from x2c.chip.flow import ChipRepo
    root = Path(repo_root) if repo_root else ChipRepo().root
    spec = root / "user_designs" / "fabrics" / FABRIC / "macro" / "sky130A" / "fabulous" / "bitStreamSpec.bin"
    with open(spec, "rb") as f:
        d = pickle.load(f)                      # noqa: S301  (the chip repository's own spec, read-only)
    out = {}
    for tile, feats in d["TileSpecs"].items():
        for name, bits in feats.items():
            for i in bits:
                out.setdefault((tile, int(i)), []).append(name)
    return out


def bit_kind(names):
    """What a configuration bit sets: a LUT truth-table entry, a cell setting, or a routing (switch-matrix) choice."""
    if not names:
        return "unnamed"
    if any("INIT" in n for n in names):
        return "LUT truth-table bit"
    if any(n.endswith(".FF") or ".c_" in n or "reset" in n.lower() or "MODE" in n for n in names):
        return "cell setting"
    return "routing bit"


def flip_config_bits(vh_text, n, seed):
    """A copy of an emulation header with n configuration bits that are 1 turned to 0 (a corrupted bitstream).
    Returns (text, [(tile, bit)])."""
    import random
    rng = random.Random(seed)
    lines = vh_text.splitlines()
    ones = []
    for li, line in enumerate(lines):
        m = re.match(r"`define (Tile_X\d+Y\d+)_Emulate_Bitstream (\d+)'b([01]+)", line)
        if m:
            bits = m.group(3)
            ones += [(li, m.group(1), k) for k, c in enumerate(bits) if c == "1"]
    picks = rng.sample(ones, n)
    flipped = []
    for li, tile, k in picks:
        m = re.match(r"(`define \S+ \d+'b)([01]+)(.*)", lines[li])
        bits = list(m.group(2))
        bits[k] = "0"
        lines[li] = m.group(1) + "".join(bits) + m.group(3)
        flipped.append((tile, len(bits) - 1 - k))
    return "\n".join(lines) + "\n", flipped


# ---- the hardware team's side: weights through the crossbars' Wishbone port --------------------------------------

WISHBONE_EMPTY = 0xA0000000                   # what the crossbar's Wishbone port answers when it has no result


def wishbone_host(engine, unit=False):
    """A Verilog module that plays the Wishbone master of the board for the replay testbench (its op 6). It does what the chip
    repository's crossbar model asks for: interface_sel = 1 while nothing runs, one transfer per word, and after every cell
    write one read, because the crossbar reads the cell back by itself and queues only 32 answers (unread, writing stops after
    33 cells: tried on the model). Each answer goes into the listener's trace: W clock crossbar word answer.
    The model's wait for one cell write is shortened from 360 to 4 clocks (the chip team's own Wishbone test bench shortens it to 20):
    it is most of the simulation, and nothing but time depends on it. COMPUTE keeps its real length."""
    tb = "x2_engine2_replay_tb"
    inside = "dut.engine" if unit else "dut"                             # x2_engine3 holds the engine
    p = [f"{tb}.dut.reram_{b}_wb_" if engine == "fabric" else f"{tb}.{inside}.x2_{b}.wb_" for b in (0, 1)]
    macro = [f"{tb}.dut.reram_{b}" if engine == "fabric" else f"{tb}.{inside}.x2_{b}.macro" for b in (0, 1)]
    both = lambda s: f"if (b) begin {s.replace('@', p[1])} end else begin {s.replace('@', p[0])} end"             # noqa: E731
    return f"""`timescale 1ns/1ps
// written by x2c (verification/fabric_sim.py): the board's Wishbone master, in simulation
module x2c_wishbone;
  reg [31:0] q; reg ack; integer sent0 = 0, sent1 = 0, polls, waited;
  defparam {macro[0]}.PROGRAM_DELAY = 4;
  defparam {macro[1]}.PROGRAM_DELAY = 4;
  task open(input b); begin @(negedge {tb}.clk); {both("@sel = 1;")} repeat (2) @(negedge {tb}.clk); end endtask
  task close(input b); begin repeat (8) @(negedge {tb}.clk); {both("@sel = 0;")} repeat (2) @(negedge {tb}.clk); end endtask
  task transfer(input b, input we, input [31:0] w); begin
    {both("@dat = w; @we = we; @stb = 1;")}
    ack = 0; waited = 0;
    while (ack !== 1'b1 && waited < 20000) begin @(negedge {tb}.clk); {both("ack = @ack; q = @q;")} waited = waited + 1; end
    if (ack !== 1'b1) begin $display("WISHBONE_NO_ANSWER crossbar %0d", b); $finish; end     // no clock, or not selected: stop, do not hang
    {both("@stb = 0; @we = 0;")}
    @(negedge {tb}.clk);
  end endtask
  task write(input b, input [31:0] w); begin
    transfer(b, 1'b1, w);
    if ((b ? sent1 : sent0) < 3) q = 32'h{WISHBONE_EMPTY:08X};              // a settings word (the first 3 after a reset): no answer
    else begin
      polls = 0; q = 32'h{WISHBONE_EMPTY:08X};
      while (q == 32'h{WISHBONE_EMPTY:08X} && polls < 1000) begin repeat (4) @(negedge {tb}.clk); transfer(b, 1'b0, 32'b0); polls = polls + 1; end
    end
    if (b) sent1 = sent1 + 1; else sent0 = sent0 + 1;
    if (x2c_listener.f != 0) $fdisplay(x2c_listener.f, "W %0d %0d %0d %0d", {tb}.cycles, b, w, q);
  end endtask
endmodule
"""


# ---- the .bit file itself, loaded the way the chip loads it --------------------------------------------------------

LOADER_SOURCES = ("src/chip_core.sv", "ip/fabric_spi/fabric_spi_controller.sv", "ip/fabric_spi/fabric_spi_receiver.sv",
                  "ip/fabric_config/fabric_config.sv", "tb/spiflash_powered.v")


def tile_types(vh_text):
    """{(x, y): (tile type, its 640 configuration bits as text, bit 0 last)} from an emulation header."""
    out = {}
    for x, y, kind, bits in re.findall(r"^// X(\d+)Y(\d+), (\w+)\n`define \S+ \d+'b([01]+)", vh_text, re.M):
        out[(int(x), int(y))] = (kind, bits)
    return out


def load_like_the_chip(bit, work, vh=None, repo_root=None):
    """Put a .bit file into the chip team's SPI flash model, let the chip boot from it (src/chip_core.sv: SPI controller,
    fabric_config), and read what every tile's configuration latches hold afterwards. Everything on that way is the chip
    repository's own Verilog, except that the fabric is only its configuration latches here (no routing, so it is quick).
    Each latch is compared with the configuration that the fabric simulation runs on (the emulation header), so a run on the
    configured fabric is a run of this very file. Returns {"ok", "configured", "bits", "differ", ...}."""
    from x2c.chip.flow import ChipRepo
    root = Path(repo_root) if repo_root else ChipRepo().root
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    data = Path(bit).read_bytes()
    want = tile_types(Path(vh or emulation_header(Path(ROOT / "chip_build" / "x2_engine2"))).read_text())
    memories = {p.stem.removesuffix("_ConfigMem"): p for p in map(Path, generate_tiles(root, say=lambda s: None)) if p.stem.endswith("_ConfigMem")}
    size, emulated, L, dump = {}, {}, [], []
    for kind, p in memories.items():
        text = p.read_text()
        size[kind] = int(re.search(r"parameter NoConfigBits\s*=\s*(\d+)", text).group(1))
        emulated[kind] = {int(c): int(e) for c, e in re.findall(r"assign ConfigBits\[(\d+)\] = Emulate_Bitstream\[(\d+)\];", text)}
    for (x, y), (kind, _) in sorted(want.items()):
        if size.get(kind):                                          # wired as the fabric's netlist: row y's data, column x's strobes
            L.append(f"  wire [{size[kind] - 1}:0] c_{x}_{y}; {kind}_ConfigMem m_{x}_{y} (.FrameData(frame_data_i[{32 * y} +: 32]), "
                     f".FrameStrobe(frame_strobe_i[{20 * x} +: 20]), .ConfigBits(c_{x}_{y}), .ConfigBits_N());")
            dump.append(f'    $fdisplay(f, "{x} {y} %b", chip.fabric_wrapper.c_{x}_{y});')
    core = (root / LOADER_SOURCES[0]).read_text()
    names = re.findall(r"\.(\w+)\s*\(", re.search(r"fabric_wrapper fabric_wrapper \((.*?)\n\s*\);", core, re.S).group(1))
    width = {"frame_data_i": 640, "frame_strobe_i": 420, "io_west_in_i": 36, "io_west_out_o": 36, "io_west_oe_o": 36, "fabric_warmboot_slot_o": 4}
    ports = ",\n".join(f"  {'input' if n.endswith('_i') else 'output' if n.endswith('_o') else 'inout'} wire [{width.get(n, 1) - 1}:0] {n}" for n in names)
    (work / "flash.hex").write_text("\n".join(f"{v:02x}" for v in data) + "\n")
    (work / "chip_load_tb.v").write_text(f"""`timescale 1ns/1ps
// written by x2c (verification/fabric_sim.py): the chip boots from an SPI flash that holds the .bit file
module fabric_wrapper (\n{ports}\n);       // stands in for the fabric: only its configuration latches
""" + "\n".join(L) + """
endmodule
module chip_load_tb;
  reg clk = 0, rst_n = 0; always #20 clk = ~clk;
  wire sclk, cs_n, mosi, miso, busy, configured; integer f, clocks = 0; reg [8*256-1:0] name;
  chip_core chip (.fpga_clk_i(clk), .fpga_rst_ni(rst_n), .fpga_mode_i(1'b0), .fpga_sclk_i(1'b0), .fpga_sclk_o(sclk), .fpga_cs_n_i(1'b1),
    .fpga_cs_n_o(cs_n), .fpga_mosi_i(1'b0), .fpga_mosi_o(mosi), .fpga_miso_i(miso), .fpga_config_busy_o(busy),
    .fpga_config_configured_o(configured), .fabric_io_in_i(36'b0));
  spiflash_powered flash (.csb(rst_n ? cs_n : 1'b1), .clk(sclk), .io0(mosi), .io1(miso), .io2(), .io3());
  always @(posedge clk) clocks = clocks + 1;
  initial begin
    if (!$value$plusargs("LOG=%s", name)) $finish;
    f = $fopen(name, "w");
    repeat (10) @(negedge clk); rst_n = 1;
    while (configured !== 1'b1 && clocks < 2000000) @(negedge clk);
    repeat (10) @(negedge clk);
    $fdisplay(f, "CONFIGURED %b %b %0d", configured, busy, clocks);
""" + "\n".join(dump) + "\n    $fclose(f); $finish;\n  end\nendmodule\n")
    models = [WORK / "src" / "ip" / "fabulous-tiles" / "models_pack.v", WORK / "src" / "ip" / "fabulous-tiles" / "custom.v"]
    r = subprocess.run(["iverilog", "-g2012", "-s", "chip_load_tb", "-o", str(work / "load.vvp"), *(str(root / s) for s in LOADER_SOURCES),
                        *map(str, memories.values()), *map(str, models), str(work / "chip_load_tb.v")], capture_output=True, text=True)
    if r.returncode:
        return {"ok": False, "error": "Icarus cannot read the chip's loader: " + r.stderr.strip()[:500]}
    log = work / "latches.txt"
    log.unlink(missing_ok=True)
    subprocess.run(["vvp", "-n", str(work / "load.vvp"), f"+flash1_slot0={work / 'flash.hex'}", f"+LOG={log}"], stdout=subprocess.DEVNULL, timeout=3600)
    lines = log.read_text().splitlines() if log.is_file() else []
    for big in ("load.vvp", "flash.hex"):
        (work / big).unlink(missing_ok=True)
    if not lines:
        return {"ok": False, "error": "the simulation of the chip's loader ended without a result"}
    _, configured, busy, clocks = lines[0].split()
    bits, wrong = 0, []
    for line in lines[1:]:
        x, y, got = line.split()
        kind, header = want[(int(x), int(y))]
        for c, e in emulated[kind].items():
            bits += 1
            if got[-1 - c] != header[-1 - e]:
                wrong.append(f"tile X{x}Y{y} ({kind}) configuration bit {c}: the chip holds {got[-1 - c]}, wanted {header[-1 - e]}")
    return {"ok": configured == "1" and busy == "0" and not wrong and bits > 0, "configured": configured == "1", "bits": bits,
            "differ": len(wrong), "first_wrong": wrong[:5], "tiles": len(lines) - 1, "bytes": len(data), "clocks": int(clocks)}
