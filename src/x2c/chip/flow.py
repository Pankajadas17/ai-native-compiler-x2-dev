"""Merged modules: chip_repo, chip_bitstream, chip_flow."""
import hashlib
import json
import os
import pickle
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from x2c import paths
from x2c.verification.bitstream_audit import audit_against_fasm
from x2c.verification.bitstream_audit import audit_structure
from x2c.verification.bitstream_audit import FabricProfile


# ====================================================================================================
# chip_repo: Read-only view of the chip repo (sky130-reram-fpga, with its submodules).
# ====================================================================================================

PROJECT_ROOT = paths.ROOT
DEFAULT_REPO = PROJECT_ROOT / "sky130-reram-fpga"
ENV_VAR = "BM_CHIP_REPO"

# Files the profile is derived from (relative to the repo root).
FABRIC_DIR = "user_designs/fabrics/classic_fabric_reram"
FABULOUS_DIR = FABRIC_DIR + "/macro/sky130A/fabulous"
INPUT_FILES = {
    "bels": FABULOUS_DIR + "/.FABulous/bel.txt",
    "bels_v2": FABULOUS_DIR + "/.FABulous/bel.v2.txt",
    "pins": FABRIC_DIR + "/constraints.pcf",
    "x2_primitive": "ip/extra-tiles/primitives/RERAM_CIM_32x32/yosys/primitives/RERAM_CIM_32x32.v",
    "x2_behavioral": "ip/sky130_bmlabs_reram/verilog/behavioral/sky130_bmlabs_reram__cim32x32.sv",
}
SUBMODULES = ("ip/fabulous-tiles", "ip/sky130_bmlabs_reram")

# A separate X2 model repo (when the X2 team publishes a new model): $BM_X2_REPO points at that repo or at the .sv file.
# Every reader of INPUT_FILES["x2_behavioral"] (simulations, profile, hardware config) then uses it instead of the copy
# inside the chip repo. Re-check after switching:  x2c recheck  (Ubuntu).
X2_ENV_VAR = "BM_X2_REPO"
X2_MODEL_IN_IP = "verilog/behavioral/sky130_bmlabs_reram__cim32x32.sv"     # path inside the BM Labs ReRAM IP repo


class ChipRepoError(RuntimeError):
    pass


def x2_model_override():
    """The X2 behavioral model from $BM_X2_REPO (a checkout of the X2/IP repo, or the .sv file itself); None if unset."""
    v = os.environ.get(X2_ENV_VAR)
    if not v:
        return None
    p = Path(v).expanduser().resolve()
    if p.is_file():
        return p
    if (p / X2_MODEL_IN_IP).is_file():
        return p / X2_MODEL_IN_IP
    hits = sorted(p.rglob("*cim32x32*.sv")) if p.is_dir() else []
    if len(hits) == 1:
        return hits[0]
    raise ChipRepoError(f"${X2_ENV_VAR}={v}: expected the X2 model .sv file, or a repo containing {X2_MODEL_IN_IP}"
                        + (f" ({len(hits)} *cim32x32*.sv files found: name the file)" if hits else " (not found)"))


def x2_model_label():
    """Where the X2 model is read from, for reports and documents."""
    o = x2_model_override()
    return f"${X2_ENV_VAR}/{o.name}" if o else INPUT_FILES["x2_behavioral"]


def locate_repo(path=None):
    """Explicit path > $BM_CHIP_REPO > <project>/sky130-reram-fpga."""
    p = Path(path or os.environ.get(ENV_VAR) or DEFAULT_REPO).resolve()
    if not (p / "user_designs" / "makefile.include").is_file():
        raise ChipRepoError(f"not a sky130-reram-fpga checkout: {p}")
    return p


def _read_git_head(git_dir):
    """Commit hash HEAD points to, read from the git files; None if unreadable."""
    try:
        head = (git_dir / "HEAD").read_text().strip()
        if not head.startswith("ref:"):
            return head or None
        ref = head.split(":", 1)[1].strip()
        loose = git_dir / ref
        if loose.is_file():
            return loose.read_text().strip()
        packed = git_dir / "packed-refs"
        if packed.is_file():
            for line in packed.read_text().splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[1] == ref:
                    return parts[0]
    except OSError:
        pass
    return None


def _git_dir(work_dir):
    g = work_dir / ".git"
    if g.is_dir():
        return g
    if g.is_file():  # submodule: ".git" is a file "gitdir: <path>"
        text = g.read_text().strip()
        if text.startswith("gitdir:"):
            return (work_dir / text.split(":", 1)[1].strip()).resolve()
    return None


def lf_sha256(data):
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


class ChipRepo:
    def __init__(self, path=None):
        self.root = locate_repo(path)

    def path(self, rel):
        if rel == INPUT_FILES["x2_behavioral"]:
            o = x2_model_override()
            if o is not None:
                return o
        p = (self.root / rel).resolve()
        if self.root not in p.parents and p != self.root:
            raise ChipRepoError(f"path escapes the repo: {rel}")
        return p

    def read_bytes(self, rel):
        p = self.path(rel)
        if not p.is_file():
            raise ChipRepoError(f"missing file in chip repo: {rel}"
                                + (" (submodule not checked out?)" if rel.startswith("ip/") else ""))
        with open(p, "rb") as f:
            return f.read()

    def read_text(self, rel):
        """UTF-8 text with line endings normalised to LF."""
        return self.read_bytes(rel).replace(b"\r\n", b"\n").decode("utf-8")

    def commit(self, rel=""):
        gd = _git_dir(self.path(rel) if rel else self.root)
        return _read_git_head(gd) if gd else None

    def provenance(self, files=None):
        files = dict(INPUT_FILES if files is None else files)
        hashes = {rel: lf_sha256(self.read_bytes(rel)) for rel in sorted(files.values())}
        h = hashlib.sha256()
        for rel, digest in hashes.items():
            h.update(f"{rel}\0{digest}\n".encode())
        return {
            "repo": "sky130-reram-fpga",
            "commit": self.commit(),
            "submodules": {s: self.commit(s) for s in SUBMODULES},
            "files": hashes,
            "input_digest": h.hexdigest(),
            "x2_model": {"source": f"${X2_ENV_VAR}" if x2_model_override() else "chip repo", "path": x2_model_label()},
        }

    def tree_fingerprint(self):
        """Hash of every file's (path, size, mtime) outside .git folders."""
        h = hashlib.sha256()
        count = 0
        for dirpath, dirnames, filenames in os.walk(self.root):
            dirnames[:] = sorted(d for d in dirnames if d != ".git")
            for name in sorted(filenames):
                if name == ".git":
                    continue
                full = Path(dirpath) / name
                st = full.lstat()
                rel = full.relative_to(self.root).as_posix()
                h.update(f"{rel}\0{st.st_size}\0{st.st_mtime_ns}\n".encode())
                count += 1
        return {"files": count, "fingerprint": h.hexdigest()}


# ====================================================================================================
# chip_bitstream: V0 bitstream audit for the BM Labs chip (classic_fabric_reram).
# ====================================================================================================

SPEC = "user_designs/fabrics/classic_fabric_reram/macro/sky130A/fabulous/bitStreamSpec.bin"
CHIP_CORE = "src/chip_core.sv"
LAYOUT = {"column": "X", "frame": "idx // 32", "row_word": "rows_per_frame - 1 - Y", "bit": "idx % 32",
          "verified_on": "classic_fabric_reram (sky130-reram-fpga @ e0790eb): 7 designs, every FASM-required bit "
                         "set and no other bit set (counter, bitslice_acc_mux, reram_cim_32x32, x2_vendor_cfg, "
                         "macc_8x8_20, ram_32x4_2r_1w, register_file)"}


class _PlainDataOnly(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"refusing to load {module}.{name}: the spec must be plain data")


def load_spec_pickle(path):
    with open(path, "rb") as f:
        spec = _PlainDataOnly(f).load()
    if not isinstance(spec, dict) or "TileSpecs" not in spec or "ArchSpecs" not in spec:
        raise ValueError("not a FABulous bitStreamSpec: TileSpecs/ArchSpecs missing")
    return spec


def chip_core_params(text):
    def lp(name):
        m = re.search(r"localparam\s+" + name + r"\s*=\s*(\d+)\s*;", text)
        if not m:
            raise ValueError(f"{CHIP_CORE}: localparam {name} not found")
        return int(m.group(1))
    m = re.search(r"\.BITSTREAM_LENGTH_WORDS\s*\(\s*32'h([0-9A-Fa-f_]+)\s*\)", text)
    if not m:
        raise ValueError(f"{CHIP_CORE}: BITSTREAM_LENGTH_WORDS not found")
    return {"rows": lp("FABRIC_NUM_ROWS"), "columns": lp("FABRIC_NUM_COLUMNS"),
            "frames_per_col": lp("MAX_FRAMES_PER_COL"), "frame_bits_per_row": lp("FRAME_BITS_PER_ROW"),
            "bitstream_words": int(m.group(1).replace("_", ""), 16)}


def chip_fabric_profile(repo=None, spec=None, chip_profile=None):
    """FabricProfile for the chip, with every value cross-checked. Raises on any disagreement."""
    repo = repo if isinstance(repo, ChipRepo) else ChipRepo(repo)
    spec = spec or load_spec_pickle(repo.path(SPEC))
    arch = spec["ArchSpecs"]
    core = chip_core_params(repo.read_text(CHIP_CORE))
    top_row_y = core["rows"] - 1 if arch.get("IncludeBorderRows") else None
    p = FabricProfile(name="classic_fabric_reram", rows_per_frame=core["rows"], columns=core["columns"],
                      frames_per_col=arch["MaxFramesPerCol"], frame_bits_per_row=arch["FrameBitsPerRow"],
                      max_bytes=core["bitstream_words"] * 4, sync_header_hex=arch["SyncHeaderHex"],
                      desync_bit=arch["DesyncBit"], layout=dict(LAYOUT), top_row_y=top_row_y)
    errors = []
    if (arch["MaxFramesPerCol"], arch["FrameBitsPerRow"]) != (core["frames_per_col"], core["frame_bits_per_row"]):
        errors.append(f"spec frames/bits {arch['MaxFramesPerCol']}/{arch['FrameBitsPerRow']} != chip_core "
                      f"{core['frames_per_col']}/{core['frame_bits_per_row']}")
    size = 20 + p.columns * p.frames_per_col * (4 + p.rows_per_frame * p.frame_bits_per_row // 8) + 4
    if size != p.max_bytes:
        errors.append(f"frame layout implies {size} bytes, chip loader expects {p.max_bytes}")
    if not arch.get("IncludeBorderRows"):
        errors.append("spec says border rows are excluded: the chip layout above was verified with them included")
    if chip_profile is not None:
        g = chip_profile["fabric"]["grid"]
        if (g["columns"], g["rows"]) != (p.columns, p.rows_per_frame):
            errors.append(f"chip_profile grid {g} != chip_core {p.columns}x{p.rows_per_frame}")
    if errors:
        raise ValueError("chip bitstream profile inconsistent: " + "; ".join(errors))
    return p, spec


def audit_chip_bitstream(bit_bytes, fasm_text=None, repo=None, profile=None, spec=None):
    """Both audit levels. Pass = structure ok AND (no FASM given, or decoded bits == FASM-required bits)."""
    if profile is None or spec is None:
        profile, spec = chip_fabric_profile(repo, spec)
    s = audit_structure(bit_bytes, profile)
    d = audit_against_fasm(bit_bytes, profile, fasm_text, spec["TileSpecs"]) if fasm_text is not None else None
    ok = s["ok"] and (d is None or d["ok"])
    return {"ok": ok, "structural": s, "semantic": d,
            "summary": {"structural_ok": s["ok"],
                        "failed_checks": [c["id"] for c in s["checks"] if not c["ok"] and c["severity"] == "error"],
                        "required_bits": d["required_bits"] if d else None,
                        "set_bits": d.get("set_bits") if d else s["stats"].get("set_bits"),
                        "missing": d["missing_count"] if d else None,
                        "unexplained": d["unexplained_count"] if d else None,
                        "unparsed_fasm_lines": len(d["unparsed_fasm_lines"]) if d else None}}


# ====================================================================================================
# chip_flow: Build any Verilog design for the real chip (classic_fabric_reram) and report what it used.
# ====================================================================================================

FABRIC_CSV = "fabrics/classic_fabric_reram/classic_fabric_reram.csv"
DEFAULT_OUT = PROJECT_ROOT / "chip_build"
TOOLS = ("yosys", "nextpnr-generic", "python3", "make")

MAKEFILE = """# Generated by x2c (chip_flow.py). Builds {name} OUTSIDE the chip repo.
ifndef REPO
$(error REPO is not set)
endif
UD              = $(REPO)/user_designs
TOP             = {top}
RTL             = {rtl}
FABULOUS_ROOT   = $(UD)/fabrics/classic_fabric_reram/macro/sky130A/fabulous
PCF_CONSTRAINTS = $(CURDIR)/design.pcf
BIT_GEN         = $(UD)/scripts/bit_gen.py
BIT_TO_HEX      = $(UD)/scripts/bit_to_hex.py
include $(UD)/makefile.include
fix = $(subst ../../../../ip/,$(REPO)/ip/,$(1))
CELLS_MAP           := $(call fix,$(CELLS_MAP))
ARITH_MAP           := $(call fix,$(ARITH_MAP))
MULTIPLIER_MAP_PATH := $(call fix,$(MULTIPLIER_MAP_PATH))
EXTRA_PLIBS_PATH    := $(call fix,$(EXTRA_PLIBS_PATH))
EXTRA_MAPS_PATH     := $(call fix,$(EXTRA_MAPS_PATH))
EXTRA_MLIBMAPS_PATH := $(call fix,$(EXTRA_MLIBMAPS_PATH))
CLKBUF_MAP_PATH     := $(call fix,$(CLKBUF_MAP_PATH))
# x2c: corrected multiplier map (signed pieces); the repo's map is unsigned-only. See hardware/rtl/MACC_8x8_20_map_signed.v
MULTIPLIER_MAP_PATH := -multiplier-map {multiplier_map} {multiplier_args}
"""

# The repo map (fabulous-tiles 0651993f) ignores A_SIGNED/B_SIGNED, so signed multiplies wider than 8 bits were wrong for
# negative operands. x2c's corrected copy replaces it, only after checking the repo still sets exactly this line.
REPO_MULTIPLIER_LINE = re.compile(r"^MULTIPLIER_MAP_PATH\s*=\s*-multiplier-map\s+(\S*/ip/fabulous-tiles/primitives/MACC_8x8_20/"
                                  r"yosys/techmap/MACC_8x8_20_map\.v)\s+(8 8 2 2 12)\s*$", re.M)
SIGNED_MAP = paths.ROOT / "hardware" / "rtl" / "MACC_8x8_20_map_signed.v"


def multiplier_override(repo):
    """(map path, args) for the generated Makefile. Raises if the repo's multiplier setting is not the one the corrected
    map was verified against (then a person must look again; nothing is overridden silently)."""
    text = repo.path("user_designs/makefile.include").read_text(errors="replace").replace("\r", "")
    m = REPO_MULTIPLIER_LINE.search(text)
    if not m:
        raise RuntimeError("the repo's MULTIPLIER_MAP_PATH line in user_designs/makefile.include changed; "
                           "re-check hardware/rtl/MACC_8x8_20_map_signed.v against it before building")
    if not SIGNED_MAP.is_file():
        raise RuntimeError(f"missing {SIGNED_MAP}")
    return SIGNED_MAP.resolve().as_posix(), m.group(2)

_UTIL = re.compile(r"^Info:\s+(\w+):\s+(\d+)/\s*(\d+)\s+\d+%\s*$")


# ---------------------------------------------------------------- parsers (no tools needed)
def parse_utilisation(log_text):
    """nextpnr 'Device utilisation' block -> {type: {"used": u, "available": a}}."""
    out, inside = {}, False
    for line in log_text.splitlines():
        if line.startswith("Info: Device utilisation"):
            inside, out = True, {}
            continue
        if inside:
            m = _UTIL.match(line)
            if m:
                out[m.group(1)] = {"used": int(m.group(2)), "available": int(m.group(3))}
            elif out:
                inside = False
    return out


def ports_from_netlist(netlist, top):
    """Yosys JSON -> [(name, direction, width)] of the top module, in declaration order."""
    mod = netlist["modules"].get(top)
    if mod is None:
        raise ValueError(f"top module {top} not in netlist")
    return [(n, p["direction"], len(p["bits"])) for n, p in mod["ports"].items()]


def port_bits(ports):
    """[(name, direction, width)] -> pin names as nextpnr sees them (name, or name[i])."""
    names = []
    for n, _, w in ports:
        names += [n] if w == 1 else [f"{n}[{i}]" for i in range(w)]
    return names


def pin_plan(ports, io_sites):
    bits = port_bits(ports)
    return {"needed": len(bits), "available": len(io_sites), "fits": len(bits) <= len(io_sites),
            "by_port": {n: w for n, _, w in ports},
            "assignment": dict(zip(bits, io_sites)) if len(bits) <= len(io_sites) else {}}


def write_pcf(path, assignment):
    lines = ["# Generated by x2c (chip_flow.py): one IOBUF site per port bit"]
    lines += [f"set_io {name} {site}" for name, site in assignment.items()]
    Path(path).write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")


def frame_geometry(repo):
    """FrameBitsPerRow / MaxFramesPerCol from the fabric CSV (commented defaults count too)."""
    geo = {}
    for line in repo.read_text(FABRIC_CSV).splitlines():
        f = line.split(",")
        key = f[0].lstrip("#")
        if key in ("FrameBitsPerRow", "MaxFramesPerCol") and len(f) > 1 and f[1].strip().isdigit():
            geo[key] = int(f[1])
    if len(geo) != 2:
        raise ValueError(f"{FABRIC_CSV}: frame parameters not found: {geo}")
    return geo


def expected_bitstream_bytes(columns, rows, frames_per_col, frame_bits_per_row):
    """bit_gen.py layout: 20-byte header, per frame 4-byte header + rows * bits/8, 4-byte desync."""
    return 20 + columns * frames_per_col * (4 + rows * frame_bits_per_row // 8) + 4


def count_fasm_features(text):
    return sum(1 for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#"))


def classify(stage, log_tail, extra=None):
    """Deterministic failure cause for A3. Unknown text -> 'unknown' (never guessed)."""
    t = log_tail.lower()
    rules = [
        ("pins", "pin_budget_exceeded", lambda: True),
        ("synth", "syntax_error", lambda: "syntax error" in t),
        ("synth", "unknown_module", lambda: "is not part of the design" in t),
        ("synth", "ff_type_unsupported", lambda: "cannot be legalized" in t),
        ("pnr", "over_capacity", lambda: "no bels remaining" in t or bool((extra or {}).get("over"))),
        ("pnr", "routing_failed", lambda: "failed to route" in t or "routing failed" in t),
        ("check", "unconstrained_io", lambda: bool((extra or {}).get("unconstrained"))),
        ("check", "empty_fasm", lambda: (extra or {}).get("fasm_features") == 0),
        ("check", "bitstream_size_mismatch", lambda: "size" in (extra or {}).get("why", "")),
        ("check", "bitstream_audit_failed", lambda: "audit" in (extra or {})),
        ("bitstream", "python_module_missing", lambda: "no module named" in t),
    ]
    for st, cause, test in rules:  # see RULE_EVIDENCE for which rules were seen on real logs
        if st == stage and test():
            return cause
    return "unknown"


# Which classify() rules have been checked against real tool output (2026-11-12, Yosys 0.70+368,
# nextpnr-0.11.1-89). The others match plausible text and may need adjusting when first seen.
RULE_EVIDENCE = {
    "pin_budget_exceeded": "real (x2c pre-check, bitslice_acc_parallel)",
    "syntax_error": "real Yosys log (bitslice_acc_bad)",
    "unknown_module": "real Yosys log (instantiated missing module)",
    "ff_type_unsupported": "real Yosys 0.66 log (old Yosys rejecting the repo's FF list)",
    "over_capacity": "real nextpnr log (20 multipliers on 18 MACC blocks)",
    "unconstrained_io": "real nextpnr behaviour: it places a missing pin itself and exits 0",
    "routing_failed": "NOT yet seen on a real log",
    "empty_fasm": "real (earlier FABulous demo finding: exit 0 with nothing placed)",
    "bitstream_size_mismatch": "NOT yet seen on a real log",
    "bitstream_audit_failed": "real bitstreams with planted bit flips (tests/test_chip.py)",
    "python_module_missing": "real make log: the Makefile's python3 was OSS CAD Suite's, without fasm (2026-11-13)",
}

_AUDIT_CACHE = {}


def _chip_audit(repo, bit_bytes, fasm_text, profile_json):
    """V0 audit (chip/flow.py); the 41 MB spec is loaded once per process."""
    from x2c.chip.flow import audit_chip_bitstream, chip_fabric_profile
    key = str(repo.root)
    if key not in _AUDIT_CACHE:
        _AUDIT_CACHE[key] = chip_fabric_profile(repo, chip_profile=profile_json)
    prof, spec = _AUDIT_CACHE[key]
    return audit_chip_bitstream(bit_bytes, fasm_text, profile=prof, spec=spec)


def constrained_pins(pnr_log):
    return re.findall(r"^Info: constrained '([^']+)' to bel", pnr_log, re.M)


# ---------------------------------------------------------------- the flow (needs Ubuntu tools)
def _run(cmd, cwd, env, log_path):
    t0 = time.time()
    r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    Path(log_path).write_text(r.stdout + r.stderr)
    return r.returncode, r.stdout + r.stderr, round(time.time() - t0, 2)


MIN_YOSYS = (0, 70)          # the repo's synth options (-ff ...) need Yosys 0.70+; 0.66 fails with "Unknown option"


def tool_env(base=None):
    """PATH with the chip toolchain first: $CHIP_PY's folder (default: the Python running x2c, i.e. the project's .venv) and $CHIP_CAD/bin (default
    ~/tools/chip/oss-cad-suite/bin), when they exist. Same order as the chain's stage scripts: the repo Makefile runs
    bit_gen.py with the first python3 (needs fasm), and an older Yosys elsewhere on PATH must not win."""
    import os
    env = dict(base if base is not None else os.environ)
    home = Path(env.get("HOME", str(Path.home())))
    py = Path(env.get("CHIP_PY", sys.executable))          # the project environment has fasm (uv sync --all-extras)
    cad = Path(env.get("CHIP_CAD", home / "tools" / "chip" / "oss-cad-suite")) / "bin"
    first = [str(d) for d in (py.parent, cad) if d.is_dir()]
    env["PATH"] = os.pathsep.join(first + [env.get("PATH", "")])
    return env


def yosys_version(text):
    m = re.search(r"Yosys (\d+)\.(\d+)", text or "")
    return (int(m.group(1)), int(m.group(2))) if m else None


BUILD_ENV = ("PDK", "FABRIC", "TILE_LIBRARY", "CORNER")      # what the chip repo's makefile takes from the environment


def repo_content_digest(root):
    """Hash of every file's path and CONTENT outside .git (tree_fingerprint uses times, which differ in every clone)."""
    h = hashlib.sha256()
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d != ".git")
        for name in sorted(filenames):
            full = Path(dirpath) / name
            if name == ".git":
                continue
            data = os.readlink(full).encode() if full.is_symlink() else full.read_bytes()
            h.update(full.relative_to(root).as_posix().encode() + b"\0" + hashlib.sha256(data).digest())
    return h.hexdigest()


def tool_versions(env=None):
    """The versions of everything that turns RTL into a bitstream."""
    env = tool_env(env)

    def ask(*cmd):
        r = subprocess.run([shutil.which(cmd[0], path=env["PATH"]) or cmd[0], *cmd[1:]], capture_output=True, text=True, env=env)
        return (r.stdout + r.stderr).strip().splitlines()[0]
    fasm = "import importlib.metadata as m, sys; print(sys.version.split()[0], m.version('fasm'))"
    return {"yosys": ask("yosys", "-V"), "nextpnr": ask("nextpnr-generic", "--version"), "python_fasm": ask("python3", "-c", fasm)}


def build_key(rtl_files, top, profile, repo_digest, tools, env=None):
    """One hash over EVERY input of a build: the RTL, the top module, the chip repo's content, the pin sites, x2c's
    multiplier map and this file (the flow itself), the tool versions and the makefile's environment variables. The flow
    gives the same bitstream for the same inputs (checked: byte for byte on two machines), so an equal key means a
    rebuild could only repeat the same result (G102)."""
    env = os.environ if env is None else env
    sha = lambda data: hashlib.sha256(data).hexdigest()                                        # noqa: E731
    inputs = {"rtl": [[Path(f).name, sha(Path(f).read_bytes())] for f in rtl_files], "top": top,
              "chip_repo": repo_digest, "profile": sha(json.dumps(profile, sort_keys=True).encode()),
              "multiplier_map": sha(SIGNED_MAP.read_bytes()), "flow": sha(Path(__file__).read_bytes()),
              "tools": tools, "env": {k: env[k] for k in BUILD_ENV if k in env}}
    return sha(json.dumps(inputs, sort_keys=True).encode())


def run_flow(name, rtl_files, top, profile, repo=None, out_root=DEFAULT_OUT, env=None):
    repo = repo if isinstance(repo, ChipRepo) else ChipRepo(repo)
    env = tool_env(env)
    missing = [t for t in TOOLS if not shutil.which(t, path=env["PATH"])]
    if missing:
        raise RuntimeError(f"tools not found: {missing} (looked in $CHIP_PY's folder, $CHIP_CAD/bin and PATH)")
    ver = yosys_version(subprocess.run([shutil.which("yosys", path=env["PATH"]), "-V"], capture_output=True, text=True).stdout)
    if ver is None or ver < MIN_YOSYS:
        raise RuntimeError(f"Yosys {ver} found at {shutil.which('yosys', path=env['PATH'])}; the chip flow needs "
                           f"{MIN_YOSYS[0]}.{MIN_YOSYS[1]}+ (set CHIP_CAD to the chip OSS CAD Suite, default ~/tools/chip/oss-cad-suite)")
    if not re.fullmatch(r"[A-Za-z0-9_]+", name):
        raise ValueError("design name: letters, digits and _ only")
    work = Path(out_root) / name
    if work.exists():
        if not (work / "flow_report.json").is_file():
            raise ValueError(f"{work} exists and was not made by this runner; pick another --name")
        shutil.rmtree(work)  # only folders this runner made earlier are replaced
    (work / "rtl").mkdir(parents=True)
    # mark the folder as this runner's at once: if anything below crashes, the next run may still replace it
    (work / "flow_report.json").write_text(json.dumps({"design": name, "top": top, "status": "started"}) + "\n")
    rtl_local = []
    for f in rtl_files:
        dst = work / "rtl" / Path(f).name
        shutil.copyfile(f, dst)
        rtl_local.append("rtl/" + dst.name)
    mul_map, mul_args = multiplier_override(repo)
    (work / "Makefile").write_text(MAKEFILE.format(name=name, top=top, rtl=" ".join(rtl_local),
                                                   multiplier_map=mul_map, multiplier_args=mul_args),
                                   encoding="ascii", newline="\n")
    env["REPO"] = str(repo.root)
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    before = repo.tree_fingerprint()
    report = {"design": name, "top": top, "rtl": [Path(f).name for f in rtl_files], "stages": {},
              "status": None, "failure": None,
              "multiplier_map": {"file": "hardware/rtl/MACC_8x8_20_map_signed.v", "args": mul_args,
                                 "replaces": "ip/fabulous-tiles/primitives/MACC_8x8_20/yosys/techmap/MACC_8x8_20_map.v",
                                 "why": "the repo map is unsigned-only (signed multiplies wider than 8 bits were wrong)"}}

    def fail(stage, text, extra=None):
        tail = "\n".join(text.splitlines()[-25:])
        report["status"] = "failed"
        report["failure"] = {"stage": stage, "cause": classify(stage, tail, extra), "evidence": tail,
                             **({"details": extra} if extra else {})}

    rc, out, sec = _run(["make", "synth"], work, env, work / "synth.log")
    report["stages"]["synth"] = {"exit": rc, "seconds": sec}
    if rc != 0:
        fail("synth", out)
        return _finish(report, work, repo, before)

    ports = ports_from_netlist(json.loads((work / f"{top}.json").read_text()), top)
    plan = pin_plan(ports, profile["io"]["iobuf_site_list"])
    report["pins"] = {k: v for k, v in plan.items() if k != "assignment"}
    if not plan["fits"]:
        fail("pins", f"design needs {plan['needed']} I/O pins, fabric has {plan['available']} IOBUF sites",
             {"by_port": plan["by_port"]})
        return _finish(report, work, repo, before)
    write_pcf(work / "design.pcf", plan["assignment"])
    report["pins"]["assignment"] = plan["assignment"]

    for stage, target in (("pnr", "pnr"), ("bitstream", "bitstream"), ("hex", "hex")):
        rc, out, sec = _run(["make", target], work, env, work / f"{stage}.log")
        report["stages"][stage] = {"exit": rc, "seconds": sec}
        if stage == "pnr":
            report["utilisation"] = parse_utilisation(out)
            over = {k: v for k, v in report["utilisation"].items() if v["used"] > v["available"]}
            if rc != 0:
                fail(stage, out, {"over": over} if over else None)
                return _finish(report, work, repo, before)
            missing = sorted(set(plan["assignment"]) - set(constrained_pins(out)))
            if missing:
                fail("check", "nextpnr placed these pins without a constraint: " + ", ".join(missing),
                     {"unconstrained": missing})
                return _finish(report, work, repo, before)
        if rc != 0:
            fail(stage, out)
            return _finish(report, work, repo, before)

    fasm = work / f"{top}.fasm"
    n_feat = count_fasm_features(fasm.read_text()) if fasm.is_file() else 0
    bit = work / f"{top}.bit"
    size = bit.stat().st_size if bit.is_file() else 0
    geo = frame_geometry(repo)
    grid = profile["fabric"]["grid"]
    want = expected_bitstream_bytes(grid["columns"], grid["rows"], geo["MaxFramesPerCol"], geo["FrameBitsPerRow"])
    report["fasm_features"], report["bitstream_bytes"], report["bitstream_expected_bytes"] = n_feat, size, want
    if n_feat == 0:
        fail("check", "FASM has no features: the design was optimised away or nothing was placed",
             {"fasm_features": 0})
    elif size != want:
        fail("check", f"bitstream is {size} bytes, fabric layout implies {want}", {"why": "size"})
    else:
        audit = _chip_audit(repo, bit.read_bytes(), fasm.read_text(), profile)
        report["bitstream_audit"] = audit["summary"]
        (work / "bitstream_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
        if audit["ok"]:
            report["status"] = "ok"
        else:
            fail("check", "V0 bitstream audit failed: " + json.dumps(audit["summary"]), {"audit": audit["summary"]})
    return _finish(report, work, repo, before)


def _finish(report, work, repo, before):
    report["chip_repo_read_only"] = before == repo.tree_fingerprint()
    if not report["chip_repo_read_only"]:
        report["status"] = "failed"
        report["failure"] = {"stage": "repo", "cause": "chip_repo_modified", "evidence": "fingerprint changed"}
    (work / "flow_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
