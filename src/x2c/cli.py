"""x2c: one command for the whole project.

    x2c                          list every command
    x2c <command> --help         that command's own options
    x2c pipeline                 everything, in order, one summary (reports/pipeline/REPORT.md)

Commands marked [Linux] need the chip tools (Yosys, nextpnr, Icarus): run them in the Ubuntu terminal.
"""
import json
import os
import platform
import runpy
import shutil
import subprocess
import sys
import time

from x2c import paths

ANY, LINUX = "any", "Linux"

# group title -> {command: (module under x2c, where it runs, what it does)}
GROUPS = {
    "Run everything": {
        "pipeline": ("commands.pipeline", LINUX, "every stage in order, one summary in reports/pipeline/REPORT.md"),
        "recheck": ("@recheck", LINUX, "after a new X2 model ($BM_X2_REPO): profile, config, X2 check, engine, deploy"),
        "status": ("@status", ANY, "chip status: builds, timing, audits, chain, X2 facts still missing"),
        "test": ("@test", ANY, "the test suite (pytest; arguments pass through)"),
    },
    "Deploy a model": {
        "convert": ("commands.convert:main_convert", ANY, "ONNX / Keras / TensorFlow model -> fully INT8 .tflite, checked against the original"),
        "deploy": ("commands.deploy:main_deploy", ANY, "x2c deploy MODEL: a team model (yolo26n, mobilenetv2, deepgate, mnist, tcam), a .tflite, or .onnx/.keras (converted)"),
        "replay": ("commands.deploy:main_replay", ANY, "re-run a bundle from its files alone (e.g. x2c replay deploy/mnist)"),
        "package": ("commands.deploy:main_package", ANY, "the chip program: exact bytes per X2 layer for the host (--sim: replay on the engine RTL)"),
        "run": ("commands.deploy:main_run", ANY, "run a deployed model on any input: bytes made per input, sent to the engine (--engine rtl on Linux)"),
        "bmsemi": ("commands.doctor:main_bmsemi", ANY, "which BMsemi_Model commit is used; pin the team's newest one (x2c bmsemi pin latest)"),
        "tcam": ("commands.tcam:main_tcam", ANY, "the team's TCAM search on the two X2 blocks, checked against their code (--sim on Linux)"),
        "fix": ("commands.deploy:main_fix", ANY, "fix agent: a deploy that is not exact -> X2-path fix on a branch you merge (--demo-bug: free demo)"),
    },
    "Build and prove the chip design": {
        "build": ("commands.chip:main_build", LINUX, "Verilog -> Yosys -> nextpnr -> bitstream (e.g. --example x2_engine2_4bit)"),
        "audit": ("commands.chip:main_audit", ANY, "V0: decode a chip bitstream, every required bit"),
        "chain": ("commands.chip:main_chain", LINUX, "A2 operators on the chip (--op all --target chip --runner native)"),
        "formal": ("commands.chip:main_formal", LINUX, "proofs for all inputs, engine bounded check, Verilator lint"),
    },
    "Simulate the X2 path (add --sim)": {
        "sim x2": ("commands.sim:main_x2", LINUX, "Python X2 golden == the X2 developer's Verilog model"),
        "sim pack": ("commands.sim:main_pack", LINUX, "weight packing and command stream"),
        "sim recombine": ("commands.sim:main_recombine", LINUX, "recombiner Verilog"),
        "sim engine2": ("commands.sim:main_engine2", LINUX, "engine with two X2 blocks (the deployment engine)"),
        "sim layers": ("commands.sim:main_layers", LINUX, "every real MobileNetV2 layer shape"),
        "sim fabric": ("commands.sim:main_fabric", LINUX, "the engine's real bitstream on the chip's configured fabric RTL"),
    },
    "Describe the chip": {
        "chip profile": ("commands.chip:main_profile", ANY, "chip resources read from sky130-reram-fpga -> config/chip_profile.json"),
        "chip config": ("commands.chip:main_config", ANY, "config/hardware_config.json for A1"),
        "chip costs": ("chip.fabric:main_costs", ANY, "measured fabric cost per block (engine, relu, add, requant)"),
        "flow": ("commands.flow:main", ANY, "a model + its mapping file -> every layer on the X2 crossbars, chained to the final output, checked against TFLite; agents only on failure"),
        "mapped": ("commands.mapped:main", ANY, "a model's layers on the X2 crossbars as its mapping file says (any model, all or some layers), checked against TFLite"),
        "compare": ("commands.compare:main", ANY, "a layer on the X2 crossbars vs a reference's float embedding values (CSV or .npy)"),
        "block": ("commands.block:main", ANY, "the eFPGA block (Verilog) for each INT8 ADD / SUB of a model that needs rescaling; --verify checks every input pair"),
        "coverage": ("commands.coverage:main", ANY, "where every op of an INT8 .tflite model runs (X2 crossbars or host), and whether moving host ops to the eFPGA would help"),
        "layer": ("commands.layer:main", ANY, "one YOLO26n layer on the X2 crossbars as the team's mapping file says, checked against TFLite"),
        "mapping": ("compiler.maestro:main", ANY, "a team mapping file (.m): checked against the crossbars and the model (YOLO26n's mapping)"),
        "backend": ("chip.backends:main_backend", ANY, "X2 software models behind one contract (ours; the team's Neuromorphic_X1 with $BM_X1_REPO), each checked exact"),
    },
    "Agents": {
        "agent a1": ("commands.agents:main_agent_a1", ANY, "A1: partition + X2 schedule (LLM proposes, code validates)"),
        "agent a2": ("commands.agents:main_agent_a2", ANY, "A2: Verilog for a fabric operator, checked by Yosys vs NumPy"),
        "agent a3": ("commands.agents:main_agent_a3", ANY, "A3: names the cause of a failed chain run on the chip"),
        "agent a4": ("commands.agents:main_agent_a4", ANY, "A4: verification agent (generated tests, the oracle decides)"),
        "eval compare": ("commands.agents:main_eval_compare", ANY, "models side by side, from the saved agent runs (no new cost)"),
        "eval a1": ("commands.agents:main_eval_a1", ANY, "A1 on every team graph: legal plan, and its schedule vs code's best"),
        "eval a3": ("commands.agents:main_eval_a3", ANY, "A3 benchmark on injected bugs (+ --cases: confirmed real failures)"),
        "casebook": ("verification.casebook:main", ANY, "real failures A3 saw: confirm their cause to add them to A3's benchmark"),
        "eval a4": ("commands.agents:main_eval_a4", ANY, "A4 generated vs fixed tests on planted bugs"),
        "eval agents": ("commands.agents:main_eval_agents", ANY, "A1-A4 in one go: one table with every result and the total cost"),
        "eval filter-probe": ("commands.agents:main_filter_probe", ANY, "which OpenRouter hosts refuse which content (paid, < $0.01)"),
        "eval a4-mutants": ("commands.agents:main_eval_a4_mutants", ANY, "A4 tests vs auto-generated bugs in the X2 simulator code (free with mock)"),
        "eval yolo-int8": ("commands.evals:main_eval_yolo_int8", ANY, "YOLO26n fully INT8: all 102 convs on the X2 path, bit-exact vs TFLite (--rtl N: engine RTL)"),
        "eval epilogue": ("commands.evals:main_eval_epilogue", ANY, "requant + SiLU on the chip for convs that fit one tile, bit-exact vs TFLite"),
        "eval mutation": ("commands.evals:main_eval_mutation", ANY, "auto-generated bugs vs the RTL checker's tests (free; SAT labels survivors)"),
        "eval code-mutants": ("commands.evals:main_eval_code_mutants", ANY, "auto-generated bugs in the compiler's own Python vs its tests (free)"),
    },
    "Check the setup": {
        "doctor env": ("commands.doctor:main_env", ANY, "Python, packages and BMsemi_Model found"),
        "doctor llm": ("commands.doctor:main_llm", ANY, "LLM keys and models answer (OpenRouter / Groq)"),
    },
}
COMMANDS = {name: spec for group in GROUPS.values() for name, spec in group.items()}
PREFIXES = sorted({name.split()[0] for name in COMMANDS if " " in name})       # sim, chip, agent, ...

# after a new X2 model: every step that depends on it, in order
RECHECK = [("chip profile", []), ("chip config", []), ("sim x2", ["--sim"]), ("sim pack", ["--sim"]),
           ("sim engine2", ["--sim"]), ("deploy", ["--workload", "mnist", "--sim"]),
           ("deploy", ["--workload", "mobilenetv2", "--sim"])]


def on_linux():
    return platform.system() == "Linux"


def tools_ready():
    return all(shutil.which(t) for t in ("yosys", "nextpnr-generic", "iverilog", "vvp"))


def show_list(only=None):
    print(__doc__.strip().split("\n\n")[0])
    if on_linux():
        print(f"\nchip tools: {'found' if tools_ready() else 'NOT on PATH (run your toolchain export line)'}")
    for title, cmds in GROUPS.items():
        names = [n for n in cmds if only is None or n.split()[0] == only]
        if not names:
            continue
        print(f"\n{title}")
        for n in names:
            print(f"  {n:18s} {cmds[n][2]}{'  [Linux]' if cmds[n][1] == LINUX else ''}")
    print("\nx2c <command> --help for its options.   Repository upkeep: python tools/prepush_check.py "
          "(before every push)")
    return 0


def _exit_code(code):
    if code is None:
        return 0
    if isinstance(code, int):
        return code
    print(code, file=sys.stderr)
    return 1


def status():
    from x2c.verification.agent_tools import chip_status__chip_tools as chip_status
    print(json.dumps(chip_status(), indent=1, default=str))
    return 0


def recheck():
    from x2c.chip.flow import x2_model_label
    print(f"X2 model used: {x2_model_label()}")
    rows = []
    for name, args in RECHECK:
        line = f"x2c {name} {' '.join(args)}".strip()
        print(f"\n===== {line}")
        t = time.time()
        rc = subprocess.run([sys.executable, "-m", "x2c", *name.split(), *args], cwd=paths.ROOT).returncode
        rows.append((line, rc, time.time() - t))
    print("\n===== SUMMARY")
    for line, rc, sec in rows:
        print(f"  {'PASS' if rc == 0 else 'FAIL'}  {sec:7.0f} s  {line}")
    bad = sum(1 for _, rc, _ in rows if rc)
    print(f"{len(rows) - bad}/{len(rows)} passed")
    return 1 if bad else 0


def run(name, args):
    """Run one command in this process, exactly as `python <its module>` would."""
    module, where, _ = COMMANDS[name]
    if where == LINUX and not on_linux() and not {"--help", "-h", "--plan"} & set(args):
        print(f"'x2c {name}' needs the chip tools: run it in the Ubuntu terminal:  x2c {name} {' '.join(args)}".rstrip())
        return 2
    os.chdir(paths.ROOT)                       # commands read and write project folders (reports/, chip_build/, ...)
    if str(paths.ROOT) not in sys.path:       # BMsemi_Model is a folder in the project, not an installed package
        sys.path.append(str(paths.ROOT))
    if module.startswith("@") and {"-h", "--help"} & set(args):
        print(f"x2c {name}: {COMMANDS[name][2]}")
        return 0
    if module == "@status":
        return status()
    if module == "@recheck":
        return recheck()
    sys.argv = [f"x2c {name}", *(args or (["-q"] if module == "@test" else []))]
    try:
        if module == "@test":
            runpy.run_module("pytest", run_name="__main__")
            return 0
        mod, _, func = module.partition(":")           # "commands.sim:main_x2" -> x2c.commands.sim.main_x2()
        if not func:
            runpy.run_module(f"x2c.{mod}", run_name="__main__")   # sys.argv[0] stays "x2c <command>" for --help
            return 0
        import importlib
        return _exit_code(getattr(importlib.import_module(f"x2c.{mod}"), func)())
    except SystemExit as e:
        return _exit_code(e.code)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "help", "list"):
        return show_list()
    if argv[0] in PREFIXES:
        if len(argv) == 1 or argv[1] in ("-h", "--help"):
            return show_list(only=argv[0])
        name, args = f"{argv[0]} {argv[1]}", argv[2:]
    else:
        name, args = argv[0], argv[1:]
    if name not in COMMANDS:
        print(f"unknown command 'x2c {name}'. Run x2c to list the commands.")
        return 2
    return run(name, args)


if __name__ == "__main__":
    sys.exit(main())
