"""x2c tcam: the team's TCAM search (BMsemi models.tcam.search) deployed on the chip's two X2 blocks, verified.

    uv run --with pillow x2c tcam                       # demo entries, the team's bus.jpg + test queries
    uv run --with pillow x2c tcam --image photo.jpg --query 0x36C8 --top-k 4
    uv run --with pillow x2c tcam --entries entries.json --sim     # Ubuntu: also on the chip repo's X2 Verilog model

The team's TCAM (TCAM_Search_FPGA) stores up to 32 ternary 16-bit keys on two 32x32 crossbars: each key bit uses a q
and a q-bar row, each key two columns (A and B). A query drives one row per compared bit; the column counts give
B - A, and Hamming distance = (compared bits - (B - A)) / 2. That is a binary 32x32 matrix-vector product per block,
which is exactly what the chip's X2 (RERAM_CIM_32x32, 1-bit cells, two blocks) computes.

What it does:
  1. encodes the entries into the two blocks' cells (our own encoder) and checks them against the team's encoder
  2. runs every query on the X2 golden model (the Python model checked against the chip repo's Verilog X2);
     --sim (Ubuntu, needs iverilog): also on the Verilog X2 itself, which must give the same counts
  3. turns the counts into matches (Hamming distance, TDC code) and checks every match of every query against the
     team's own search (BMsemi_Model bm_models/models/tcam.py, the platform's models.tcam.search)
  4. writes deploy/tcam/: report.json, results.json + results.txt (matches per query), entries.json, x2_program.npz
Evidence: X2 golden model (+ Verilog X2 with --sim) vs the team's TCAM code; the B - A step runs on the host
(an eFPGA operator for it is not built); NOT the configured fabric, NOT silicon.
"""
import argparse
import base64
import json
import random
import time
from pathlib import Path

import numpy as np

from x2c import paths
from x2c.chip import x2 as x2c_x2
from x2c.chip.x2 import MODE_COMPUTE, MODE_SET, Scenario, VENDOR_CFG, X2Golden

ROOT = paths.ROOT
OUT = ROOT / "deploy" / "tcam"
BITS, ROWS, COLS, PER_BLOCK, BLOCKS = 16, 32, 32, 16, 2
ENTRIES = PER_BLOCK * BLOCKS
FULL = (1 << BITS) - 1
TEAM_IMAGE = ROOT / ("BMsemi_Model/projects/2_building_blocks/TCAM_Search_FPGA/zcu106_tcam_rag_flow/deploy/"
                     "tcam_yolo_shared_pe/bus.jpg")
# the team's ZCU106 run of bus.jpg (zcu106_tcam_rag_flow/README.md, "Verified ZCU106 Result"): visual_key 0x36C8,
# second run a TCAM hit with Hamming distance 0 and TDC code 32
TEAM_BOARD_KEY = 0x36C8
EVIDENCE = ("X2 golden model{} vs the team's TCAM code (models.tcam.search); B - A on the host; "
            "NOT the configured fabric, NOT silicon")


def word(v, name):
    x = int(v, 0) if isinstance(v, str) else int(v)
    if not 0 <= x <= FULL:
        raise ValueError(f"{name} must be a 16-bit value (0..65535 or '0x....'), got {v!r}")
    return x


# ---------------------------------------------------------------- encoding (ours; checked against the team's)
def query_rows(query, care=FULL):
    """One active row per compared bit: row 2b for a 1 (q), row 2b+1 for a 0 (q-bar)."""
    return [1 if (care >> (r // 2)) & 1 and ((query >> (r // 2)) & 1) == (r % 2 == 0) else 0 for r in range(ROWS)]


def bank(entries, block):
    """32x32 cells of one block: entry slot s (local) uses column 2s (A) and 2s+1 (B). A key bit 1 puts a cell at
    (q row, B) and (q-bar row, A); a 0 the other way round; a don't-care bit leaves both rows empty."""
    m = np.zeros((ROWS, COLS), dtype=np.int64)
    for e in entries:
        s = e["slot"] - block * PER_BLOCK
        if not 0 <= s < PER_BLOCK:
            continue
        for b in range(BITS):
            if not (e["care"] >> b) & 1:
                continue
            one = (e["key"] >> b) & 1
            m[2 * b, 2 * s + (1 if one else 0)] = 1
            m[2 * b + 1, 2 * s + (0 if one else 1)] = 1
    return m


def scenario(block, cells, queries):
    """The block's command stream: SET every 1-cell, then one COMPUTE stream per query (rows driven with pwm 1)."""
    beats = [(MODE_SET, int(r), int(c), 0, False, False) for r, c in zip(*np.nonzero(cells))]
    xs = []
    for q, care in queries:
        x = query_rows(q, care)
        xs.append(x)
        beats += X2Golden(VENDOR_CFG).matvec_beats([1 if v else None for v in x])
    expect = [[int(sum(x[r] * cells[r, c] for r in range(ROWS))) for c in range(COLS)] for x in xs]
    return Scenario(f"tcam_block{block}", f"TCAM block {block}: {int(cells.sum())} cells set, {len(queries)} searches",
                    VENDOR_CFG, beats, {"W": cells.tolist(), "xs": xs, "expect": expect})


def counts(results, n):
    """COMPUTE results -> n vectors of 32 column counts (results come column by column per stream)."""
    comp = [r for r in results if r.mode == MODE_COMPUTE]
    if len(comp) != n * COLS:
        raise RuntimeError(f"expected {n * COLS} COMPUTE results, got {len(comp)}")
    out = []
    for i in range(n):
        v = [0] * COLS
        for r in comp[i * COLS:(i + 1) * COLS]:
            v[r.col] = r.count
        out.append(v)
    return out


def matches(entries, c0, c1, query, care):
    """The host step: per entry, B - A from the two columns, Hamming distance and TDC code (the team's formulas)."""
    out = []
    for e in entries:
        blk, s = divmod(e["slot"], PER_BLOCK)
        col = (c0, c1)[blk]
        a, b = col[2 * s], col[2 * s + 1]
        compared = bin(e["care"] & care).count("1")
        diff = b - a
        if compared - diff < 0 or (compared - diff) & 1:
            raise RuntimeError(f"slot {e['slot']}: A={a} B={b} is impossible for {compared} compared bits")
        out.append({"slot": e["slot"], "chunk_id": e["chunk_id"], "key": e["key"], "care": e["care"], "a_current": a,
                    "b_current": b, "b_minus_a": diff, "tdc_code": diff + compared, "hamming_distance": (compared - diff) // 2,
                    "compared_bits": compared})
    return sorted(out, key=lambda m: (m["hamming_distance"], -m["compared_bits"], m["slot"]))


# ---------------------------------------------------------------- the team's code (read-only, imported in place)
def team():
    try:
        from BMsemi_Model.bm_models.models import tcam as t
    except ModuleNotFoundError as e:
        raise SystemExit("BMsemi_Model is needed (clone it into the project folder at the pinned commit)") from e
    return t


def fingerprint(path):
    t = team()
    _, fp = t._mods()
    return t._fingerprint(base64.b64encode(Path(path).read_bytes()).decode(), fp)


def demo_entries(seed=0):
    """The team's example entry (key 0x36C8, chunk 1) in slot 0, 31 random keys, every fourth with don't-care bits."""
    rnd = random.Random(seed)
    out = [{"slot": 0, "key": TEAM_BOARD_KEY, "care": FULL, "chunk_id": 1}]
    for s in range(1, ENTRIES):
        out.append({"slot": s, "key": rnd.randrange(1 << BITS), "care": FULL if s % 4 else rnd.randrange(1, 1 << BITS),
                    "chunk_id": 100 + s})
    return out


def load_entries(path):
    raw = json.loads(Path(path).read_text())
    if not isinstance(raw, list) or not 1 <= len(raw) <= ENTRIES:
        raise SystemExit(f"--entries: a JSON list of 1..{ENTRIES} objects {{key, chunk_id, care?, slot?}}")
    out, used = [], set()
    for i, e in enumerate(raw):
        s = int(e.get("slot", i))
        if s in used or not 0 <= s < ENTRIES:
            raise SystemExit(f"--entries[{i}]: slot {s} repeated or outside 0..{ENTRIES - 1}")
        used.add(s)
        out.append({"slot": s, "key": word(e["key"], "key"), "care": word(e.get("care", FULL), "care"),
                    "chunk_id": int(e["chunk_id"])})
    return out


def test_queries(entries, seed=0):
    """Exact keys, keys with 1 and 3 flipped bits, a masked query and random words: hits, near misses and misses."""
    rnd = random.Random(seed + 1)
    k = entries[0]["key"]
    q = [(k, FULL, "entry 0 exact"), (k ^ 0x0001, FULL, "entry 0, 1 bit flipped"), (k ^ 0x0109, FULL, "entry 0, 3 bits flipped"),
         (k ^ 0xFF00, 0x00FF, "entry 0, low byte only compared")]
    if len(entries) > 5:
        q.append((entries[5]["key"], FULL, "entry 5 exact"))
    q += [(rnd.randrange(1 << BITS), FULL, f"random {i}") for i in range(6)]
    return q


def run_rtl(scenarios, out):
    from x2c.chip.flow import ChipRepo
    from x2c.chip.x2 import compare, write_vectors
    from x2c.commands.sim import simulate
    repo = ChipRepo(None)
    before = repo.tree_fingerprint()
    for sc in scenarios:
        write_vectors(out / (sc.name + ".vec"), sc)
    simulate(repo, out, scenarios)
    reps = [compare(sc, (out / (sc.name + ".sim.txt")).read_text()) for sc in scenarios]
    return reps, before == repo.tree_fingerprint()


def main_tcam(argv=None):
    ap = argparse.ArgumentParser(prog="x2c tcam", description=__doc__.split("\n")[0])
    ap.add_argument("--entries", help="JSON list of {key, chunk_id, care?, slot?} (default: demo entries)")
    ap.add_argument("--query", action="append", default=[], help="16-bit query word, e.g. 0x36C8 (repeatable)")
    ap.add_argument("--care", default="0xFFFF", help="query care mask for --query (default all 16 bits)")
    ap.add_argument("--image", action="append", default=[], help="PNG/JPEG: searched by its 16-bit fingerprint (repeatable)")
    ap.add_argument("--top-k", type=int, default=4)
    ap.add_argument("--max-hamming", type=int, default=0, help="a match within this distance is a hit (default 0)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sim", action="store_true", help="Ubuntu: also run both blocks on the chip repo's Verilog X2 (iverilog)")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    t0 = time.time()
    if not 1 <= a.top_k <= ENTRIES or a.max_hamming < 0:
        raise SystemExit(f"--top-k must be 1..{ENTRIES} and --max-hamming >= 0")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t = team()
    pe, _ = t._mods()
    entries = load_entries(a.entries) if a.entries else demo_entries(a.seed)

    queries, image_keys = [], {}
    images = a.image or ([str(TEAM_IMAGE)] if TEAM_IMAGE.is_file() and not a.query else [])
    for img in images:
        k = fingerprint(img)
        image_keys[Path(img).name] = f"0x{k:04X}"
        queries.append((k, FULL, f"image {Path(img).name}"))
    care = word(a.care, "--care")
    queries += [(word(q, "--query"), care, f"query {q}") for q in a.query]
    if not a.query and not a.image:
        queries += test_queries(entries, a.seed)
    if any(c == 0 for _, c, _ in queries):
        raise SystemExit("a query must compare at least one bit (care mask 0)")

    # 1. cells, checked against the team's encoder
    cells = [bank(entries, b) for b in range(BLOCKS)]
    team_entries = [pe.TcamEntry(e["slot"], e["key"], e["care"], e["chunk_id"]) for e in entries]
    banks_ok = all(np.array_equal(cells[b], np.asarray(pe.encode_tcam_bank(team_entries, b), dtype=np.int64))
                   for b in range(BLOCKS))
    # 2. the two X2 blocks (golden model; --sim: also the Verilog model)
    qs = [(q, c) for q, c, _ in queries]
    scenarios = [scenario(b, cells[b], qs) for b in range(BLOCKS)]
    golden = [counts(sc.expected(), len(qs)) for sc in scenarios]
    numeric_ok = all(golden[b] == sc.numeric_check["expect"] for b, sc in enumerate(scenarios))
    rtl, repo_unchanged = None, None
    used = golden
    if a.sim:
        reps, repo_unchanged = run_rtl(scenarios, out)
        from x2c.chip.x2 import parse_log
        rtl = {"pass": all(r["pass"] for r in reps) and repo_unchanged, "chip_repo_read_only": repo_unchanged,
               "blocks": [{k: r.get(k) for k in ("scenario", "pass", "beats", "cycles", "mismatch_count", "bench_problems")}
                          for r in reps]}
        used = [counts(parse_log((out / (sc.name + ".sim.txt")).read_text())[0], len(qs)) for sc in scenarios]
    # 3. matches vs the team's search
    results, same = [], True
    for i, (q, c, label) in enumerate(queries):
        ours = matches(entries, used[0][i], used[1][i], q, c)
        ref = t.search({"entries": [{k: e[k] for k in ("slot", "key", "care", "chunk_id")} for e in entries],
                        "query": q, "query_care": c, "top_k": ENTRIES, "max_hamming": a.max_hamming})
        keys = ("slot", "a_current", "b_current", "b_minus_a", "tdc_code", "hamming_distance", "compared_bits")
        agree = [{k: m[k] for k in keys} for m in ours] == [{k: m[k] for k in keys} for m in ref["matches"]]
        same &= agree
        best = ours[0]
        hit = best["hamming_distance"] <= a.max_hamming and best["compared_bits"] > 0
        results.append({"query": f"0x{q:04X}", "care": f"0x{c:04X}", "source": label, "hit": hit,
                        "chunk_id": best["chunk_id"] if hit else None,
                        "matches": [dict(m, key=f"0x{m['key']:04X}", care=f"0x{m['care']:04X}") for m in ours[:a.top_k]],
                        "same_as_team_search": agree, "team_hit": ref["hit"], "team_chunk_id": ref["chunk_id"]})

    checks = {"cells_match_team_encoder": banks_ok, "x2_counts_equal_rows_times_cells": numeric_ok,
              "matches_equal_team_search": same}
    if rtl is not None:
        checks["verilog_x2_equals_golden"] = rtl["pass"]
    board = None
    if TEAM_IMAGE.name in image_keys:
        import importlib.util
        lib = "opencv (INTER_AREA)" if importlib.util.find_spec("cv2") else "pillow (the team's fallback when OpenCV is missing)"
        board = {"image": TEAM_IMAGE.name, "fingerprint": image_keys[TEAM_IMAGE.name], "resize_library": lib,
                 "team_board_visual_key": f"0x{TEAM_BOARD_KEY:04X}",
                 "same": image_keys[TEAM_IMAGE.name] == f"0x{TEAM_BOARD_KEY:04X}",
                 "note": ("finding for the team: their fingerprint (fingerprint.visual_fingerprint) gives 0x36C8 for bus.jpg with "
                          "OpenCV but 0x36CC with the Pillow fallback, so a cached image can miss when OpenCV is not installed; "
                          "not a check of this deployment (the search itself is checked above)")}
    f = x2c_x2.facts()
    pc, mv, bt, mhz = (f[k]["value"] for k in ("program_cycles_per_cell", "mvm_cycles", "beat_cycles", "clock_mhz"))
    set_cells = [int(c.sum()) for c in cells]
    per_search = mv + bt * max(sum(query_rows(q, c)) for q, c in qs)          # both blocks at once
    timing = {"program_commands": set_cells, "program_cycles_once": max(set_cells) * pc,
              "search_cycles": per_search, "search_us": round(per_search / mhz, 1), "clock_mhz": mhz,
              "searches_per_second": round(mhz * 1e6 / per_search),
              "note": "behavioral X2 timing (fitted); 1-bit cells, so the INT4 programming accuracy study does not apply"}
    report = {"workload": "tcam", "model": "TCAM_Search_FPGA (models.tcam.search)", "ok": all(checks.values()),
              "checks": checks, "entries": len(entries), "searches": len(queries), "hits": sum(r["hit"] for r in results),
              "x2_blocks": BLOCKS, "cell_bits": 1, "cells_set": set_cells, "image_fingerprints": image_keys,
              "team_board_record": board, "timing": timing, "simulation_verilog": rtl,
              "efpga": "B - A, Hamming distance and the best match run on the host here (an eFPGA operator is not built)",
              "seconds": round(time.time() - t0, 1), "evidence_level": EVIDENCE.format(" + the chip repo's Verilog X2" if rtl else "")}
    (out / "report.json").write_text(json.dumps(report, indent=1))
    (out / "results.json").write_text(json.dumps(results, indent=1))
    (out / "entries.json").write_text(json.dumps([dict(e, key=f"0x{e['key']:04X}", care=f"0x{e['care']:04X}") for e in entries], indent=1))
    np.savez_compressed(out / "x2_program.npz", **{f"block{b}__levels": cells[b].astype(np.uint8) for b in range(BLOCKS)})
    lines = [f"TCAM on the chip's two X2 blocks: {len(entries)} entries, {len(queries)} searches"]
    for r in results:
        m = r["matches"][0]
        lines.append(f"  {r['query']} ({r['source']}): {'HIT chunk ' + str(r['chunk_id']) if r['hit'] else 'miss'}"
                     f" | best slot {m['slot']} key {m['key']} Hamming {m['hamming_distance']} TDC {m['tdc_code']}"
                     f" | team search agrees: {r['same_as_team_search']}")
    (out / "results.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    for k, v in checks.items():
        print(f"  {k}: {v}")
    if board:
        print(f"  bus.jpg fingerprint {board['fingerprint']} with {board['resize_library']} "
              f"(team's ZCU106 run: {board['team_board_visual_key']}; same: {board['same']})")
    print(f"  X2 timing (behavioral): {timing['search_us']} us per search on both blocks at {mhz} MHz")
    print(f"  bundle: {out.as_posix()}/  (report.json, results.json, results.txt, entries.json, x2_program.npz)")
    print(f"TCAM DEPLOYMENT {'VERIFIED' if report['ok'] else 'FAILED'}   [{report['evidence_level']}]")
    return 0 if report["ok"] else 1
