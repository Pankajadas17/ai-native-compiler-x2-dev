"""The X2 path of the compiler, in order: placement on the 32 x 32 blocks (chip view), packing a layer into X2
commands (x2_pack), the two-block schedule (x2_schedule), and the fast model of the same arithmetic (x2_fast)."""
import numpy as np
import x2c.chip.x2 as x2_facts
from dataclasses import dataclass
from dataclasses import field
from math import ceil


# ====================================================================================================
# placement: chip view of matrix layers on the real X2 (32 x 32 crossbars; hw x2.blocks of them, 512 since G87).
# ====================================================================================================

def cells_per_weight(hw):
    w = hw["weights"]
    return w["sign_factor"] * ceil(w["magnitude_bits"] / hw["x2"]["cell_bits"])


def layer_shape(a):
    """(groups, rows needed per group, columns needed per group) for one matrix layer."""
    g = a.get("groups", 1)
    taps = (a["C"] // g) * a["R"] * a["S"]
    outs = a["K"] // g
    return g, taps, outs


def place_groups(a, hw):
    """Explicit placement (first-fit, diagonal fill) of every block of a layer.

    A block is (group, row fold, column chunk). Returns a list of tiles; each tile is a list of
    [group, row_off, col_off, r0, c0, nrows, ncols]: rows row_off..+nrows of the group's taps and
    columns col_off..+ncols of the group's output cells sit at (r0, c0) in the 32 x 32 tile."""
    rows, cols = hw["x2"]["rows"], hw["x2"]["cols"]
    g, taps, outs = layer_shape(a)
    ocols = outs * cells_per_weight(hw)
    tiles = []
    for grp in range(g):
        for ro in range(0, taps, rows):
            for co in range(0, ocols, cols):
                nr, nc = min(rows, taps - ro), min(cols, ocols - co)
                for t in tiles:
                    if t["r"] + nr <= rows and t["c"] + nc <= cols:
                        t["blocks"].append([grp, ro, co, t["r"], t["c"], nr, nc]); t["r"] += nr; t["c"] += nc
                        break
                else:
                    tiles.append({"r": nr, "c": nc, "blocks": [[grp, ro, co, 0, 0, nr, nc]]})
    return [t["blocks"] for t in tiles]


def check_placement(a, hw, placement):
    """Independent check of ANY placement (planner's or proposed). Returns a list of errors."""
    rows, cols = hw["x2"]["rows"], hw["x2"]["cols"]
    g, taps, outs = layer_shape(a)
    ocols = outs * cells_per_weight(hw)
    errs, cover = [], {}
    if not isinstance(placement, list):
        return ["placement must be a list of tiles"]
    for ti, tile in enumerate(placement):
        rr, cc = [], []
        for b in tile if isinstance(tile, list) else []:
            if not (isinstance(b, list) and len(b) == 7 and all(isinstance(v, int) for v in b)):
                errs.append(f"tile {ti}: bad block {b}"); continue
            grp, ro, co, r0, c0, nr, nc = b
            if not (0 <= grp < g and nr > 0 and nc > 0 and r0 >= 0 and c0 >= 0 and r0 + nr <= rows and c0 + nc <= cols):
                errs.append(f"tile {ti}: block {b} outside the {rows} x {cols} array or group range"); continue
            if not (0 <= ro and ro + nr <= taps and 0 <= co and co + nc <= ocols):
                errs.append(f"tile {ti}: block {b} outside its group's {taps} x {ocols} weight matrix"); continue
            rr.append((r0, r0 + nr)); cc.append((c0, c0 + nc))
            for r in range(ro, ro + nr):
                key = (grp, r)
                cover.setdefault(key, []).append((co, co + nc))
        # blocks in one tile share one MVM: they need their own input rows AND their own output columns
        for spans, what in ((rr, "rows"), (cc, "columns")):
            spans = sorted(spans)
            if any(a1[1] > a2[0] for a1, a2 in zip(spans, spans[1:])):
                errs.append(f"tile {ti}: blocks share {what}")
    for grp in range(g):
        for r in range(taps):
            got = sorted(cover.get((grp, r), []))
            pos = 0
            for lo, hi in got:
                if lo != pos:
                    break
                pos = hi
            if pos != ocols or len(got) != len(set(got)) or sum(h - l for l, h in got) != ocols:
                errs.append(f"group {grp} tap {r}: weight columns not covered exactly once")
                return errs
    return errs


def layer_tiles(a, hw):
    return len(place_groups(a, hw))


def area_lower_bound(a, hw):
    return -(-layer_cells(a, hw) // (hw["x2"]["rows"] * hw["x2"]["cols"]))


def layer_cells(a, hw):
    """Cells that hold weights (upper bound on cells to program; the exact number depends on the values)."""
    g, taps, outs = layer_shape(a)
    return g * taps * outs * cells_per_weight(hw)


def mvm_count(a, out_numel):
    """Crossbar MVMs per tile per inference = output positions (out elements / K)."""
    return max(1, out_numel // a["K"])


def cycles(hw, a, out_numel, tiles):
    t = hw["x2"]["timing_cycles"]
    rows, cols = hw["x2"]["rows"], hw["x2"]["cols"]
    per_mvm = rows + t["compute"] + cols                # beats + COMPUTE_DELAY + one result per column (lower bound)
    return {"compute": tiles * mvm_count(a, out_numel) * per_mvm,
            "program_upper": layer_cells(a, hw) * t["program"]}


def best_resident_set(layers, blocks, keep_free=1):
    """layers: {name: {"tiles": t, "program_upper": c}}. Keep the set of layers programmed that saves the most
    programming per inference. If any layer is left streamed, `keep_free` blocks stay free to stream into it.
    Exact 0/1 knapsack over tiles (G87: 512 blocks; the old exhaustive search only worked for 2)."""
    names = sorted(layers)
    if sum(layers[n]["tiles"] for n in names) <= blocks:
        return names
    cap = max(0, blocks - max(1, keep_free))
    best = [(0, ())] * (cap + 1)                       # best[c] = (saved, chosen names) using at most c tiles
    for n in names:
        t, v = layers[n]["tiles"], layers[n]["program_upper"]
        if t > cap:
            continue
        for c in range(cap, t - 1, -1):
            cand = (best[c - t][0] + v, best[c - t][1] + (n,))
            if cand[0] > best[c][0] or (cand[0] == best[c][0] and sorted(cand[1]) < sorted(best[c][1])):
                best[c] = cand
    return sorted(best[cap][1])


# ====================================================================================================
# x2_pack: S04 X2 package: turn one matrix layer into what the X2 actually receives, and the recipe to rebuild the output.
# ====================================================================================================

MODE_RESET, MODE_READ, MODE_COMPUTE, MODE_SET = 0, 1, 2, 3
WRITE_LEVEL = "WRITE_LEVEL"          # 4-bit cells only: not a chip command (see module text)
RESULT_CAP = (1 << 14) - 1           # 14-bit count; ceiling = (TDC_TIME_OUT[5:0] << 8) | 0xFF, at most 16383


# ---------------------------------------------------------------- weights -> cell digits
def digits(hw):
    """[(sign, digit_index, scale)] in column order for one output channel."""
    cb = hw["x2"]["cell_bits"]
    nd = ceil(hw["weights"]["magnitude_bits"] / cb)
    return [(s, d, (1 << (d * cb))) for s in (+1, -1) for d in range(nd)]


def weight_columns(w_int8, hw):
    """w_int8: (taps, outs) int array -> (taps, outs * cells_per_weight) array of cell values in 0 .. 2^cell_bits - 1.
    Column order per output channel: (+, digit 0), (+, digit 1), ..., (-, digit 0), ..."""
    w = np.asarray(w_int8, dtype=np.int64)
    if w.min() < -128 or w.max() > 127:
        raise ValueError("weights must be INT8 (-128..127)")
    cb = hw["x2"]["cell_bits"]
    mask = (1 << cb) - 1
    cols = []
    for k in range(w.shape[1]):
        for s, d, _ in digits(hw):
            mag = np.maximum(s * w[:, k], 0)
            cols.append((mag >> (d * cb)) & mask)
    return np.stack(cols, axis=1)


# ---------------------------------------------------------------- the package
@dataclass
class LayerPackage:
    name: str
    attrs: dict
    hw: dict
    input_split_bits: int
    placement: list                      # place_groups(...)
    cells: list                          # per tile: 32 x 32 int array of cell values
    w_cols: list                         # per group: (taps, outs*cpw)
    required_tdc_time_out: int
    max_count: int
    notes: list = field(default_factory=list)

    @property
    def tiles(self):
        return len(self.placement)


def required_tdc(max_count):
    """Smallest TDC_TIME_OUT (0..63) whose ceiling (t << 8) | 0xFF is >= max_count; None if even 63 is too small."""
    for t in range(64):
        if ((t << 8) | 0xFF) >= max_count:
            return t
    return None


def pack_layer(name, attrs, weights, hw, input_split_bits=None):
    """weights: (K, C/groups, R, S) INT8. Returns a LayerPackage, or raises if a COMPUTE could saturate."""
    g, taps, outs = layer_shape(attrs)
    w = np.asarray(weights, dtype=np.int64)
    if w.shape != (attrs["K"], attrs["C"] // g, attrs["R"], attrs["S"]):
        raise ValueError(f"{name}: weights shape {w.shape} != (K, C/groups, R, S)")
    cb = hw["x2"]["cell_bits"]
    split = input_split_bits or (4 if cb > 1 else hw["x2"]["input_bits"])
    if not (1 <= split <= hw["x2"]["input_bits"]):
        raise ValueError("input_split_bits must be 1..input_bits")
    w_cols = [weight_columns(w[gi * outs:(gi + 1) * outs].reshape(outs, taps).T, hw) for gi in range(g)]
    placement = place_groups(attrs, hw)
    rows, cols = hw["x2"]["rows"], hw["x2"]["cols"]
    cells = []
    max_count = 0
    for tile in placement:
        t = np.zeros((rows, cols), dtype=np.int64)
        for grp, ro, co, r0, c0, nr, nc in tile:
            t[r0:r0 + nr, c0:c0 + nc] = w_cols[grp][ro:ro + nr, co:co + nc]
        cells.append(t)
        # worst case of one COMPUTE: every used row at the largest input slice
        max_count = max(max_count, int(t.sum(axis=0).max()) * ((1 << split) - 1))
    tdc = required_tdc(max_count)
    if tdc is None:
        raise ValueError(f"{name}: one COMPUTE can reach {max_count} > {RESULT_CAP} (14-bit result) with {cb}-bit cells "
                         f"and {split}-bit input slices; use smaller input slices")
    return LayerPackage(name, dict(attrs), hw, split, placement, cells, w_cols, tdc, max_count,
                        [f"inputs sent as {ceil(hw['x2']['input_bits'] / split)} slice(s) of {split} bits",
                         f"needs TDC_TIME_OUT >= {tdc} (ceiling {(tdc << 8) | 0xFF} >= worst count {max_count})"])


# ---------------------------------------------------------------- command stream
def program_commands(pkg, tile_index, current=None):
    """Commands that turn the block's current cells into this tile's cells (only cells that change).
    1-bit: SET / RESET (chip commands). 4-bit: WRITE_LEVEL (not a chip command)."""
    target = pkg.cells[tile_index]
    cur = np.zeros_like(target) if current is None else current
    cmds = []
    for r, c in zip(*np.nonzero(target != cur)):
        v = int(target[r, c])
        if pkg.hw["x2"]["cell_bits"] == 1:
            cmds.append((MODE_SET if v else MODE_RESET, int(r), int(c), 0, False, False))
        else:
            cmds.append((WRITE_LEVEL, int(r), int(c), v))
    return cmds


def input_slices(x_u8, split):
    """uint8 array -> list of (scale, slice) for each pass, least significant first."""
    x = np.asarray(x_u8, dtype=np.int64)
    if x.min() < 0 or x.max() > 255:
        raise ValueError("inputs must be unsigned 8-bit (0..255)")
    n = ceil(8 / split)
    return [(1 << (p * split), (x >> (p * split)) & ((1 << split) - 1)) for p in range(n)]


def compute_beats(pkg, tile_index, patch_by_group, slice_index):
    """COMPUTE beats for one MVM of one tile: one beat per used row, pwm = that row's input slice.
    patch_by_group: list (per group) of the taps vector (uint8) for this output position."""
    rows = {}
    for grp, ro, co, r0, c0, nr, nc in pkg.placement[tile_index]:
        for i in range(nr):
            rows[r0 + i] = int(patch_by_group[grp][ro + i])
    order = sorted(rows)
    beats = []
    for i, r in enumerate(order):
        sl = (rows[r] >> (slice_index * pkg.input_split_bits)) & ((1 << pkg.input_split_bits) - 1)
        beats.append((MODE_COMPUTE, r, 0, sl, i == len(order) - 1, True))
    return beats


def recombine(pkg, counts):
    """counts[(tile, slice)] = list of 32 column counts -> outputs per group: list of arrays (outs,)."""
    g, taps, outs = layer_shape(pkg.attrs)
    dg = digits(pkg.hw)
    cpw = len(dg)
    y = [np.zeros(outs, dtype=np.int64) for _ in range(g)]
    for (ti, si), col_counts in counts.items():
        scale_in = 1 << (si * pkg.input_split_bits)
        for grp, ro, co, r0, c0, nr, nc in pkg.placement[ti]:
            for j in range(nc):
                gc = co + j                         # column inside the group's expanded matrix
                k, slot = divmod(gc, cpw)
                s, _, scale_w = dg[slot]
                y[grp][k] += scale_in * s * scale_w * int(col_counts[c0 + j])
    return y


# ---------------------------------------------------------------- executing the stream
class MultiLevelX2:
    """Model of ONE X2 block with multi-level cells (the 4-bit decision). COMPUTE: count[col] = sum of pwm * cell value
    over the selected rows, clamped at the ceiling. With 1-bit cells use chip.x2_golden.X2Golden instead (chip model)."""
    def __init__(self, rows, cols, ceiling):
        self.cells = np.zeros((rows, cols), dtype=np.int64)
        self.ceiling, self._rows, self._pwm = ceiling, [], {}

    def apply(self, cmd):
        if cmd[0] == WRITE_LEVEL:
            _, r, c, v = cmd
            self.cells[r, c] = v
            return None
        mode, r, c, pwm, last, all_cols = cmd
        if mode != MODE_COMPUTE:
            raise ValueError("MultiLevelX2 only models WRITE_LEVEL and COMPUTE")
        self._pwm[r] = pwm
        if not last:
            return None
        rows, self._pwm = dict(self._pwm), {}
        acc = np.zeros(self.cells.shape[1], dtype=np.int64)
        for rr, p in rows.items():
            acc += p * self.cells[rr]
        return [int(min(v, self.ceiling)) for v in acc]


def recombine_steps(pkg, counts):
    """The same sum as recombine(), as the step list the eFPGA recombiner executes:
    per output channel (in output order), [(count, shift, neg)] with acc += (neg ? -1 : 1) * (count << shift)."""
    g, taps, outs = layer_shape(pkg.attrs)
    dg = digits(pkg.hw)
    cpw = len(dg)
    cb = pkg.hw["x2"]["cell_bits"]
    steps = [[] for _ in range(g * outs)]
    for (ti, si), col_counts in sorted(counts.items()):
        for grp, ro, co, r0, c0, nr, nc in pkg.placement[ti]:
            for j in range(nc):
                k, slot = divmod(co + j, cpw)
                s, d, _ = dg[slot]
                steps[grp * outs + k].append((int(col_counts[c0 + j]), si * pkg.input_split_bits + d * cb, 1 if s < 0 else 0))
    return steps


def run_layer(pkg, patches, executor="auto", return_counts=False):
    """Run every position through the package on ONE simulated X2 block, tile by tile (reprogramming in between).
    patches: (positions, groups, taps) uint8. Returns (outputs (positions, K), stats)."""
    from x2c.chip.x2 import X2Config, X2Golden
    cb = pkg.hw["x2"]["cell_bits"]
    ceiling = (pkg.required_tdc_time_out << 8) | 0xFF
    if cb == 1:
        blk = X2Golden(X2Config(tdc_time_out=pkg.required_tdc_time_out), rows=pkg.hw["x2"]["rows"], cols=pkg.hw["x2"]["cols"])
    else:
        blk = MultiLevelX2(pkg.hw["x2"]["rows"], pkg.hw["x2"]["cols"], ceiling)
    g, taps, outs = layer_shape(pkg.attrs)
    n_slices = ceil(8 / pkg.input_split_bits)
    P = patches.shape[0]
    counts = [dict() for _ in range(P)]
    state = np.zeros((pkg.hw["x2"]["rows"], pkg.hw["x2"]["cols"]), dtype=np.int64)
    stats = {"program_commands": 0, "compute_beats": 0, "computes": 0}
    for ti in range(pkg.tiles):
        prog = program_commands(pkg, ti, state)
        for cmd in prog:
            if cb == 1:
                blk.command(*cmd)
            else:
                blk.apply(cmd)
        stats["program_commands"] += len(prog)
        state = pkg.cells[ti].copy()
        for p in range(P):
            for si in range(n_slices):
                beats = compute_beats(pkg, ti, patches[p], si)
                res = None
                for b in beats:
                    out = blk.command(*b) if cb == 1 else blk.apply(b)
                    if out:
                        res = out
                stats["compute_beats"] += len(beats)
                stats["computes"] += 1
                if cb == 1:
                    col = [0] * pkg.hw["x2"]["cols"]
                    for r in res:
                        col[r.col] = r.count
                    res = col
                counts[p][(ti, si)] = res
    y = np.stack([np.concatenate(recombine(pkg, counts[p])) for p in range(P)])
    return (y, stats, counts) if return_counts else (y, stats)


def reference(weights, patches, attrs):
    """NumPy reference: per group, y = patch . W (exact integers). patches (positions, groups, taps)."""
    g, taps, outs = layer_shape(attrs)
    w = np.asarray(weights, dtype=np.int64).reshape(attrs["K"], taps)
    return np.stack([np.concatenate([patches[p, gi].astype(np.int64) @ w[gi * outs:(gi + 1) * outs].T
                                     for gi in range(g)]) for p in range(patches.shape[0])])


# ====================================================================================================
# x2_schedule: X2 tile schedule for one inference on the X2 blocks (hw x2.blocks: 512 since G87): which layers stay programmed (resident), which block each
# ====================================================================================================

# cycles; the fitted constants of the BEHAVIORAL model (tests/test_x2.py re-fits them). tile_costs reads the current
# values from chip/x2.py, so a silicon number put in config/x2_overrides.json is used without a code change.
PROGRAM_CMD, MVM, BEAT = (x2_facts.FACTS[k]["value"] for k in ("program_cycles_per_cell", "mvm_cycles", "beat_cycles"))
CALIBRATION = ("cycles = 365 * program commands + 511 * MVMs + 3.1 * input beats: least-squares fit to the 4 X2 engine "
               "simulations (conv, dw, pw, fc; BM behavioral X2, 1-bit cells), max error 1.6 cycles")
ASSUMPTIONS = ["512 X2 blocks (the hardware design, G87); blocks run independently and the cost model is the per-block one. "
               "Only 2 blocks at once are built (x2_engine2.v) and measured, on 4 layers within 0.05 % (BM behavioral X2, 1-bit cells); "
               "how 512 blocks are addressed and fed is not modelled (host and fabric transfers take 0 cycles); "
               "4-bit cells are timing/size-checked only (the chip's X2 model computes 1-bit)",
               "eFPGA operators between X2 layers and host transfers take 0 cycles (not modelled)",
               "programming = every weight cell of a tile programmed once (the behavioral model); silicon_estimate "
               "multiplies programming by the team's mean verify pulses per 4-bit cell (2.665, max 8)",
               "one inference from a cold start with resident layers already programmed"]
POLICIES = ("earliest_free", "round_robin", "single_block")
# single_block = every streamed tile through ONE block (what the built x2_engine, wired to one X2 block, can run; also what the
# old chip view's cycle sum assumed). The other policies use both blocks at once.


def tile_costs(chip, hw):
    """{layer: [{"cells", "rows", "program", "compute"}, ...]} from each layer's placement (recomputed, not trusted)."""
    out = {}
    pc, mv, bt = (x2_facts.value(k) for k in ("program_cycles_per_cell", "mvm_cycles", "beat_cycles"))
    for name, v in chip["layers"].items():
        tiles = []
        for blocks in v["placement"]:
            cells = sum(b[5] * b[6] for b in blocks)
            rows = max(b[3] + b[5] for b in blocks)
            tiles.append({"cells": cells, "rows": rows, "program": cells * pc, "compute": v["mvms_per_tile"] * (mv + bt * rows)})
        out[name] = tiles
    return out


def x2_deps(g, layers):
    """For every X2 layer, the X2 layers whose results it needs (nearest X2 ancestors, looking through non-X2 nodes)."""
    by, memo = g.by_name(), {}

    def ancestors(name):
        if name not in memo:
            found = set()
            for i in by[name].inputs:
                found |= {i} if i in layers else ancestors(i)
            memo[name] = found
        return memo[name]
    return {k: sorted(ancestors(k)) for k in layers}


def layer_order(g, layers):
    return [n.name for n in g.nodes if n.name in layers]


def validate_schedule(g, chip, hw, schedule):
    """Independent check of ANY schedule; returns (errors, metrics). metrics is None when there are errors.
    schedule = {"resident": [layer, ...], "tiles": [[layer, tile_index, block], ...] in issue order (every X2 tile once)}"""
    if not isinstance(schedule, dict):
        return ["the schedule must be an object"], None
    blocks, layers = hw["x2"]["blocks"], chip.get("layers") or {}
    resident, entries = schedule.get("resident"), schedule.get("tiles")
    if not isinstance(resident, list) or not all(isinstance(r, str) for r in resident):
        return ["schedule.resident must be a list of layer names"], None
    if not isinstance(entries, list):
        return ["schedule.tiles must be a list of [layer, tile_index, block]"], None
    costs, errs = tile_costs(chip, hw), []
    unknown = sorted(set(resident) - set(layers))
    if unknown:
        errs.append(f"resident layers not on X2: {unknown}")
    if sorted(resident) != sorted(chip.get("resident") or []):
        errs.append(f"schedule.resident {sorted(resident)} differs from the plan's chip.resident {sorted(chip.get('resident') or [])}")
    seen, res_blocks, str_blocks, clean = set(), {}, set(), []
    for i, e in enumerate(entries):
        if not (isinstance(e, list) and len(e) == 3 and isinstance(e[0], str) and all(isinstance(x, int) and not isinstance(x, bool) for x in e[1:])):
            errs.append(f"tiles[{i}]: must be [layer, tile_index, block], got {e!r}")
            continue
        L, t, b = e
        if L not in costs or not 0 <= t < len(costs[L]):
            errs.append(f"tiles[{i}]: no tile {t} in X2 layer '{L}'")
            continue
        if not 0 <= b < blocks:
            errs.append(f"tiles[{i}]: block {b} does not exist (the chip has {blocks})")
            continue
        if (L, t) in seen:
            errs.append(f"tiles[{i}]: tile {t} of '{L}' is scheduled twice")
            continue
        seen.add((L, t))
        if L in resident:
            if b in res_blocks:
                errs.append(f"tiles[{i}]: block {b} already holds resident tile {res_blocks[b]}")
            res_blocks[b] = (L, t)
        else:
            str_blocks.add(b)
        clean.append((L, t, b))
    missing = [(L, t) for L in costs for t in range(len(costs[L])) if (L, t) not in seen]
    if missing:
        errs.append(f"{len(missing)} X2 tile(s) never scheduled, e.g. {missing[:3]}")
    both = sorted(set(res_blocks) & str_blocks)
    if both:
        errs.append(f"block(s) {both} hold a resident tile and are also used for streamed tiles")
    streamed_layers = [L for L in costs if L not in resident]
    if streamed_layers and len(res_blocks) > blocks - 1:
        errs.append(f"resident tiles fill all {blocks} blocks but {len(streamed_layers)} layer(s) still stream")
    deps, done = x2_deps(g, costs), {}
    for i, (L, t, b) in enumerate(clean):
        for d in deps[L]:
            if done.get(d, 0) != len(costs[d]):
                errs.append(f"tile {t} of '{L}' is issued before every tile of '{d}' it depends on")
                break
        done[L] = done.get(L, 0) + 1
    if errs:
        return errs, None
    sim = simulate(costs, deps, clean, resident, blocks)
    one_time = sum(c["program"] for L in resident for c in costs[L])
    mhz = x2_facts.value("clock_mhz")
    silicon = None
    if hw["x2"]["cell_bits"] > 1:                      # verify-and-pulse: each 4-bit cell takes several pulses on silicon
        f = x2_facts.value("verify_pulses_per_cell")
        scaled = {L: [dict(c, program=c["program"] * f) for c in v] for L, v in costs.items()}
        si = simulate(scaled, deps, clean, resident, blocks)
        silicon = {"verify_pulses_per_cell": f, "latency_cycles": round(si["latency_cycles"]),
                   "latency_us": round(si["latency_cycles"] / mhz, 1),
                   "program_cycles_per_inference": round(si["program_cycles_per_inference_upper"]),
                   "note": "ESTIMATE: programming x mean verify pulses (team's INT4 study); compute unchanged"}
    metrics = dict(sim, latency_us=round(sim["latency_cycles"] / mhz, 1), clock_mhz=mhz, resident_program_once_upper=one_time, blocks_streaming=sorted(str_blocks),
                   resident_blocks={str(k): list(v) for k, v in sorted(res_blocks.items())}, tiles=len(clean),
                   blocks_used=len(set(res_blocks) | str_blocks), runs_on_built_x2_engine=len(set(res_blocks) | str_blocks) <= 1,
                   silicon_estimate=silicon)
    return [], metrics


def simulate(costs, deps, entries, resident, blocks):
    """Latency of an issue order. costs: {layer: [{"program", "compute"}, ...]}; entries: [(layer, tile, block), ...].
    A block programs its next tile when its last compute ends; a tile computes when its weights are in and every tile of
    the layers it depends on has computed. Resident tiles are already programmed."""
    free, layer_end, finish, prog, comp = [0] * blocks, {}, 0, 0, 0
    for L, t, b in entries:
        c = costs[L][t]
        ready = max((layer_end[d] for d in deps.get(L, [])), default=0)
        if L in resident:
            loaded = free[b]
        else:
            loaded = free[b] + c["program"]
            prog += c["program"]
        start = max(loaded, ready)
        end = start + c["compute"]
        free[b], layer_end[L], finish, comp = end, max(layer_end.get(L, 0), end), max(finish, end), comp + c["compute"]
    return {"latency_cycles": finish, "program_cycles_per_inference_upper": prog, "compute_cycles": comp,
            "serial_sum_cycles": prog + comp, "hidden_by_overlap_cycles": prog + comp - finish}


def materialize(g, chip, hw, resident, policy="earliest_free"):
    """A full schedule for a resident choice: layers in graph order, tiles in index order; resident tiles on the first
    blocks; streamed tiles on the remaining blocks by `policy` (earliest_free: the block that becomes free first)."""
    if policy not in POLICIES:
        raise ValueError(f"policy must be one of {POLICIES}")
    costs, blocks = tile_costs(chip, hw), hw["x2"]["blocks"]
    order = layer_order(g, costs)
    res_tiles = [(L, t) for L in order if L in resident for t in range(len(costs[L]))]
    if len(res_tiles) > blocks:
        raise ValueError(f"{len(res_tiles)} resident tiles on {blocks} blocks")
    res_block = {lt: i for i, lt in enumerate(res_tiles)}
    stream = list(range(len(res_tiles), blocks))
    if policy == "single_block":
        stream = stream[:1]
    free, k, entries = {b: 0 for b in stream}, 0, []
    for L in order:
        for t in range(len(costs[L])):
            if L in resident:
                entries.append([L, t, res_block[(L, t)]])
                continue
            if not stream:
                raise ValueError("no block left for streamed tiles")
            if policy == "round_robin":
                b = stream[k % len(stream)]
                k += 1
            else:
                b = min(stream, key=lambda x: (free[x], x))
            free[b] += costs[L][t]["program"] + costs[L][t]["compute"]          # good enough to pick the next block
            entries.append([L, t, b])
    return {"resident": sorted(resident), "tiles": entries, "policy": policy}


def resident_options(chip, hw):
    """The resident sets code tries: everything (if it all fits), else nothing, plus, for each share of the blocks
    left for streaming, the set that saves the most programming (knapsack). Every subset was tried while there were 2
    blocks; with 512 that is impossible (YOLO26n never finished), so a few shares are tried instead (G87)."""
    costs, blocks = tile_costs(chip, hw), hw["x2"]["blocks"]
    names = sorted(costs)
    total = sum(len(costs[n]) for n in names)
    if total <= blocks:
        return [names]
    if blocks <= 8:                                     # few blocks: every subset that fits, as before G87
        from itertools import combinations
        opts = [[]]
        for r in range(1, blocks):
            for combo in combinations(names, r):
                if sum(len(costs[n]) for n in combo) <= blocks - 1:
                    opts.append(sorted(combo))
        return opts
    layers = {n: {"tiles": len(costs[n]), "program_upper": sum(c["program"] for c in costs[n])} for n in names}
    opts = [[]]
    for free in sorted({1, max(1, blocks // 8), max(1, blocks // 4), max(1, blocks // 2)}):
        r = best_resident_set(layers, blocks, keep_free=free)
        if r and r not in opts:
            opts.append(r)
    return opts


def best_schedule(g, chip, hw):
    """Code's own answer: every resident option x every policy, validated; the lowest latency wins (ties: fewer
    programming cycles, then the name order). Returns (schedule, metrics, candidates_tried)."""
    best, tried = None, 0
    for res in resident_options(chip, hw):
        for pol in POLICIES:
            sched = materialize(g, chip, hw, res, pol)
            errs, m = validate_schedule(g, dict(chip, resident=res), hw, sched)
            tried += 1
            if errs:
                continue
            key = (m["latency_cycles"], m["program_cycles_per_inference_upper"], res, pol)
            if best is None or key < best[0]:
                best = (key, sched, m)
    return (best[1], best[2], tried) if best else (None, None, tried)


# ====================================================================================================
# x2_fast: Fast engine model: what the X2 blocks + the engine compute for a whole layer, from the programmed cells, with matrix
# ====================================================================================================

TILE_CHUNK = 256                    # tiles per batched product
POS_CHUNK = 1 << 21                 # positions x tiles x rows per batch


_CACHE = {}                         # content digest -> static description (never stale: keyed by the cells themselves)


def _digest(pkg):
    import hashlib
    h = hashlib.sha1(repr((pkg.attrs, pkg.placement, pkg.input_split_bits, pkg.hw["x2"]["cell_bits"])).encode())
    for c in pkg.cells:
        h.update(np.ascontiguousarray(c, dtype=np.int64).tobytes())
    return h.hexdigest()


def _static(pkg):
    """What does not depend on the input: for every tile, which input feeds each row, the cells, and the engine's
    rule as a matrix (column -> +-2^shift into its output). Cached by the CONTENT of the cells and placement."""
    key = _digest(pkg)
    if key in _CACHE:
        return _CACHE[key]
    rows, cols = pkg.hw["x2"]["rows"], pkg.hw["x2"]["cols"]
    cb, cpw = pkg.hw["x2"]["cell_bits"], cells_per_weight(pkg.hw)
    half = cpw // 2
    g, taps, outs = layer_shape(pkg.attrs)
    T = pkg.tiles
    src = np.full((T, rows), g * taps, dtype=np.int64)             # flat (group, tap) index; g*taps = a zero input
    col_out = np.full((T, cols), -1, dtype=np.int64)
    for ti, tile in enumerate(pkg.placement):
        for grp, ro, co, r0, c0, nr, nc in tile:
            src[ti, r0:r0 + nr] = grp * taps + ro + np.arange(nr)
            col_out[ti, c0:c0 + nc] = grp * outs + (co + np.arange(nc)) // cpw
    slot = np.arange(cols) % cpw
    digit_w = np.where(slot >= half, -1.0, 1.0) * 2.0 ** ((slot % half) * cb)      # sign x digit weight per column
    cells = np.stack([np.asarray(c, dtype=np.float64) for c in pkg.cells])         # (T, rows, cols)
    st = {"src": src, "col_out": col_out, "digit_w": digit_w, "cells": cells, "K": g * outs}
    if len(_CACHE) > 256:
        _CACHE.clear()
    _CACHE[key] = st
    return st


def layer_sums(pkg, patches):
    """sum(u * w) per output for every position: (P, K) int64, as the X2 path computes it (x2_pack.run_layer)."""
    st = _static(pkg)
    patches = np.asarray(patches, dtype=np.int64)
    P = patches.shape[0]
    flat = np.concatenate([patches.reshape(P, -1).astype(np.float64), np.zeros((P, 1))], axis=1)   # + the zero input
    split = pkg.input_split_bits
    n_slices = -(-8 // split)
    cap = float((pkg.required_tdc_time_out << 8) | 0xFF)
    rows = st["cells"].shape[1]
    y = np.zeros((P, st["K"]), dtype=np.float64)
    for t0 in range(0, pkg.tiles, TILE_CHUNK):
        t1 = min(pkg.tiles, t0 + TILE_CHUNK)
        cells = st["cells"][t0:t1]                                                  # (t, rows, cols)
        co = st["col_out"][t0:t1]                                                   # (t, cols)
        used = co >= 0
        M = np.zeros((t1 - t0, co.shape[1], st["K"]))                               # the engine's rule + the rebuild
        ti, ci = np.nonzero(used)
        M[ti, ci, co[ti, ci]] = st["digit_w"][ci]
        M = M.reshape(-1, st["K"])
        pstep = max(1, POS_CHUNK // ((t1 - t0) * rows))
        for p0 in range(0, P, pstep):
            X = flat[p0:p0 + pstep][:, st["src"][t0:t1]]                            # (p, t, rows) pwm per row
            for si in range(n_slices):
                Xs = np.floor_divide(X, 1 << (si * split)) % (1 << split) if n_slices > 1 else X
                counts = np.minimum(np.einsum("ptr,trc->ptc", Xs, cells, optimize=True), cap)   # the X2 COMPUTE
                y[p0:p0 + pstep] += (counts.reshape(counts.shape[0], -1) @ M) * float(1 << (si * split))
    return np.rint(y).astype(np.int64)


def check_against_bytes(pkg, patches, positions, cfg=None):
    """The fast model == the exact bytes (chip_program on the engine model) at the given positions (1-bit cells)."""
    from x2c.chip.x2 import X2Config
    import x2c.compiler.program as cp
    P = np.asarray(patches)[positions]
    prog = cp.layer_program(pkg, P)
    reads = cp.execute(prog.ops, pkg.hw, cfg or X2Config(tdc_time_out=63))
    return bool(np.array_equal(cp.rebuild(pkg, P, prog, reads), layer_sums(pkg, P)))


__all__ = ["layer_sums", "check_against_bytes"]
