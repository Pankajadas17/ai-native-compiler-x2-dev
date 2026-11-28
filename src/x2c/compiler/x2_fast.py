"""Fast engine model: what the X2 blocks + the engine compute for a whole layer, from the programmed cells, with matrix
operations instead of one command beat at a time.

The byte program (compiler/chip_program) drives the chip one beat per used row per MVM. For a large model that is a lot:
YOLO26n at 640 x 640 is 44 million MVMs per image (1-bit cells), about 1.4 billion beats, 5.6 GB of host bytes. A real
host makes those bytes on the fly; to run whole images here, this module computes the same result directly:
    per tile and input slice:  count[col] = min(sum_row pwm[row] * cell[row, col], cap)      (the X2's COMPUTE)
    per column:                accumulator[col // cpw] += +-count << (digit shift + slice shift)  (the engine's rule)
    per tile:                  accumulators -> layer outputs (row folds add up)               (the host's rebuild)
It is the SAME arithmetic as the bytes; tests/test_x2_fast.py checks it against x2_pack.run_layer (the packer's model)
and against chip_program.execute (the bytes) on sampled positions, and x2c run checks whole models against TFLite.
Counts are exact in float64 (at most 32 x 255 x 15 = 122,400), so the products use BLAS.
"""
import numpy as np

from x2c.compiler import chip_x2
from x2c.compiler import x2_pack as xp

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
    cb, cpw = pkg.hw["x2"]["cell_bits"], chip_x2.cells_per_weight(pkg.hw)
    half = cpw // 2
    g, taps, outs = chip_x2.layer_shape(pkg.attrs)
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
    from x2c.chip.x2_golden import X2Config
    from x2c.compiler import chip_program as cp
    P = np.asarray(patches)[positions]
    prog = cp.layer_program(pkg, P)
    reads = cp.execute(prog.ops, pkg.hw, cfg or X2Config(tdc_time_out=63))
    return bool(np.array_equal(cp.rebuild(pkg, P, prog, reads), layer_sums(pkg, P)))


__all__ = ["layer_sums", "check_against_bytes", "xp"]
