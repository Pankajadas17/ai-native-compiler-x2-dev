"""A small stand-in X2 processing element used ONLY by the A4 mutation tests in tests/test_bmsemi.py: it has the same interface as the
BMsemi simulator's simulate() and computes an INT8 vector x matrix the way a crossbar might (weights as two 4-bit
cells with an offset, inputs bit-serial), so mutation testing has realistic code to change."""

CELL_BITS = 4
INPUT_BITS = 8


def split_weight(w):
    """INT8 weight -> (high cell, low cell), each 0..15, with an offset of 128 so cells are never negative."""
    u = int(w) + 128
    return u >> CELL_BITS, u & ((1 << CELL_BITS) - 1)


def bit_serial(x):
    """INT8 input -> its 8 two's-complement bits, least significant first."""
    u = int(x) & 0xFF
    return [(u >> b) & 1 for b in range(INPUT_BITS)]


def column_sum(weights, col, vec):
    total = 0
    for b in range(INPUT_BITS):
        partial = 0
        for r, x in enumerate(vec):
            if bit_serial(x)[b]:
                hi, lo = split_weight(weights[r][col])
                partial += (hi << CELL_BITS) + lo - 128
        if b == INPUT_BITS - 1:
            total -= partial << b
        else:
            total += partial << b
    return total


def simulate(cfg):
    rows, cols = cfg["rows"], cfg["cols"]
    W, v = cfg["weights"], cfg["input"]
    if len(W) != rows or len(v) != rows:
        raise ValueError("shape mismatch")
    out = [float(column_sum(W, c, v)) for c in range(cols)]
    return {"output": out, "total_cycles": INPUT_BITS * rows, "energy": {"configured_subtotal_J": 0.0, "status": "unset"},
            "status": "ok", "source_commit": "toy", "backend": "behavioral_simulator", "physical_hardware": False}
