"""Stand-in for BMsemi's pe.py (only for the A4 mutation tests in tests/test_bmsemi.py): checks the request and calls the chip model,
which it imports from another module, as pe.py imports NeuromorphicX2."""
from .chip import ToyChip


def simulate(cfg):
    rows, cols = cfg["rows"], cfg["cols"]
    if len(cfg["weights"]) != rows or len(cfg["input"]) != rows:
        raise ValueError("shape mismatch")
    out = ToyChip().run(cfg["weights"], cfg["input"])
    return {"output": out, "total_cycles": 8 * rows, "energy": {"configured_subtotal_J": 0.0, "status": "unset"},
            "status": "ok", "source_commit": "toy", "backend": "behavioral_simulator", "physical_hardware": False}
