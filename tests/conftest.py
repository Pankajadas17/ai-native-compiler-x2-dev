"""Shared test setup: the recorded fixtures (tests/fixtures.zip) are ready, and BMsemi's YOLO26n file is found."""
from pathlib import Path

from tests.helpers import FIXTURES  # noqa: F401  (unpacks tests/fixtures.zip once, outside the repository)


def yolo_full_int8_file():
    """BMsemi's yolo26n_full_integer_quant.tflite (in the BMsemi_Model clone, or X2C_TFLITE_FULL), or None."""
    import os
    for p in (os.environ.get("X2C_TFLITE_FULL"),
              Path(__file__).resolve().parents[1] / "BMsemi_Model/projects/3_example_models/Yolo26_INT8_mac/yolo26n_full_integer_quant.tflite"):
        if p and Path(p).is_file():
            return Path(p)
    return None
