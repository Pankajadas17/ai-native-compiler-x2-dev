"""Shared test setup: the recorded fixtures are unpacked from tests/fixtures.zip, and BMsemi's YOLO26n file is found."""
import hashlib
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def unpack_fixtures():
    """The recorded sample files (logs, bitstreams, reports) live in tests/fixtures.zip; unpack them into
    tests/fixtures/ once per archive version (a stamp file holds the archive's hash)."""
    archive, out = HERE / "fixtures.zip", HERE / "fixtures"
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    stamp = out / ".unpacked"
    if stamp.is_file() and stamp.read_text() == digest:
        return
    with zipfile.ZipFile(archive) as z:
        z.extractall(out)
    stamp.write_text(digest)


unpack_fixtures()


def yolo_full_int8_file():
    """BMsemi's yolo26n_full_integer_quant.tflite (in the BMsemi_Model clone, or X2C_TFLITE_FULL), or None."""
    import os
    for p in (os.environ.get("X2C_TFLITE_FULL"),
              Path(__file__).resolve().parents[1] / "BMsemi_Model/projects/3_example_models/Yolo26_INT8_mac/yolo26n_full_integer_quant.tflite"):
        if p and Path(p).is_file():
            return Path(p)
    return None
