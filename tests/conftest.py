"""Test collection for team checkouts and public clones.

Team checkout (BMsemi_Model next to the code): every test runs, exactly as before; nothing here changes that.
Public clone (no private BMsemi_Model): the test files that are built on BMsemi's simulator or on the team's private
model graphs are not collected, and the header says which; everything else runs.
"""
import hashlib
import importlib.util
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


def _unpack_fixtures():
    """The recorded logs and outputs the tests read live in tests/fixtures.zip (one file instead of ~100); they are
    unpacked into tests/fixtures/ (git-ignored) when the archive is newer than the last unpack."""
    import zipfile
    archive, stamp = HERE / "fixtures.zip", HERE / "fixtures" / ".unpacked"
    if not archive.is_file():
        return
    if stamp.is_file() and stamp.read_text() == str(archive.stat().st_size) + ":" + str(int(archive.stat().st_mtime)):
        return
    with zipfile.ZipFile(archive) as z:
        z.extractall(HERE / "fixtures")
    stamp.write_text(str(archive.stat().st_size) + ":" + str(int(archive.stat().st_mtime)))


_unpack_fixtures()
HAVE_BMSEMI = importlib.util.find_spec("BMsemi_Model") is not None
HAVE_PRIVATE_IR = (HERE / "fixtures" / "ir" / "mobilenetv2.json").is_file()

NEEDS_BMSEMI = ["test_bmsemi.py"]          # early pipeline stages: they run BMsemi's own X2/PE simulator and model code
NEEDS_PRIVATE_IR = ["test_private_graphs.py"]   # numbers of the team's real model graphs (tests/fixtures/ir/, not published);
                                                # tests/test_x2.py covers the same code on public stand-in graphs everywhere

collect_ignore = ([] if HAVE_BMSEMI else NEEDS_BMSEMI) + ([] if HAVE_PRIVATE_IR else NEEDS_PRIVATE_IR)


def pytest_report_header(config):
    if not collect_ignore:
        return "bm: team checkout (BMsemi_Model and the private model graphs present): all test files collected"
    return (f"bm: PUBLIC mode: {len(collect_ignore)} test files not collected "
            f"({'BMsemi_Model absent' if not HAVE_BMSEMI else ''}{'; ' if not HAVE_BMSEMI and not HAVE_PRIVATE_IR else ''}"
            f"{'private model graphs absent' if not HAVE_PRIVATE_IR else ''}): {', '.join(collect_ignore)}")


def yolo_full_int8_file():
    """BMsemi's yolo26n_full_integer_quant.tflite (in the BMsemi_Model clone, or X2C_TFLITE_FULL), or None."""
    import os
    for p in (os.environ.get("X2C_TFLITE_FULL"),
              Path(__file__).resolve().parents[1] / "BMsemi_Model/projects/3_example_models/Yolo26_INT8_mac/yolo26n_full_integer_quant.tflite"):
        if p and Path(p).is_file():
            return Path(p)
    return None
