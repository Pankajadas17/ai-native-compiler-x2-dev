"""Where agents may read reports from: a .json file inside the reports/ folder (resolved once, when first imported).
A light module (no simulator import), so A3 can read a report even where BMsemi_Model is not installed."""
from pathlib import Path

REPORTS_DIR = Path("reports").resolve()


def safe_report_path(p):
    """LLM-supplied paths may only point to a .json file inside the reports/ folder."""
    q = Path(p).resolve()
    if REPORTS_DIR not in q.parents or q.suffix != ".json":
        raise ValueError("report_path must be a .json file inside the reports/ folder")
    return str(Path(p))
