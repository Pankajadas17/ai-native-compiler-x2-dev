"""A3's casebook: real failures become benchmark cases (G82).

The A3 benchmark (x2c eval a3) used only bugs we planted. Here every REAL deploy failure that reaches A3 is saved to an
inbox, with what the evidence rules said and what A3 suggested. A person confirms the true cause once; from then on the
case is part of A3's benchmark (x2c eval a3 --cases) and is committed with the project, so the benchmark grows from the
project's own problems instead of from our imagination.

    x2c casebook                                 list the inbox (unconfirmed) and the confirmed cases
    x2c casebook confirm <id> --cause <cause>    move a case into the benchmark with its true cause (or 'unknown')
    x2c casebook drop <id>                       delete a case from the inbox

Inbox: reports/a3_inbox/ (not committed: it can hold anything a run produced).
Confirmed: tests/data/a3_cases/ (committed: small JSON files, the failing report plus the confirmed cause).
Covered: failures of the deploy check (the report A3 reads after x2c deploy finds a wrong layer). Failures of the chip
chain use a different A3 path and are not captured yet.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from x2c import paths
from x2c.verification.debug import CAUSE_IDS

INBOX = paths.ROOT / "reports" / "a3_inbox"
_REAL_INBOX = INBOX
CASES = paths.ROOT / "tests" / "data" / "a3_cases"


def _id(report):
    return hashlib.sha256(json.dumps(report, sort_keys=True, default=str).encode()).hexdigest()[:10]


def capture(report_path, source, rules_alone=None, a3_cause=None, a3_reason=None):
    """Save a real failing report to the inbox (once: the same report twice is one case). Never raises.
    Not a real failure, so never saved (G85; GitHub run #50 had 4 planted cases in the inbox): a planted bug
    (X2C_PLANTED_BUG is set, as x2c fix --demo-bug does), or the test suite writing to the project's own inbox."""
    if os.environ.get("X2C_PLANTED_BUG") or (os.environ.get("PYTEST_CURRENT_TEST") and INBOX == _REAL_INBOX):
        return None
    try:
        report = json.loads(Path(report_path).read_text(encoding="utf-8"))
        cid = _id(report)
        if (CASES / f"{cid}.json").exists() or (INBOX / f"{cid}.json").exists():
            return cid
        INBOX.mkdir(parents=True, exist_ok=True)
        (INBOX / f"{cid}.json").write_text(json.dumps({
            "id": cid, "source": source, "saved": time.strftime("%Y-%m-%d %H:%M"), "truth": "unconfirmed",
            "rules_alone": rules_alone, "a3_suggested": a3_cause, "a3_reason": a3_reason, "report": report},
            indent=1, default=str), encoding="utf-8")
        return cid
    except Exception:                       # the casebook must never break a deploy
        return None


def _read(folder):
    out = []
    for p in sorted(Path(folder).glob("*.json")) if Path(folder).is_dir() else []:
        try:
            out.append(json.loads(p.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    return out


def inbox():
    return _read(INBOX)


def confirmed():
    """Confirmed cases (truth is a known cause or 'unknown'): the ones x2c eval a3 --cases replays."""
    return [c for c in _read(CASES) if c.get("truth") in CAUSE_IDS]


def confirm(cid, cause):
    if cause not in CAUSE_IDS:
        raise ValueError(f"unknown cause '{cause}'; one of: {', '.join(CAUSE_IDS)}")
    src = INBOX / f"{cid}.json"
    if not src.is_file():
        raise FileNotFoundError(f"no case {cid} in {INBOX}")
    case = json.loads(src.read_text(encoding="utf-8"))
    case.update(truth=cause, confirmed=time.strftime("%Y-%m-%d %H:%M"))
    CASES.mkdir(parents=True, exist_ok=True)
    (CASES / f"{cid}.json").write_text(json.dumps(case, indent=1, default=str) + "\n", encoding="utf-8")
    src.unlink()
    return CASES / f"{cid}.json"


def drop(cid):
    p = INBOX / f"{cid}.json"
    if not p.is_file():
        raise FileNotFoundError(f"no case {cid} in {INBOX}")
    p.unlink()


def main(argv=None):
    ap = argparse.ArgumentParser(prog="x2c casebook", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", nargs="?", choices=["list", "confirm", "drop"], default="list")
    ap.add_argument("id", nargs="?")
    ap.add_argument("--cause", help="the true cause, for confirm: " + ", ".join(CAUSE_IDS))
    a = ap.parse_args(argv)
    try:
        if a.action == "confirm":
            if not a.id or not a.cause:
                sys.exit("usage: x2c casebook confirm <id> --cause <cause>")
            print(f"confirmed: {confirm(a.id, a.cause)} (now part of x2c eval a3 --cases; commit it)")
            return 0
        if a.action == "drop":
            if not a.id:
                sys.exit("usage: x2c casebook drop <id>")
            drop(a.id)
            print(f"dropped {a.id}")
            return 0
    except (ValueError, FileNotFoundError) as e:
        sys.exit(str(e))
    box, done = inbox(), confirmed()
    print(f"inbox ({INBOX.relative_to(paths.ROOT).as_posix()}): {len(box)} real failure(s) waiting for a confirmed cause")
    for c in box:
        print(f"  {c['id']}  {c['saved']}  {c.get('source')}: rules said {c.get('rules_alone')}, A3 suggested "
              f"{c.get('a3_suggested')}" + (f" ({str(c['a3_reason'])[:120]})" if c.get("a3_reason") else ""))
    print(f"confirmed ({CASES.relative_to(paths.ROOT).as_posix()}): {len(done)} case(s) in A3's benchmark")
    for c in done:
        print(f"  {c['id']}  {c.get('source')}: truth {c['truth']}")
    if box:
        print("confirm one with: x2c casebook confirm <id> --cause <cause>   (causes: " + ", ".join(CAUSE_IDS) + ")")
    return 0
