"""G65: README in the style of the chip repository (mole99/sky130-reram-fpga). Only README.md changes.
Works whether or not an earlier G65 was applied.

Ubuntu terminal:
    cd /mnt/e/vm/KLOK/bm_verif
    python3 migrate_g65.py --apply
1 files: README.md
"""
import base64
import hashlib
import sys
import zlib
from pathlib import Path

FILES = [{'path': 'README.md', 'also_old': ['1e0368226b2417d45dd2d4149e1de06926b6d37f3254a7a715f0e7622b5f17aa', '3a4ee10b55d569e08b32a393ddb993527aee1cda5c640226c2e04e0bbb61d5a3'], 'old_sha': '217377b4fada0d5de8663fa1eb83ada0376e5bed8fcacf2fe686b00d59dbef28', 'new_sha': 'a57cc3402cf7a620eab0ec66ca773ed1e2e08d8f1592bc31c93ae74cb948950a', 'data': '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'}]

def sha(b):
    return hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()


def main(argv):
    apply = "--apply" in argv
    root = Path.cwd()
    if not (root / "pyproject.toml").is_file() or not (root / "src" / "x2c").is_dir():
        sys.exit("run this from the project folder (the one with pyproject.toml and src/x2c)")
    plan, problems = [], []
    for e in FILES:
        p = root / e["path"]
        cur = sha(p.read_bytes()) if p.exists() else None
        if cur == e["new_sha"]:
            plan.append(("already done", e))
        elif cur == e["old_sha"] or cur in e.get("also_old", ()):
            plan.append(("delete" if e["new_sha"] is None else "new file" if cur is None else "replace", e))
        else:
            problems.append(f"{e['path']}: " + ("missing" if cur is None else "not the expected version (edited locally, or step g64 not applied?)"))
    if problems:
        print("STOP, nothing changed:")
        for x in problems:
            print("  " + x)
        return 1
    counts = {}
    for what, e in plan:
        counts[what] = counts.get(what, 0) + 1
        print(f"  {what:13} {e['path']}")
    print("  " + ", ".join(f"{n} {w}" for w, n in counts.items()))
    if not apply:
        print("check only. Run again with --apply to change the files.")
        return 0
    for what, e in plan:
        p = root / e["path"]
        if what == "delete":
            p.unlink()
        elif what in ("replace", "new file"):
            data = zlib.decompress(base64.b64decode(e["data"]))
            assert hashlib.sha256(data).hexdigest() == e["new_sha"]
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
    print("done. Next: git add -A && git commit -m \"G65: README\" && git push")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
