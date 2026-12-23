"""What the agents finished in earlier runs, reused so that a real model is called only when something is missing.

    agent_store/a1/<model>_<tflite hash>.m            the mapping file A1 improved, for a model without a team file
    agent_store/a2/<circuit>.v                        a circuit A2 wrote (serves every model)
    agent_store/a4/<model>_<tflite + mapping hash>.json   the tests A4 designed for this mapping file

Only work of a REAL model that passed the code's checks is stored, never a stand-in's. Nothing here is trusted: a stored
file goes through the same checks again in every run. A changed model or mapping file has another hash, so the agent is
asked again. GitHub Actions keeps the folder between runs (a cache, dropped after 7 days without a run); committed to the
repository it stays for good. A3 has no entry: it is needed only when a check fails.
"""
import hashlib
import json
import os
from pathlib import Path

from x2c import paths


def root():
    return Path(os.environ.get("X2C_AGENT_STORE") or paths.ROOT / "agent_store")


def digest(*files):
    h = hashlib.sha256()
    for f in files:
        h.update(Path(f).read_bytes().replace(b"\r\n", b"\n") if str(f).endswith(".m") else Path(f).read_bytes())
    return h.hexdigest()[:12]


def file(agent, name):
    return root() / agent / name


def load(agent, name):
    p = file(agent, name)
    if not p.is_file():
        return None
    text = p.read_text(encoding="utf-8")
    return json.loads(text) if name.endswith(".json") else text


def save(agent, name, data):
    p = file(agent, name)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(data if isinstance(data, str) else json.dumps(data, indent=1, default=str) + "\n", encoding="utf-8")
    return p
