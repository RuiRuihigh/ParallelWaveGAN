"""Shared input and output contracts for the two independent vocoders."""
import hashlib
import json
from pathlib import Path

ARMS = ("control", "prosody")
RECIPE = Path(__file__).resolve().parent
CONFIG = RECIPE / "conf/hifigan_phon.v1.yaml"
LIMIT = 400_000
SIZES = {"train_nodev": 12600, "dev": 250, "eval": 250}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(8 << 20), b""):
            h.update(data)
    return h.hexdigest()


def save(path, data):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def bind(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Experiment inputs changed, use a fresh directory: {path}")
    else:
        save(path, value)
