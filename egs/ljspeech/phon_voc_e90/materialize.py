"""Build local PWG HDF5 files for exactly one tokenizer and verify alignment."""
import argparse
import json
from collections import Counter
from pathlib import Path

import h5py
import numpy as np

from common import ARMS, CONFIG, SIZES, digest, save


def main():
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=ARMS)
    p.add_argument("features", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    src = args.features
    inputs = json.loads((src / "inputs.json").read_text())
    assert inputs["config"] == digest(CONFIG)
    if args.smoke:
        rows = [json.loads((src / (s + "-00000.json")).read_text())
                for s in ("train_nodev", "dev")]
    else:
        manifest = json.loads((src / "features.json").read_text())
        assert manifest["inputs"] == digest(src / "inputs.json")
        rows = manifest["shards"]
        for split, size in SIZES.items():
            keys = [k for row in rows if row["split"] == split for k in row["keys"]]
            assert len(keys) == size and keys == inputs["splits"][split]
    counts = Counter()
    args.dest.mkdir(parents=True, exist_ok=False)
    for row in rows:
        split = row["split"]
        folder = args.dest / split
        folder.mkdir(exist_ok=True)
        path = src / row["file"]
        assert digest(path) == row["sha256"]
        with np.load(path, allow_pickle=False) as z:
            for k in row["keys"]:
                if k in row["skipped"]:
                    continue
                wave, ids = z[k], z[k + "_" + args.arm]
                assert wave.ndim == ids.ndim == 1 and len(wave) == 320 * len(ids)
                assert wave.dtype == np.float32 and np.isfinite(wave).all()
                assert ids.dtype == np.int16 and ids.min() >= 0 and ids.max() < 2000
                with h5py.File(folder / (k + ".h5"), "x") as f:
                    f["wave"] = wave
                    f["feats"] = ids[:, None].astype(np.float32)
                counts[split] += 1
    assert min(counts["train_nodev"], counts["dev"]) >= 16
    save(args.dest / "data.json", dict(arm=args.arm, inputs=digest(src / "inputs.json"),
                                      smoke=args.smoke, counts=counts))
    print("DATA_OK", args.arm, counts)


if __name__ == "__main__":
    main()
