"""One shared 16 kHz target with two separately encoded streams of hard IDs."""
import argparse
import io
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import resampy
import soundfile as sf
import torch
from espnet2.bin.tok_inference import build_tokenizer

from common import ARMS, CONFIG, SIZES, bind, digest, save


def read_wave(path):
    y, rate = sf.read(path, dtype="float32")
    assert y.ndim == 1 and rate == 22050 and np.isfinite(y).all()
    wave = resampy.resample(y, rate, 16000)
    # Match phon_voc1's temporary PCM16 WAV without touching the shared disk.
    buf = io.BytesIO()
    sf.write(buf, wave, 16000, format="WAV", subtype="PCM_16")
    buf.seek(0)
    return wave, torch.from_numpy(sf.read(buf, dtype="float32")[0])


@torch.inference_mode()
def encode(model, x, lengths, n):
    result = model.encode(x, lengths)
    count = int(result.lengths[0])
    ids = result.token_ids[0, :count].cpu().numpy()
    assert n <= count <= n + 1 and len(ids) == count, (n, count)
    assert np.issubdtype(ids.dtype, np.integer) and 0 <= ids.min() <= ids.max() < 2000
    return ids[:n].astype(np.int16)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("corpus", type=Path)
    parser.add_argument("runs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--reference", type=Path, help="E90 INPUT_PROTOCOL_VERIFIED.json")
    parser.add_argument("--eval-ids", type=Path)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    paths = sorted((args.corpus / "wavs").glob("*.wav"))
    keys = [p.stem for p in paths]
    assert len(set(keys)) == len(keys) == sum(SIZES.values())
    assert set(keys) == {l.split("|")[0] for l in (args.corpus / "metadata.csv").read_text().splitlines()}
    sets = {"train_nodev": keys[:-500], "dev": keys[-500:-250], "eval": keys[-250:]}
    if args.eval_ids:
        assert sets["eval"] == args.eval_ids.read_text().splitlines()
    assert torch.cuda.device_count() == 1
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    models, hashes = {}, {}
    for arm in ARMS:
        run = args.runs / arm
        config, ckpt = run / "config.yaml", run / "90epoch.pth"
        hashes[arm] = dict(checkpoint_sha256=digest(ckpt), config_sha256=digest(config))
        if args.reference:
            ref = json.loads(args.reference.read_text())["models"][arm]
            assert all(ref[k] == val for k, val in hashes[arm].items())
        tok = build_tokenizer(str(config), str(ckpt), "cuda", "float32").requires_grad_(False)
        assert tok.current_epoch.item() == 90 and tok.num_clusters == 2000
        models[arm] = tok
        print("TOKENIZER_OK", arm, hashes[arm], flush=True)
    assert hashes["control"]["checkpoint_sha256"] != hashes["prosody"]["checkpoint_sha256"]
    bind(out / "inputs.json", dict(models=hashes, splits=sets, config=digest(CONFIG),
                                   extractor=digest(Path(__file__))))
    done = 0
    rows = []
    # Each restart rechecks completed shards, but never re-encodes them.
    with ThreadPoolExecutor(max_workers=3) as pool:
        for split in ("dev", "train_nodev", "eval"):
            for start in range(0, SIZES[split], 100):
                chunk = sets[split][start:start+100]
                path = out / f"{split}-{start:05d}.npz"
                receipt = path.with_suffix(".json")
                if receipt.exists():
                    row = json.loads(receipt.read_text())
                    assert row["sha256"] == digest(path) and row["keys"] == chunk
                else:
                    records, skipped = {}, []
                    paths = [args.corpus / "wavs" / (k + ".wav") for k in chunk]
                    for key, (wave, pcm) in zip(chunk, pool.map(read_wave, paths)):
                        n = len(wave) // 320
                        y = wave[:n*320]
                        assert n > 0 and np.isfinite(y).all()
                        if np.abs(y).max() >= 1.0:
                            skipped.append(key)
                            continue
                        records[key] = y
                        x = pcm[None].cuda()
                        lengths = torch.tensor([len(pcm)], device="cuda")
                        for arm in ARMS:
                            records[key + "_" + arm] = encode(models[arm], x, lengths, n)
                    temp = path.with_suffix(".partial")
                    with temp.open("wb") as f:
                        np.savez(f, **records)
                    temp.replace(path)
                    row = dict(split=split, file=path.name, keys=chunk, skipped=skipped,
                               sha256=digest(path))
                    save(receipt, row)
                rows.append(row)
                done += len(chunk)
                progress = dict(processed=done, total=len(keys), split=split,
                                clipped=sum(len(row["skipped"]) for row in rows))
                save(out / "progress.json", progress)
                print("PROGRESS", progress, flush=True)
                if time.time() > float(os.getenv("PWG_DEADLINE", "inf")):
                    raise SystemExit(75)
    assert done == len(keys)
    save(out / "features.json", dict(inputs=digest(out / "inputs.json"), shards=rows))
    print("FEATURES_READY", done, flush=True)


if __name__ == "__main__":
    main()
