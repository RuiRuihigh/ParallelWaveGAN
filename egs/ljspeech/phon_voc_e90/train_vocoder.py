"""Use the PWG training loop with independent checkpoints and safe walltime exits."""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from parallel_wavegan.bin import train

from common import ARMS, CONFIG, LIMIT, bind, digest, save


class TimedTrainer(train.Trainer):
    clean_exit = False

    def run(self):
        assert self.steps < self.config["train_max_steps"]
        self.started = time.monotonic()
        self.initial_step = self.steps
        super().run()
        self.clean_exit = True
        self.writer.close()

    def _check_train_finish(self):
        super()._check_train_finish()
        if self.steps % 100 == 0:
            seconds = (time.monotonic() - self.started) / (self.steps - self.initial_step)
            save(Path(self.config["outdir"]) / "progress.json",
                 dict(steps=self.steps, seconds_per_step=seconds, updated=time.time()))
            if time.time() >= float(os.getenv("PWG_DEADLINE", "inf")):
                self.finish_train = True

    def _check_log_interval(self):
        if not all(math.isfinite(v) for v in self.total_train_loss.values()):
            raise FloatingPointError(f"Non-finite loss at step {self.steps}")
        super()._check_log_interval()

    def _check_save_interval(self):
        if self.steps % 10000 == 0 and not self.finish_train:
            self._commit()

    def save_checkpoint(self, checkpoint_path):
        # The upstream finally block also runs after exceptions. Never replace
        # the last valid save in that case.
        if self.clean_exit:
            self._commit()

    def _commit(self):
        out = Path(self.config["outdir"])
        target = out / (f"checkpoint-{self.steps}steps.pkl"
                        if self.steps % self.config["save_interval_steps"] == 0
                        else f"resume-{(self.steps // 10000) % 2}.pkl")
        tmp = target.with_suffix(".partial")
        super().save_checkpoint(str(tmp))
        tmp.replace(target)
        save(out / "latest.json", dict(steps=self.steps, file=target.name))
        print("SAVED", self.steps, target, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("arm", choices=ARMS)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--smoke-steps", type=int, choices=(4, 6))
    args = p.parse_args()
    assert torch.cuda.device_count() == 1
    meta = json.loads((args.data / "data.json").read_text())
    assert meta["arm"] == args.arm and meta["smoke"] == bool(args.smoke_steps)
    out = args.out / args.arm
    out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(CONFIG.read_text())
    assert cfg["train_max_steps"] == LIMIT and cfg["batch_size"] == 16
    assert cfg["generator_params"]["num_embs"] == 2000
    bind(out / "run.json", dict(data=meta, seed=0, config=digest(CONFIG)))
    config = CONFIG
    goal = args.smoke_steps or LIMIT
    if args.smoke_steps:
        cfg.update(train_max_steps=goal, log_interval_steps=1, eval_interval_steps=4,
                   num_save_intermediate_results=1)
        config = out / "smoke.yaml"
        config.write_text(yaml.safe_dump(cfg))
    latest = out / "latest.json"
    resume = ""
    start = 0
    if latest.exists():
        prior = json.loads(latest.read_text())
        resume = str(out / prior["file"])
        start = prior["steps"]
        assert Path(resume).is_file() and 0 < start <= goal
        if start == goal and (out / "DONE.json").is_file():
            return
    else:
        assert not list(out.glob("*.pkl")), "Untracked weights, check experiment directory"
    if start < goal:
        random.seed(start)
        np.random.seed(start)
        torch.manual_seed(start)
        sys.argv = ["parallel-wavegan-train", "--config", str(config),
                    "--train-dumpdir", str(args.data / "train_nodev"),
                    "--dev-dumpdir", str(args.data / "dev"),
                    "--outdir", str(out), "--resume", resume, "--verbose", "1"]
        train.main(trainer_class=TimedTrainer)
    last = json.loads(latest.read_text())
    ckpt = out / last["file"]
    state = torch.load(ckpt, map_location="cpu", weights_only=True, mmap=True)
    assert start <= state["steps"] == last["steps"] <= goal
    for key in ("generator", "discriminator"):
        assert state["optimizer"][key]["state"] and state["scheduler"][key]
        assert all(torch.isfinite(t).all() for t in state["model"][key].values())
    if last["steps"] < goal:
        assert last["steps"] > start
        raise SystemExit(75)
    if not args.smoke_steps:
        assert ckpt.name == "checkpoint-400000steps.pkl"
        tmp = out / "generator.partial"
        torch.save({"model": {"generator": state["model"]["generator"]}}, tmp)
        tmp.replace(out / "generator-400000steps.pkl")
    save(out / "DONE.json", dict(arm=args.arm, steps=goal, checkpoint=ckpt.name,
                                 sha256=digest(ckpt), smoke=meta["smoke"]))
    print("VERIFIED", args.arm, goal, flush=True)


if __name__ == "__main__":
    main()
