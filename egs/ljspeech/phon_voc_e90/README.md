# LJSpeech HiFi-GAN for two epoch-90 tokenizers

This recipe trains two independent single-speaker vocoders on LJSpeech 1.1.
The control tokenizer used the original joint objective. The prosody tokenizer
also used prosodic supervision. Both tokenizers stay frozen. Only a single
sequence of hard token IDs enters each generator. Never swap the two ID streams.

The recipe is based on the repository's default branch `master`. It adapts
[phon_voc1 at 3d1b818](https://github.com/RuiRuihigh/ParallelWaveGAN/tree/3d1b8187960320c77ae27a2590442386e11e2c3d/egs/ljspeech/phon_voc1)
and uses the same discrete HiFi-GAN V1, losses, batch size 16, 10,240-sample
crops, optimizer schedule and evaluation interval. Both runs stop at **400,000
PWG steps**. Each starts with seed 0 and fresh generator and discriminator
weights. The tokenizer epoch and the vocoder step are different counters.

## Prepare inputs

Use a single visible CUDA GPU per process and the ESPnet environment that
trained the tokenizers. It must provide
`espnet2.bin.tok_inference.build_tokenizer` and the matching differentiable
k-means implementation. Install this checkout's ParallelWaveGAN dependencies,
plus resampy, soundfile, PyYAML, h5py and tensorboardX. Use a recent PyTorch
with `weights_only` and `mmap` support. The original run uses Python 3.12
and PyTorch 2.10. The tokenizer configs must resolve their WavLM asset paths.

From this directory, set `LJ` to the directory containing `metadata.csv` and
`wavs/`. Set `RUNS` to a directory with `control/` and `prosody/`, each
containing its own `config.yaml` and `90epoch.pth`. Set `WORK` to persistent
storage and `SCRATCH` to a fresh node-local directory.

```bash
export PYTHONPATH="$(cd ../../.. && pwd):${PYTHONPATH:-}"
python extract.py "$LJ" "$RUNS" "$WORK/features"
```

Optional flags `--reference INPUT_PROTOCOL_VERIFIED.json` and
`--eval-ids eval_ids.txt` check both checkpoint/config SHA-256 pairs against
the E90 evaluation and verify the 250 sorted test IDs (one ID per line).
The split uses sorted filenames, with 12,600 training, 250 development and
250 evaluation utterances before filtering. Audio is resampled to 16 kHz.
Each model encodes its own unpadded PCM16 input, one utterance at a time.
Targets are truncated to complete 320-sample frames. The reference clipping
filter applies to both arms, and skipped IDs are recorded in the shard receipts.
The two codebooks each have 2,000 entries at 50 Hz. The extractor stores the
waveform once and records independent ID arrays. Restart the same command to
reuse verified shards.

## Check training and run both arms

Run the following for each arm. Set `arm=control` or `arm=prosody`.
Use a different scratch directory on each allocation. The smoke test uses
real examples, evaluates and saves at step 4, then restores both optimizers and
continues to step 6. Its weights stay separate from the full run.

```bash
set -e
python materialize.py "$arm" "$WORK/features" "$SCRATCH/small-$arm" --smoke
for step in 4 6; do
    python train_vocoder.py "$arm" "$SCRATCH/small-$arm" "$SCRATCH/smoke" --smoke-steps "$step"
done
python materialize.py "$arm" "$WORK/features" "$SCRATCH/full-$arm"
python train_vocoder.py "$arm" "$SCRATCH/full-$arm" "$WORK/exp"
```

Only train and dev files are passed to the trainer. The held-out eval set is
reserved for later scoring. On a scheduler, set `PWG_DEADLINE` to a Unix
timestamp several minutes before the allocation ends. Exit 75 requests a
new allocation. Rerun the same commands with fresh scratch and the same
persistent directories. Use one writer per arm. Restarts restore model,
optimizer, scheduler, epoch and step counters. The data loader reshuffles on
restart, so sample order can differ from an uninterrupted run.

Each `$WORK/exp/$arm` contains `config.yml`, `latest.json`, rolling saves
every 10k steps and permanent checkpoints every 50k steps. At completion,
`DONE.json` records the SHA-256 of `checkpoint-400000steps.pkl`.
Use `generator-400000steps.pkl` and `config.yml` together for inference.
