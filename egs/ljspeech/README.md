# LJSpeech recipes

Besides the stock mel-spectrogram recipe (`voc1`), this directory holds seven
**discrete-token vocoders**: HiFiGAN generators that synthesise 16 kHz speech
from discrete content tokens instead of a mel-spectrogram. They share one
pipeline, one model architecture and one training schedule, and differ only in
which tokenizer produced the tokens — so differences between them are
attributable to the token stream itself.

The HuBERT and WavLM k-means models come from the VoxtLM recipe
(`espnet/egs2/voxtlm_v1`), so these vocoders can resynthesise that speech LM's
output directly.

## Recipes

| Recipe | Content tokens | Codebook | Pretrained weights |
|---|---|---|---|
| `phon_voc1` | [Sony Phonological-Tokenizer](https://huggingface.co/Sony/Phonological-Tokenizer) (fine-tuned WavLM-large) | 2000 | [phon_voc1](https://huggingface.co/RuiRuihigh/ljspeech-discrete-vocoders/tree/main/phon_voc1) |
| `hubert_voc1` | HuBERT-base layer 6 + k-means (`lm1_k1000_Bal`) | 1000 | [hubert_voc1](https://huggingface.co/RuiRuihigh/ljspeech-discrete-vocoders/tree/main/hubert_voc1) |
| `hubert_voc_v1Balk2000` | HuBERT-base layer 6 + k-means (`lm1_k2000_Bal`) | 2000 | [hubert_voc_v1Balk2000](https://huggingface.co/RuiRuihigh/ljspeech-discrete-vocoders/tree/main/hubert_voc_v1Balk2000) |
| `hubert_voc_v1Balk1000_ttskmeans` | HuBERT-base layer 6 + k-means (`lm1_k1000_Bal_ttskmeans`) | 1000 | [hubert_voc_v1Balk1000_ttskmeans](https://huggingface.co/RuiRuihigh/ljspeech-discrete-vocoders/tree/main/hubert_voc_v1Balk1000_ttskmeans) |
| `hubert_voc_v1Balk2000_ttskmeans` | HuBERT-base layer 6 + k-means (`lm1_k2000_Bal_ttskmeans`) | 2000 | [hubert_voc_v1Balk2000_ttskmeans](https://huggingface.co/RuiRuihigh/ljspeech-discrete-vocoders/tree/main/hubert_voc_v1Balk2000_ttskmeans) |
| `wavlm_voc1_1k` | WavLM-large layer 21 + k-means | 1000 | [wavlm_voc1_1k](https://huggingface.co/RuiRuihigh/ljspeech-discrete-vocoders/tree/main/wavlm_voc1_1k) |
| `wavlm_voc1_2k` | WavLM-large layer 21 + k-means | 2000 | [wavlm_voc1_2k](https://huggingface.co/RuiRuihigh/ljspeech-discrete-vocoders/tree/main/wavlm_voc1_2k) |

All tokenizers run at 50 Hz: one token covers exactly 320 samples (20 ms) at
16 kHz, which is why every recipe sets `sampling_rate: 16000` and
`hop_size: 320`. LJSpeech's native 22.05 kHz audio is downsampled to 16 kHz in
stage 1, so these vocoders output 16 kHz.

A `_ttskmeans` model and its `_Bal` counterpart use the same k and the same SSL
layer but a *different* k-means fit, so their token ids are **not**
interchangeable. Always pair a checkpoint with the k-means model it was trained
with.

Weights live in
[RuiRuihigh/ljspeech-discrete-vocoders](https://huggingface.co/RuiRuihigh/ljspeech-discrete-vocoders)
(currently a private repo). Each folder has `generator-400000steps.pkl`
(~65 MB, inference), `checkpoint-400000steps.pkl` (~1 GB, resumes training) and
`config.yml`. `load_model` reads the config from the checkpoint's own
directory, so download both into the same folder.

## Results

LJSpeech `eval`, 250 utterances, scored at 16 kHz with
[VERSA](https://github.com/wavlab-speech/versa). The ParallelWaveGAN recipes
use 400k-step checkpoints and identical `conf/versa.yaml` settings. Bold
marks the best scores among those recipes. The ground-truth row uses the
original recordings resampled to 16 kHz.

| Model | UTMOS ↑ | Whisper WER ↓ | Whisper CER ↓ | MCD ↓ | F0 corr ↑ | F0 RMSE (Hz) ↓ | Spk sim ↑ |
|---|---|---|---|---|---|---|---|
| *ground truth* | *4.435* | *3.00 %* | — | — | — | — | — |
| `phon_voc1` | **4.090** | **2.95 %** | — | **7.25** | **0.622** | **50.6** | **0.887** |
| `hubert_voc_v1Balk2000` | 3.898 | 3.05 % | — | 7.43 | 0.479 | 56.8 | 0.881 |
| `wavlm_voc1_1k` | 3.929 | 3.15 % | — | 7.66 | 0.293 | 66.2 | 0.869 |
| `hubert_voc_v1Balk1000_ttskmeans` | 3.956 | 3.40 % | — | 7.48 | 0.423 | 60.6 | 0.878 |
| `hubert_voc_v1Balk2000_ttskmeans` | 3.858 | 3.49 % | — | 7.57 | 0.474 | 59.6 | 0.866 |
| `hubert_voc1` | 3.984 | 3.72 % | — | 7.55 | 0.427 | 61.4 | 0.873 |
| `wavlm_voc1_2k` | decoded, not scored yet | | | | | | |
| [FocalCodec-Stream](https://huggingface.co/lucadellalib/focalcodec_50hz_2k_causal/tree/d39e41adc934f830f1416d35269a585f184b7fdc) (50 Hz, 2,048 codes, official decoder) | 4.130 | 3.40 % | 2.56 % | 6.94 | 0.604 | 49.2 | 0.726 |
| [WavTokenizer Small](https://huggingface.co/novateur/WavTokenizer/blob/917d513b3162144a78642448d3bb0516d1f51ed2/WavTokenizer_small_600_24k_4096.ckpt) (40 Hz, 4,096 codes, official decoder) | 3.857 | 5.58 % | 3.58 % | 6.54 | 0.666 | 45.5 | 0.597 |
| [BigCodec](https://huggingface.co/Alethia/BigCodec/tree/c6548832eda95a09dcc3485d9b8ef097ce15f387) (80 Hz, 8,192 codes, official decoder) | 4.432 | 3.05 % | 2.44 % | 5.30 | 0.657 | 46.8 | 0.728 |
| [UniCodec](https://huggingface.co/Yidiii/UniCodec_ckpt/tree/4aa066c627c33728da013f2f7db3d1beecb0b34c) (75 Hz, 16,384 codes, official decoder) | 4.434 | 3.32 % | 2.62 % | 4.10 | 0.684 | 45.4 | 0.964 |
| [XCodec2](https://huggingface.co/HKUSTAudio/xcodec2/tree/e412427ed30f0cf9d5e3c95562113deb10a32d03) (50 Hz, 65,536 codes, official decoder) | 4.421 | 3.17 % | 2.55 % | 5.05 | 0.696 | 42.8 | 0.901 |
| [Kanade 25 Hz](https://huggingface.co/frothywater/kanade-25hz/tree/16c9a61ff94a1a197306ab0d4c71865a2ffafbd1) (12,800 codes, Vocos, utterance embedding) | 4.394 | 3.12 % | 2.48 % | 6.77 | 0.686 | 43.8 | 0.711 |
| Kanade 25 Hz (12,800 codes, Vocos, fixed same-speaker embedding) | 4.363 | 3.17 % | 2.51 % | 7.08 | 0.689 | 48.0 | 0.654 |

The official codec checkpoints reconstruct the same 250 recordings. The
original recordings scored 2.92 % WER and 2.40 % CER in those evaluations.
The ground-truth row retains the published ParallelWaveGAN reference score.
UniCodec uses its full codebook in the default evaluation mode.

The two Kanade conditions decode the same content IDs for each utterance. The
utterance condition uses each source utterance's continuous global embedding.
The fixed condition uses the global embedding from `LJ050-0001`, a
same-speaker recording outside the evaluation split. Kanade reconstruction
used PyTorch SDPA on Apple Metal and the official Vocos decoder on CPU.
Scoring used the same VERSA configuration on Delta as the other codecs.

Among the 400k-step ParallelWaveGAN recipes, `phon_voc1` and
`hubert_voc_v1Balk2000` are within 0.05 percentage points of the original
recordings' WER. `phon_voc1` has the highest UTMOS (4.090) and F0 correlation
(0.622) among those recipes. Their per-utterance UTMOS is more variable than
that of the original recordings (standard deviation 0.26–0.31 vs. 0.065).

## Training behaviour

![train vs dev mel loss](mel_loss_curves.png)

Dev mel loss bottoms out early and then creeps back up while train loss keeps
falling — the HuBERT models reach their best dev loss at 42k-119k steps, and
`phon_voc1` only at ~290k. The later recipes (`_ttskmeans`, `wavlm_*`) set
`train_max_steps: 400000` so training ends by itself; `phon_voc1`,
`hubert_voc1` and `hubert_voc_v1Balk2000` still carry upstream HiFiGAN's 2.5M
and were stopped by hand. **Watch `eval/mel_loss` and stop early rather than
running to `train_max_steps`**; the 400k checkpoints published above are a
step-matched comparison point, not each model's dev-loss optimum.

## How to run

Stage by stage, as in any recipe here:

```bash
cd egs/ljspeech/hubert_voc1
./run.sh --stage -1 --stop_stage 1   # download, data prep, tokenization (CPU)
./run.sh --stage 2 --stop_stage 2    # training
./run.sh --stage 3 --stop_stage 3 --checkpoint exp/<expdir>/checkpoint-400000steps.pkl
./run.sh --stage 4 --stop_stage 4 --checkpoint exp/<expdir>/checkpoint-400000steps.pkl
```

Before stage 1, put the matching k-means model at `downloads/km_<k>.mdl` (or
pass `--km_path`); `phon_voc1` instead needs the Sony tokenizer in
`downloads/phonological_tokenizer`, and prints the `snapshot_download` call if
it is missing. Stage 1 computes tokens on the same 16 kHz waveform it dumps as
the training target, so tokens and audio are always frame-aligned — unlike
`../vctk/hubert_voc1`, which reads precomputed tokens from a text file.

`myrun.sh` in each recipe is a SLURM controller job that chains all of this
(`sbatch myrun.sh`). It is written for the CLSP grid and carries two
environment-specific details worth copying if you adapt it:

- `conf/slurm.conf` targets the local `cpu`/`gpu` partitions. `phon_voc1` keeps
  the original PSC Bridges-2 config as `conf/slurm_psc.conf`.
- Stage 4 needs a GPU with more than 11 GB. Loading every metric in
  `conf/versa.yaml` at once peaks at ~11.5 GB, so on an 11 GB card every
  scoring job fails to load `whisper_wer` with CUDA OOM **and still exits 0**,
  silently producing an `avg_result.txt` with no WER in it. `cmd.sh` therefore
  reads `CUDA_SLURM_CONF`, and `myrun.sh` sets it to `conf/slurm_clsp_a100.conf`
  for that stage. If your WER column is missing, check the per-job logs.

## Token extraction

`local/preprocess_hubert.py` (shared by the HuBERT and WavLM recipes) extracts
features through espnet2's `S3prlFrontend` and labels them with the same
nearest-centroid computation as espnet's
`egs2/TEMPLATE/asr1/pyscripts/feats/dump_km_label.py`. The tokens it produces
were verified frame-exact against that script for every k-means model used here,
so a vocoder trained with it accepts the speech LM's tokens unchanged. It also
asserts that the k-means codebook size matches `generator_params.num_embs`, so a
mismatched pair fails at startup instead of training on garbage.
