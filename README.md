<h1 align="center">SPASHTA</h1>

<p align="center"><b>Single-channel speech enhancement for gunfire, blasts, wind and engine noise, small enough for an ESP32-S3</b></p>

SPASHTA is a causal speech-enhancement network (GTCRN-DF, a modified [GTCRN](https://github.com/Xiaobin-Rong/gtcrn)) with a PyTorch training pipeline, an evaluation harness, and a hand-written INT8 C runtime for the ESP32-S3. It takes one microphone signal at 16 kHz and returns the speech with the noise suppressed, frame by frame, using no future audio.

This README describes what the project does today and what has actually been measured. Where something has not been measured yet, it says so.

---

## Contents

1. [Status](#status)
2. [Results so far, and what they do not show](#results-so-far-and-what-they-do-not-show)
3. [Quick start](#quick-start)
4. [Training on real public data (Kaggle)](#training-on-real-public-data-kaggle)
5. [How the training data is built](#how-the-training-data-is-built)
6. [Model](#model)
7. [Evaluation method](#evaluation-method)
8. [Embedded deployment](#embedded-deployment)
9. [What changed in this branch](#what-changed-in-this-branch)
10. [Known limitations](#known-limitations)
11. [Roadmap and related research](#roadmap-and-related-research)
12. [Repository layout](#repository-layout)
13. [References](#references)

---

## Status

| Part | State |
|---|---|
| Model (`model.py`) | Working. Causal (checked by a perturbation test at several frames), level-invariant, identity-initialised. |
| Training (`train.py`) | Working. Dynamic mixing with exact targets, EMA, mixed precision, resumable runs, time budget. |
| New checkpoint (`trained_models/model_lite_v2/`) | Same `lite` architecture (24k trainable params), trained on Kaggle on 40 h of LibriSpeech (251 speakers), 2,857 FSD50K noise clips, 4,000 simulated rooms and the bundled recordings. 200 epochs × 1,000 steps, best checkpoint at epoch 200. |
| Older checkpoints (`trained_models/model_lite`, `model_high`) | **Trained on the bundled `sample_data` only: 5 speech clips (5.3 min), 4 gunfire recordings (26 s), 2 background recordings (12 s).** |
| Generalisation to unseen speakers and unseen noise | **Measured** on 600 test-split mixtures (unseen speakers, unseen noise clips, real measured rooms). See below. |
| INT8 export | Working. The current firmware blob is the old `model_lite` (66 kB). `model_lite_v2` exports to a 66.3 kB blob with a mean float-vs-INT8 SI-SDR difference of −0.001 dB (worst −0.48 dB, 48 test files). It has not been flashed yet. |
| ESP32-S3 firmware | Builds a streaming runtime with an Xtensa SIMD kernel. **On-device latency, RAM and power have not been measured.** |

---

## Results so far, and what they do not show

### Held-out test: unseen speakers, unseen noise, real rooms

600 six-second mixtures built by `sound_mixer.py` from **test-split files only**: LibriSpeech `test-clean` speakers (none in training), FSD50K `eval` clips (none in training), and a quarter of the items convolved with **real** measured room responses (training only saw simulated rooms). 150 items per phase from −20 to +20 dB SNR, every item contains interference. Mean ± 95% confidence interval.

| Input SNR | n | Noisy input<br>SI-SDR / PESQ / STOI | Wiener filter<br>SI-SDR / PESQ / STOI | model_lite (old)<br>SI-SDR / PESQ / STOI | model_high (old)<br>SI-SDR / PESQ / STOI | **model_lite_v2**<br>SI-SDR / PESQ / STOI |
|---|---:|---|---|---|---|---|
| below −10 dB | 127 | −16.3 / 1.13 / 0.48 | −17.2 / 1.12 / 0.46 | −7.4 / 1.14 / 0.49 | −6.7 / 1.15 / 0.50 | **−1.5 / 1.23 / 0.53** |
| −10 to −5 dB | 73 | −8.4 / 1.11 / 0.62 | −8.3 / 1.09 / 0.61 | 0.9 / 1.23 / 0.64 | 1.5 / 1.25 / 0.66 | **5.5 / 1.40 / 0.72** |
| −5 to 0 dB | 100 | −3.5 / 1.10 / 0.70 | −2.9 / 1.11 / 0.69 | 3.9 / 1.24 / 0.72 | 4.3 / 1.25 / 0.73 | **7.4 / 1.40 / 0.79** |
| 0 to 5 dB | 108 | 1.2 / 1.21 / 0.78 | 1.7 / 1.23 / 0.78 | 6.9 / 1.40 / 0.79 | 7.2 / 1.42 / 0.80 | **10.2 / 1.62 / 0.86** |
| 5 to 10 dB | 65 | 6.0 / 1.44 / 0.87 | 6.5 / 1.47 / 0.87 | 9.4 / 1.61 / 0.86 | 9.7 / 1.65 / 0.87 | **13.3 / 2.02 / 0.92** |
| above 10 dB | 127 | 12.4 / 1.84 / 0.92 | 12.3 / 1.95 / 0.91 | 11.7 / 1.86 / 0.90 | 11.5 / 1.86 / 0.89 | **16.0 / 2.31 / 0.94** |
| **all** | **600** | **−1.5 / 1.32 / 0.72** | **−1.5 / 1.35 / 0.72** | **3.9 / 1.42 / 0.73** | **4.3 / 1.43 / 0.73** | **8.2 / 1.67 / 0.78** |

By noise type (SI-SDR / PESQ / STOI; a file counts once per category it contains):

| Group | n | Noisy input | model_lite (old) | **model_lite_v2** |
|---|---:|---|---|---|
| impulsive bursts | 406 | −3.1 / 1.29 / 0.71 | 3.1 / 1.40 / 0.71 | **7.5 / 1.63 / 0.77** |
| continuous only | 194 | 1.8 / 1.38 / 0.76 | 5.6 / 1.47 / 0.76 | **9.8 / 1.74 / 0.81** |
| gunshot | 269 | −3.6 / 1.25 / 0.68 | 3.1 / 1.35 / 0.70 | **7.1 / 1.55 / 0.75** |
| explosion | 269 | −3.0 / 1.27 / 0.70 | 2.9 / 1.38 / 0.71 | **7.2 / 1.59 / 0.76** |
| thunder | 265 | −3.4 / 1.27 / 0.69 | 2.1 / 1.37 / 0.69 | **6.7 / 1.58 / 0.75** |
| background only | 32 | 12.2 / 1.85 / 0.92 | 11.2 / 1.78 / 0.89 | **15.7 / 2.29 / 0.94** |
| dry speech | 455 | −0.8 / 1.35 / 0.74 | 4.7 / 1.46 / 0.75 | **9.4 / 1.73 / 0.80** |
| reverberant speech (real rooms) | 145 | −4.0 / 1.23 / 0.67 | 1.5 / 1.29 / 0.67 | **4.4 / 1.46 / 0.72** |

Full tables with eSTOI, mixer phase and confidence intervals, and per-file scores: [`results/heldout_lite_v2/`](results/heldout_lite_v2/) (`before/` = old checkpoints only, `after/` = all methods, where `new_model` is `model_lite_v2`; `after/by_reverb.md` = the dry/reverberant split, computed from the per-file scores and the test-set recipe in `test_set_mix_log.csv`).

What this shows:

- **The old checkpoints did not generalise well.** On unseen data they gain about 5.5 dB SI-SDR, against 12 dB on their own training audio. PESQ moves by 0.1 and STOI barely moves. On clean-ish input (above 10 dB, or background noise only) they make the audio **worse** than doing nothing.
- **Training on real data roughly doubles the gain with the same 24k-parameter network.** `model_lite_v2` improves SI-SDR by 9.8 dB, PESQ by 0.35 and STOI by 0.06 over the input. It beats the old `model_high` (5× the parameters) on SI-SDR, PESQ and STOI in every SNR band and noise category. For SI-SDR the 95% intervals do not overlap in any of them.
- **It no longer damages easy input.** Above 10 dB it adds 3.6 dB SI-SDR and 0.47 PESQ instead of removing them.
- **Real rooms are the next weakness.** On reverberant items the gain over the input is 8.4 dB SI-SDR, against 10.2 dB on dry items, and STOI rises only 0.05. The model trained on simulated rooms and was tested on measured ones.
- **The hardest band is still hard.** Below −10 dB the output is still around −1.5 dB SI-SDR, and STOI only rises from 0.48 to 0.53. When a blast is 20–30 dB above the speech, the masked words are mostly gone.
- **The Wiener filter still does nothing useful against impulsive noise** (−3.5 vs −3.1 dB on burst items), as in the in-distribution test.

### Training curve (`model_lite_v2`)

![training curves](trained_models/model_lite_v2/training_curves.png)

The validation SI-SDR improvement reaches about 10 dB by epoch 15 and creeps up to 10.9 dB by epoch 200. Validation loss was still falling slightly at the end, so a longer run would probably add a little.

### The older checkpoints, on the data they were trained on

The previous README reported PESQ 1.42 → 2.28 and STOI 0.661 → 0.806 over 240 files. Those files were mixed from `Clean clip1.wav`, `ar.wav` and `static.wav`. All three are in the training set: the old train/validation split put a training file into validation whenever the corpus was too small, and `sample_data` is always too small. So those figures measure how well the model reproduces audio it has already seen.

They are re-run below with `evaluate.py`, with a classical baseline added and the 7 files that contained no noise at all removed (their input SI-SDR was ~150 dB, which shifted the dataset mean by about 4 dB). Read them as an **upper bound** on in-distribution performance, not as expected real-world performance.

Speaker: 1 training clip. Noise: 1 training gunfire file + 1 training background file. 233 six-second mixtures. Mean ± 95% confidence interval.

| Input SNR | n | Noisy input<br>SI-SDR / PESQ / STOI | Wiener filter (no training)<br>SI-SDR / PESQ / STOI | model_lite<br>SI-SDR / PESQ / STOI | model_high<br>SI-SDR / PESQ / STOI |
|---|---:|---|---|---|---|
| below −10 dB | 56 | −15.0 / 1.08 / 0.45 | −15.0 / 1.08 / 0.44 | 3.5 / 1.41 / 0.63 | 4.3 / 1.48 / 0.66 |
| −10 to −5 dB | 20 | −7.3 / 1.11 / 0.58 | −6.9 / 1.08 / 0.57 | 8.2 / 1.97 / 0.76 | 9.1 / 2.09 / 0.79 |
| −5 to 0 dB | 44 | −3.0 / 1.14 / 0.65 | −2.2 / 1.13 / 0.64 | 9.7 / 1.98 / 0.82 | 10.5 / 2.14 / 0.84 |
| 0 to 5 dB | 41 | 2.5 / 1.23 / 0.68 | 3.5 / 1.21 / 0.68 | 12.8 / 2.29 / 0.85 | 13.5 / 2.46 / 0.87 |
| 5 to 10 dB | 28 | 6.8 / 1.40 / 0.77 | 7.3 / 1.37 / 0.76 | 15.4 / 2.70 / 0.89 | 16.1 / 2.87 / 0.91 |
| above 10 dB | 44 | 14.2 / 1.96 / 0.84 | 13.9 / 1.95 / 0.83 | 19.8 / 3.16 / 0.92 | 20.4 / 3.34 / 0.94 |
| **all** | **233** | **−0.9 / 1.32 / 0.65** | **−0.5 / 1.31 / 0.65** | **11.2 / 2.21 / 0.80** | **12.0 / 2.35 / 0.82** |

Full tables (by phase, by impulsive vs continuous noise, eSTOI, confidence intervals) and per-file scores: [`results/legacy_in_distribution/`](results/legacy_in_distribution/).

What this table does show:

- **A classical Wiener filter does nothing against this noise.** A minimum-statistics noise tracker assumes the noise changes slowly. A gunshot is over in a few hundred milliseconds, so the tracker never catches it. On mixtures that contain impulsive bursts the Wiener filter scored −3.5 dB SI-SDR against −3.3 dB for the untouched input. This is the gap a learned model has to fill, and it is why this project uses one.
- **The model has the capacity to fit this problem.** On audio it has seen it improves SI-SDR by 12–13 dB and STOI by 0.15–0.17. The question that remains open is how much of that carries over to new voices and new noise.
- **`lite` is close to `high`.** One fifth of the parameters costs about 0.7 dB SI-SDR and 0.14 PESQ here. This gap needs re-measuring on unseen data before choosing what to deploy.

What it does not show: anything about unseen speakers, unseen gunfire recordings, real microphones, or reverberant rooms. The held-out table above answers the first two; real microphones are still open.

### No-reference scores on the two demo clips

`examples/normal/noisy.wav` and `examples/extreme/noisy.wav`, scored with DNSMOS P.835. This is a neural estimate of a listening-test score on a 1–5 scale and needs no clean reference. Two clips are an anecdote, and DNSMOS was trained on household and office noise, so treat these as a sanity check only.

| Method | SIG (speech) | BAK (background) | OVRL (overall) |
|---|---:|---:|---:|
| input | 2.26 | 1.52 | 1.50 |
| Wiener | 2.32 | 1.61 | 1.58 |
| model_lite | 2.65 | 3.36 | 2.22 |
| model_high | 2.77 | 3.43 | 2.33 |
| **model_lite_v2** | 2.72 | **4.00** | **2.50** |

Most of the gain is in BAK (less audible noise). `model_lite_v2` removes clearly more noise than either old model (BAK 4.00 vs 3.43). On the milder clip, SIG drops slightly for every model (3.25 → 3.08 for v2, 3.13 for `model_high`), meaning some speech is removed along with the noise. These are the two bundled demo clips, not field recordings. Per-clip scores: [`results/demo_clips_dnsmos/`](results/demo_clips_dnsmos/) and [`results/heldout_lite_v2/real/`](results/heldout_lite_v2/real/).

### Size and speed

| | model_lite / model_lite_v2 | model_high |
|---|---:|---:|
| Trainable parameters | 24,472 | 124,772 |
| Fixed ERB filterbank weights | 24,576 | 24,576 |
| INT8 blob (`export_int8.py`) | 66 kB | not exported |
| Real-time factor, PyTorch, 1 CPU thread (cloud x86 VM) | 0.02 | 0.045 |
| Real-time factor, PyTorch, 1 CPU thread (Kaggle VM) | 0.04 | 0.074 |
| Algorithmic latency | 32 ms window, 16 ms hop | same |

A real-time factor of 0.02 means one second of audio takes 20 ms to process. This is the offline PyTorch path on a desktop-class CPU. It says nothing about the ESP32-S3.

---

## Quick start

```bash
git clone -b ml-training-refresh https://github.com/bhavik4444/SPASHTA.git
cd SPASHTA
pip install -r requirements.txt

# enhance a file (or a folder)
python infer.py --checkpoint trained_models/model_high/best_model.pt \
    --input examples/extreme/noisy.wav --output out/clean.wav

# build a small test set from the bundled data and score both checkpoints
python sound_mixer.py --data_root sample_data --out_root eval_set
python evaluate.py --eval_root eval_set --out results/sample \
    --checkpoints trained_models/model_high/best_model.pt trained_models/model_lite/best_model.pt

# score your own recordings (no clean reference needed)
python evaluate.py --real_dir my_recordings/ --out results/real \
    --checkpoints trained_models/model_high/best_model.pt
```

`sound_mixer.py` on `sample_data` falls back to a time split, because 5 files are too few to split by file. The last 10% of every file becomes test audio. The shipped checkpoints were trained on whole files, so for them even this "test" audio is training audio. The script prints this warning when it runs.

---

## Training on real public data (Kaggle)

[`notebooks/spashta_kaggle_train.ipynb`](notebooks/spashta_kaggle_train.ipynb) runs the whole pipeline on a free Kaggle GPU (T4) in one session. Set Accelerator to GPU and turn Internet on (needs a phone-verified account), then *Run all*. `QUICK = True` runs every step with tiny settings in about 50 minutes, to check the pipeline before committing a full session.

The easiest way to run it is from your own machine with the Kaggle CLI and an API token in `~/.kaggle/access_token`:

```bash
python notebooks/kaggle_push.py --model lite --quick      # pipeline check
python notebooks/kaggle_push.py --model lite              # full run
kaggle kernels status <user>/spashta-train-lite
kaggle kernels output <user>/spashta-train-lite -p results/kaggle_run --file-pattern '^(new_model|results)/'
```

`kaggle_push.py` uploads the current working tree (including uncommitted edits) as a private dataset `<user>/spashta-code`, builds the notebook and starts it as a private GPU job, so nothing has to be pushed to GitHub first. Very new Kaggle accounts may be refused ("account is too new to run notebooks") until they are verified.

**If a run stops early**, Kaggle still keeps what was written to `/kaggle/working`, including `new_model/train_state.pt`. Download it and continue:

```bash
kaggle kernels output <user>/spashta-train-lite -p prev_run --file-pattern '^(new_model|results/before)/'
python notebooks/kaggle_push.py --model lite --resume_dir prev_run
```

This uploads the checkpoint as `<user>/spashta-resume` (Kaggle does not accept a cancelled run's output as a notebook input). The new session prepares the data again (about 35 minutes; the same seed gives the same pools and test set), reuses the baseline scores, and continues the same learning-rate schedule from the saved epoch.

Measured timings for the `lite` run on a T4: data preparation 32 minutes, baseline evaluation 22 minutes, 137 s per 1,000-step epoch (200 epochs = 7.6 h), final evaluation + DNSMOS + INT8 check about 45 minutes. The notebook gives training whatever is left of the 12-hour session after reserving time for the final steps.

What it does:

1. Downloads and arranges the data with official, disjoint splits (`scripts/prepare_data.py`).
2. Builds a fixed test set from test-split files only. Every item contains noise. A quarter of the items have reverberant speech from real measured rooms.
3. Scores the shipped checkpoints on it. These are their first held-out numbers.
4. Trains a new model. `--time_budget_hours` saves state before the session limit. `--fit_epochs_to_budget` sizes the learning-rate schedule to the time available.
5. Scores old vs new vs Wiener, broken down by SNR, mixer phase, noise category, and impulsive vs continuous. The test-set CSV records which items are reverberant.
6. Scores real recordings with DNSMOS. Add your own as a Kaggle dataset.
7. Exports and verifies the INT8 blob for the firmware.
8. Zips checkpoints, curves, tables and audio examples into `spashta_outputs.zip`.

### Datasets

| Role | Dataset | Train / val / test | Licence | Notes |
|---|---|---|---|---|
| Speech | [LibriSpeech](https://www.openslr.org/12) | train-clean-100 (capped at 40 h, all 251 speakers) / dev-clean / test-clean | CC BY 4.0 | Speakers are disjoint across splits. Read audiobook speech, not radio speech under stress. |
| Impulsive noise | [FSD50K](https://zenodo.org/records/4060432): `Gunshot_and_gunfire`, `Explosion`, `Boom`, `Fireworks`, `Thunder` | FSD50K dev-train / dev-val / eval | CC BY (dataset); each clip CC0, CC-BY or CC-BY-NC | Human-verified labels. Clips also tagged with voice or music are dropped. Mostly civilian firearms and sound-design recordings, not calibrated battlefield audio. |
| Background | FSD50K: `Wind`, `Rain`, `Engine`, `Truck`, `Motor_vehicle_(road)`, `Aircraft` | same | same | |
| Reverb | [OpenSLR 28](https://www.openslr.org/28) RIRs | simulated rooms / real RIRs (RWCP, REVERB, AIR), split between val and test | Apache 2.0 | The model trains on simulated rooms and is tested on real ones. |
| Your recordings | `sample_data/` | train only | yours | Too few files to test on. |

FSD50K clips are fetched one at a time from a [Hugging Face mirror](https://huggingface.co/datasets/Fhrozen/FSD50k), so only the selected classes are downloaded. If the mirror fails, the script falls back to the official Zenodo archives. Some clips are CC-BY-NC. If a trained model is ever used commercially, filter those out using FSD50K's per-clip licence metadata first.

### Training locally

```bash
python scripts/prepare_data.py --out data            # ~12-16 GB peak disk
python train.py --data_root data --out_dir checkpoints/run1 \
    --p_reverb 0.3 --time_budget_hours 10 --fit_epochs_to_budget
python sound_mixer.py --data_root data --out_root data_eval/test --p_reverb 0.25
python evaluate.py --eval_root data_eval/test --out results/run1 \
    --checkpoints checkpoints/run1/best_model.pt
```

Resume an interrupted run with `--resume checkpoints/run1/train_state.pt`. Use the `lite` architecture flags (`--base_channels 16 --n_dpgrnn 2 --dilations 1 2 5 --df_order 3 --df_bins 48`) if the result should drop into the existing firmware.

---

## How the training data is built

Training never reads pre-mixed files. `dataset.DynamicMixDataset` builds a fresh mixture every time a sample is requested:

1. **Speech.** A random 4 s crop is taken from a training speech file, retrying to avoid landing in a pause. It is set to a random active-speech level between −28 and −16 dBFS. With `--p_reverb`, the speech is first convolved with a room impulse response. The reverberant version goes into the mixture. The target keeps only the direct path plus the first 50 ms of reflections, so the model learns to remove late reverb without being asked to undo early reflections.
2. **Impulsive noise.** One or two files are drawn without replacement. With probability 0.55 each file is placed as 1–5 sparse **bursts** (120–1200 ms, random positions and gains, short fades) instead of a continuous texture. Bursts are cut to start just before a loud frame of the source recording. Gunfire files are mostly silence between shots, and uniformly random excerpts often contained no shot at all.
3. **Background.** Zero to two stationary files are added at −15 to 0 dB relative to the impulsive noise.
4. **Silence guard.** Any crop more than 40 dB below its file's active level is rejected and redrawn. Normalising such a crop to unit level would turn the file's hiss into "noise". A bug in the old silence check (`rms()` returns 1e-6 for digital silence, so `rms < 1e-8` never fired) let all-zero noise through, producing items labelled −9 dB that were really clean speech. With the bundled data this hit about 0.1% of items.
5. **SNR.** The SNR is drawn from −15 to +20 dB. 45% of draws land in the bottom 10 dB, where the model fails most. A curriculum starts training at −5 dB and widens the range over the first epochs. SNR means active speech level vs noise RMS over the whole segment, so a "0 dB" item with sparse bursts has blasts peaking far above the speech. The test-set CSV logs that peak ratio separately (`peak_to_speech_db`).
6. **Extras.** Spectral tilt (mic colouration), occasional clipping of the mixture only, 6% speech-only items (nothing should be removed) and 6% noise-only items (the target is silence).
7. **Joint scaling.** Mixture and target are scaled by the same factor, so the target stays the exact speech component of the mixture, sample for sample.

### Splits

`prepare_pools` chooses the split method per folder:

| Mode | When | What it guarantees |
|---|---|---|
| `dirs` | the folder has `train/ val/ test/` subfolders (what `prepare_data.py` writes) | Official dataset splits: unseen speakers and unseen noise clips in val/test |
| `file` | otherwise, if every split gets at least one file | No file shared between splits. Assignment is a stable hash of the file name, the same on every machine. |
| `time` | tiny corpora such as `sample_data` | No audio sample shared, but speakers and recordings are shared. Results are in-distribution only, and the scripts print this. |

The best checkpoint is chosen on the validation split, using a validation loss with fixed weights. The test split is only used at the end.

---

## Model

Full description: [`docs/model_architecture.md`](docs/model_architecture.md). In short:

```mermaid
flowchart LR
    A["Noisy speech, 16 kHz"] --> B["STFT 512 / hop 256<br/>sqrt-Hann"]
    B --> C["Level-invariant features<br/>+ min-statistics SNR channel"]
    C --> D["ERB band merge"]
    D --> E["Encoder: 2 conv + N causal<br/>dilated GTConv blocks<br/>(band-wise TRA)"]
    E --> F["DPGRNN x K<br/>(bi over frequency,<br/>causal over time)"]
    F --> G["Decoder (mirror)"]
    G --> H["Bounded complex mask<br/>+ low-band deep filter"]
    H --> I["iSTFT -> enhanced speech"]
```

| | model_lite | model_high |
|---|---|---|
| Channels / DPGRNN stages | 16 / 2 | 32 / 3 |
| Causal dilations | 1, 2, 5 | 1, 2, 4, 8, 16 |
| Deep filter | 3 taps × 48 bins | 5 taps × 64 bins |
| Past context | 16 frames (256 ms) | 62 frames (~1 s) |

Changes from the original GTCRN, each aimed at low-SNR speech:

- **Level-invariant inputs plus an explicit SNR channel.** A min-statistics noise floor is passed in as a feature, not subtracted from the signal.
- **A bounded, phase-decoupled mask initialised to identity.** Training starts from "pass everything through", which keeps the model out of the "output silence" minimum early in training.
- **Band-wise temporal attention.** Each band gets its own gate, so a blast can be gated in the bands it occupies while speech formants in other bands pass.
- **A causal deep filter on the lowest 2 kHz.** It can rebuild harmonics from neighbouring frames that a per-bin mask would have to throw away.

The loss is a power-compressed complex spectral loss, a soft-clamped SNR term and a multi-resolution STFT loss. An activity-weighted asymmetric term penalises removed speech (×3) more than leftover noise during speech (×1), and pushes hard on leftover noise in pauses (×2, rising to ×8).

---

## Evaluation method

`evaluate.py` scores the untouched input, a classical Wiener filter and each checkpoint on the same files:

- **SI-SDR.** Waveform fidelity in dB.
- **PESQ (wide-band).** Predicted listening quality, roughly −0.5 to 4.5.
- **STOI / eSTOI.** Intelligibility, 0 to 1. For radio speech this matters most: speech that is clear but imperfect beats speech that is clean but unintelligible.
- **Breakdowns.** By input SNR bucket, mixer phase, noise category, and impulsive vs continuous noise, each with a 95% confidence interval.
- **Speed.** Real-time factor and parameter count.
- **Excluded items.** Files with no noise are left out. They only add near-infinite input SI-SDR values.
- **Real recordings.** With `--real_dir`, input and outputs are scored with DNSMOS P.835 (`tools/dnsmos.py`, official ONNX model, downloaded on first use).

These are objective proxies. Before trusting a model in a radio, listen to the outputs, especially at the lowest SNRs and around the blasts themselves.

---

## Embedded deployment

`embedded/` is an ESP-IDF project for an ESP32-S3 (16 MB flash, 8 MB PSRAM). It runs the same network frame by frame in C, with the INT8 dot product in an Xtensa SIMD kernel. `quantization/` holds the exporter, a NumPy reference of the C numerics, and the verifier. See [`docs/embedded_architecture.md`](docs/embedded_architecture.md) and [`quantization/README.md`](quantization/README.md).

Measured in this branch:

- **The firmware blob is `model_lite`.** Re-exporting `trained_models/model_lite/best_model.pt` reproduces `embedded/main/gtcrn_int8.bin` byte for byte.
- **INT8 costs about 0.1 dB.** Mean SI-SDR delta vs float is −0.10 dB (median −0.003 dB, worst −0.58 dB) over 6 files.
- **`model_lite_v2` is ready to flash.** `trained_models/model_lite_v2/gtcrn_int8.bin` (66.3 kB, same architecture and layout) differs from float by −0.001 dB mean, +0.004 dB median and −0.48 dB worst over 48 held-out test files (`verify_export.py` verdict: ship it). It is not in `embedded/main/` yet.

Not measured yet:

- **Latency and real-time margin.** Per-hop compute time on the board (`gtcrn_last_frame_us()`), and therefore whether `GTCRN_MODE_LIVE` keeps up in real time. The firmware's default `RECORD` mode records 20 s first and enhances afterwards.
- **Memory and power.** Internal RAM and PSRAM use, and power draw.
- **Latency definitions disagree.** The Python docs count the 32 ms STFT window. The firmware reports one 16 ms hop. Neither includes the capture and I2S buffers.

---

## What changed in this branch

Everything is on `ml-training-refresh`. `main` is untouched.

| Change | Why |
|---|---|
| Train/val/test split modes (`dirs` / `file` / `time`). The silent "validation = a training file" fallback is removed. | The previous validation and evaluation figures were measured on training audio. |
| Model selection on a fixed-weight validation loss | The silent-suppression weight ramped from 2 to 8 inside the validation loss too, so validation loss at different epochs measured different things. |
| Full resume (`train_state.pt`), `--time_budget_hours`, `--fit_epochs_to_budget`, `--patience` | Both shipped runs stopped short of their planned epochs (100 of 120, 131 of 150), probably at a session limit. A cut-off cosine schedule leaves the learning rate high. |
| Fixed silence check, silent-crop rejection, burst excerpts aligned to loud frames, DC removal, no repeated file in one mixture | Mixtures labelled noisy that contained no noise; bursts that contained no shot. |
| Reverb augmentation, with a direct-path + 50 ms target (`--p_reverb`) | Real headsets are used in rooms and vehicles. Without reverb in training the model has never heard a room. |
| `sound_mixer.py`: test split by default, every item contains noise, CSV logs bursts / peak-to-speech ratio / reverb | Honest, explainable test sets. |
| `evaluate.py` (Wiener baseline, breakdowns, CIs, RTF, DNSMOS) | One averaged number hid where the model fails. |
| `scripts/prepare_data.py` and the Kaggle notebook | Real data with real splits. |
| Parallel int16 cache with first-channel downmix for RIRs | Halves disk use. Averaging multichannel RIR channels would comb-filter them. |
| Stronger causality test, UTF-8 `requirements.txt` (was UTF-16) | Correctness and portability. |
| `--amp auto` uses bf16 only on GPUs with native support (sm_80+), fp32 otherwise | On a T4, PyTorch reports bf16 as supported but emulates it. Switching to fp32 cut a training step from 0.47 s to 0.14 s. |
| `notebooks/kaggle_push.py`, `--resume_dir`, session-fitted training budget | Run the notebook on unpushed code, continue a stopped run, and stay inside Kaggle's 12-hour limit whatever the download speed. |
| `trained_models/model_lite_v2` and `results/heldout_lite_v2/` | The first model trained and measured on held-out public data. |

The network architecture is unchanged, so new `lite` checkpoints work with the existing C runtime.

---

## Known limitations

- **Held-out, but still synthetic and public.** `model_lite_v2` is measured on unseen speakers and unseen FSD50K clips. That is a much better test than before, but it is still LibriSpeech and FSD50K, mixed digitally.
- **The old checkpoints generalise poorly.** `model_lite` and `model_high` (trained on `sample_data`) gain about 5.5 dB on unseen data and slightly degrade clean input. The firmware still ships the old `model_lite` blob.
- **Synthetic mixtures.** Speech and noise are recorded separately and added digitally. A real headset close to a rifle also clips, compresses, and picks up the blast through the body. Only real recordings, scored with DNSMOS and listened to, can measure that gap.
- **Domain mismatch in the public data.** LibriSpeech is calm read speech. FSD50K gunfire is mostly civilian and sound-design recordings. Neither resembles shouted radio speech next to artillery.
- **Mono, 16 kHz only.** A second microphone would help at very low SNR; see H-GTCRN below.
- **A blast destroys the speech under it.** During a gunshot that is 20–30 dB above the speech, the speech under it is mostly gone. The model can attenuate the blast and bridge short gaps with the deep filter. It cannot recover words that were fully masked.
- **Unmeasured on the device.** Latency, memory and power on the ESP32-S3 have not been measured. `model_lite_v2` has passed the INT8 check on a PC but has not run on the board.

---

## Roadmap and related research

Next, in order:

1. ~~Run the Kaggle notebook and publish held-out tables.~~ Done: `model_lite_v2`, see above.
2. Flash `trained_models/model_lite_v2/gtcrn_int8.bin` in place of `embedded/main/gtcrn_int8.bin` and listen to it on the board. Then benchmark `gtcrn_last_frame_us()`, RAM and power on the board, and decide whether `lite` can run `LIVE` mode on two cores.
3. Collect a few minutes of real headset recordings near gunfire or a range, and score them with `evaluate.py --real_dir`.
4. Try architecture ideas from recent ultra-light work, keeping the C runtime in step:
   - **UL-UNAS** (Rong et al., 2025) found affine PReLU and a causal time-frequency attention block via architecture search, beating GTCRN at the same compute.
   - **AdaptCRN** (Wang et al., IEEE TASLP 2025) uses input-dependent convolution kernels. This targets the main weakness here: one fixed kernel has to handle both silence and blasts.
   - **CoFi-Lite** (Yang et al., July 2026) runs two symmetric paths, one for full-band envelope and one for low-frequency detail. It beats GTCRN at about 40% of the compute, and it resembles SPASHTA's full-band mask plus low-band deep filter.
   - **H-GTCRN** (Wang et al., Interspeech 2025) combines classical IVA with a dual-channel GTCRN for low-SNR conditions. It is the obvious route if the hardware gets a second microphone.
   - **DeepFilterNet** (Schröter et al.) provides the deep-filtering idea already used here, and is a strong open baseline to compare against on the same test set.
5. Filter CC-BY-NC clips out of the training set if the model is ever used commercially.

---

## Repository layout

```text
SPASHTA/
├── model.py                 GTCRN-DF network (+ self-tests: python model.py)
├── dataset.py               dynamic mixing, splits, int16 cache, reverb
├── train.py                 training loop (EMA, AMP, resume, time budget)
├── infer.py                 enhance a file or folder with a checkpoint
├── evaluate.py              reference-based and no-reference evaluation
├── sound_mixer.py           writes a fixed test set (mixed/, target/, csvs/)
├── scripts/prepare_data.py  downloads LibriSpeech, FSD50K subset, OpenSLR-28 RIRs
├── notebooks/               Kaggle notebook (+ build_notebook.py that generates it)
├── tools/dnsmos.py          DNSMOS P.835 no-reference scorer
├── trained_models/          model_lite_v2 (+ INT8 blob, curves), model_high, model_lite
├── results/                 measured results referenced in this README
├── sample_data/             the bundled 5 speech + 6 noise recordings
├── examples/                demo clips (noisy and enhanced)
├── tests/                   older metric scripts and spectrogram plotting
├── quantization/            INT8 exporter, numerics reference, verifier, QAT
├── embedded/                ESP-IDF firmware for the ESP32-S3
└── docs/                    model and firmware architecture notes
```

---

## References

- X. Rong et al., "GTCRN: A Speech Enhancement Model Requiring Ultralow Computational Resources," ICASSP 2024. [code](https://github.com/Xiaobin-Rong/gtcrn)
- X. Rong et al., "UL-UNAS: Ultra-Lightweight U-Nets for Real-Time Speech Enhancement via Network Architecture Search," 2025. [arXiv:2503.00340](https://arxiv.org/abs/2503.00340)
- D. Wang et al., "Adaptive Convolution for CNN-based Speech Enhancement Models," IEEE TASLP 2025. [arXiv:2502.14224](https://arxiv.org/abs/2502.14224)
- L. Yang et al., "CoFi-Lite: Pushing the Limits of Ultra-Lightweight Speech Enhancement," 2026. [arXiv:2607.10142](https://arxiv.org/abs/2607.10142)
- Z. Wang et al., "A Lightweight Hybrid Dual Channel Speech Enhancement System under Low-SNR Conditions," Interspeech 2025. [arXiv:2505.19597](https://arxiv.org/abs/2505.19597)
- H. Schröter et al., "DeepFilterNet: A Low Complexity Speech Enhancement Framework for Full-Band Audio based on Deep Filtering," ICASSP 2022.
- R. Martin, "Noise Power Spectral Density Estimation Based on Optimal Smoothing and Minimum Statistics," IEEE TSAP 2001.
- Y. Ephraim and D. Malah, "Speech Enhancement Using a Minimum Mean-Square Error Short-Time Spectral Amplitude Estimator," IEEE TASSP 1984 (decision-directed Wiener baseline).
- E. Fonseca et al., "FSD50K: An Open Dataset of Human-Labeled Sound Events," IEEE/ACM TASLP 2022.
- V. Panayotov et al., "LibriSpeech: An ASR Corpus Based on Public Domain Audio Books," ICASSP 2015.
- T. Ko et al., "A Study on Data Augmentation of Reverberant Speech for Robust Speech Recognition," ICASSP 2017 (OpenSLR 28).
- C. K. A. Reddy et al., "DNSMOS P.835: A Non-Intrusive Perceptual Objective Speech Quality Metric," ICASSP 2022.
