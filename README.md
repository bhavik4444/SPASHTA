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
| Shipped checkpoints (`trained_models/`) | `model_high` (125k trainable params) and `model_lite` (24k). **Trained on the bundled `sample_data` only: 5 speech clips (5.3 min), 4 gunfire recordings (26 s), 2 background recordings (12 s).** |
| Generalisation to unseen speakers and unseen noise | **Not measured yet.** The Kaggle notebook in `notebooks/` measures it on LibriSpeech + FSD50K test splits. |
| INT8 export | Working. The firmware blob is `model_lite` (66 kB). Float vs INT8 SI-SDR differs by 0.1 dB on average (`quantization/verify_export.py`, 6 files). |
| ESP32-S3 firmware | Builds a streaming runtime with an Xtensa SIMD kernel. **On-device latency, RAM and power have not been measured.** |

---

## Results so far, and what they do not show

### The existing checkpoints, on the data they were trained on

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

What it does not show: anything about unseen speakers, unseen gunfire recordings, real microphones, or reverberant rooms. Getting those numbers is what the Kaggle notebook is for.

### No-reference scores on the two demo clips

`examples/normal/noisy.wav` and `examples/extreme/noisy.wav`, scored with DNSMOS P.835. This is a neural estimate of a listening-test score on a 1–5 scale and needs no clean reference. Two clips are an anecdote, and DNSMOS was trained on household and office noise, so treat these as a sanity check only.

| Method | SIG (speech) | BAK (background) | OVRL (overall) |
|---|---:|---:|---:|
| input | 2.26 | 1.52 | 1.50 |
| Wiener | 2.32 | 1.61 | 1.58 |
| model_lite | 2.65 | 3.36 | 2.22 |
| model_high | 2.77 | 3.43 | 2.33 |

Most of the gain is in BAK (less audible noise). On the milder clip, SIG drops slightly (3.25 → 3.13), meaning the model removes a little speech along with the noise. Per-clip scores: [`results/demo_clips_dnsmos/`](results/demo_clips_dnsmos/).

### Size and speed

| | model_lite | model_high |
|---|---:|---:|
| Trainable parameters | 24,472 | 124,772 |
| Fixed ERB filterbank weights | 24,576 | 24,576 |
| INT8 blob (`export_int8.py`) | 66 kB | not exported |
| Real-time factor, PyTorch, 1 CPU thread (cloud x86 VM) | 0.02 | 0.045 |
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

[`notebooks/spashta_kaggle_train.ipynb`](notebooks/spashta_kaggle_train.ipynb) runs the whole pipeline on a free Kaggle GPU in one session of about 11 hours. Set Accelerator to GPU and turn Internet on, then *Run all*. `QUICK = True` runs every step with tiny settings in about 30 minutes, to check the pipeline before committing a full session.

What it does:

1. Downloads and arranges the data with official, disjoint splits (`scripts/prepare_data.py`).
2. Builds a fixed test set from test-split files only. Every item contains noise. A quarter of the items have reverberant speech from real measured rooms.
3. Scores the shipped checkpoints on it. These are their first held-out numbers.
4. Trains a new model. `--time_budget_hours` saves state before the session limit. `--fit_epochs_to_budget` sizes the learning-rate schedule to the time available.
5. Scores old vs new vs Wiener, broken down by SNR, noise category, impulsive vs continuous, and reverb.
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

The network architecture is unchanged, so new `lite` checkpoints work with the existing C runtime.

---

## Known limitations

- **No generalisation numbers yet.** The shipped models have heard 5 minutes of speech and 4 gunfire recordings. Expect them to do much worse on new voices and new weapons than the in-distribution table suggests. Run the notebook before drawing conclusions.
- **Synthetic mixtures.** Speech and noise are recorded separately and added digitally. A real headset close to a rifle also clips, compresses, and picks up the blast through the body. Only real recordings, scored with DNSMOS and listened to, can measure that gap.
- **Domain mismatch in the public data.** LibriSpeech is calm read speech. FSD50K gunfire is mostly civilian and sound-design recordings. Neither resembles shouted radio speech next to artillery.
- **Mono, 16 kHz only.** A second microphone would help at very low SNR; see H-GTCRN below.
- **A blast destroys the speech under it.** During a gunshot that is 20–30 dB above the speech, the speech under it is mostly gone. The model can attenuate the blast and bridge short gaps with the deep filter. It cannot recover words that were fully masked.
- **Unmeasured on the device.** Latency, memory and power on the ESP32-S3 have not been measured.

---

## Roadmap and related research

Next, in order:

1. Run the Kaggle notebook. Publish the held-out test tables for the old and new checkpoints here, in place of the in-distribution table.
2. Benchmark `gtcrn_last_frame_us()`, RAM and power on the board, and decide whether `lite` can run `LIVE` mode on two cores.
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
├── trained_models/          model_high, model_lite (+ run_args, history)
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
