# Trained Models

This folder contains three trained SPASHTA checkpoints. **Use `model_lite_v2`**: it is the only one trained on public data with held-out splits, and it is better than both older models on unseen speakers and noise.

## Model Summary

| Model | Total Parameters | Trainable Parameters | Base Channels | DPGRNN Stages | Dilations | Deep Filter |
|---|---:|---:|---:|---:|---|---:|
| **model_lite_v2** | **49,048** | 24,472 | 16 | 2 | 1, 2, 5 | 3 × 48 bins |
| **model_lite** | **49,048** | 24,472 | 16 | 2 | 1, 2, 5 | 3 × 48 bins |
| **model_high** | **149,348** | 124,772 | 32 | 3 | 1, 2, 4, 8, 16 | 5 × 64 bins |

Both variants use the causal GTCRN-DF architecture implemented in `model.py`.

## model_lite_v2 (December 2026, Kaggle T4)

- **Data:** LibriSpeech `train-clean-100` capped at 40 h over all 251 speakers; 2,857 FSD50K clips (gunshot, explosion, boom, fireworks, thunder as impulsive noise; wind, rain, engine, truck, road vehicle, aircraft as background; clips also tagged with voice or music dropped); 4,000 simulated room impulse responses (`--p_reverb 0.3`); plus the bundled `sample_data`. Validation used `dev-clean`, FSD50K dev-val and real measured rooms; the test split was never used during training.
- **Schedule:** 200 epochs × 1,000 steps, batch 16, fp32, curriculum to −15 dB over 15 epochs, silent-suppression ramp over 50 epochs, cosine LR from 1e-3. The run was cancelled once at epoch 24 and resumed from `train_state.pt` with the same schedule (`notebooks/kaggle_push.py --resume_dir`). Total about 7.6 h of training.
- **Selection:** best fixed-weight validation loss, which was the last epoch (200). `best_model.pt` holds EMA weights.
- **Held-out test (600 items):** SI-SDR −1.5 → 8.2 dB, PESQ 1.32 → 1.67, STOI 0.72 → 0.78. Old `model_lite`: 3.9 dB / 1.42 / 0.73. Full tables: [`../results/heldout_lite_v2/`](../results/heldout_lite_v2/).
- **INT8:** `gtcrn_int8.bin` (66.3 kB) is the firmware export of `best_model.pt`. Float vs INT8 SI-SDR: −0.001 dB mean, −0.48 dB worst over 48 test files. Not flashed or measured on the board yet; `embedded/main/gtcrn_int8.bin` is still the old `model_lite`.
- Files: `best_model.pt`, `last_model.pt`, `history.csv`, `run_args.json`, `training_curves.png`, `test_quick.json` (train.py's own dynamic-mix test-split check), `gtcrn_int8.bin` + `.json`.

## What the older checkpoints (model_lite, model_high) were trained on (read this first)

- **Data:** only the bundled `sample_data/`: 5 speech clips (5.3 minutes in total), 4 gunfire/grenade recordings (26 s) and 2 background recordings (12 s), mixed on the fly.
- **Validation was not held out.** The old split code fell back to "validation = one training file" for corpora this small, so `history.csv` validation figures and the old README's PESQ/STOI table were computed on training audio. Re-measured numbers, labelled as in-distribution: [`../results/legacy_in_distribution/`](../results/legacy_in_distribution/).
- **Runs ended early:** `model_lite` stopped at epoch 100 of 120 and `model_high` at 131 of 150 (see `history.csv`), so neither finished its cosine learning-rate schedule.
- **Validation loss is not comparable across epochs** in these histories: the silent-suppression weight ramped inside the validation loss too. Fixed in the current `train.py`.
- **Deployed:** `embedded/main/gtcrn_int8.bin` is the INT8 export of `model_lite/best_model.pt` (re-exporting reproduces it byte for byte).

Treat both as demonstrations that the architecture can learn this task. On the held-out test set they gain about 5.5 dB SI-SDR (vs 12 dB in-distribution) and slightly degrade clean input; see [`../results/heldout_lite_v2/before/`](../results/heldout_lite_v2/before/).

## Training & Data Configuration (older checkpoints)

| Parameter | model_lite | model_high |
|---|---:|---:|
| Sample rate | 16 kHz | 16 kHz |
| Segment length | 4 s | 4 s |
| Training SNR | -15 to +20 dB | -15 to +20 dB |
| SNR curriculum | -5 → -15 dB / 12 epochs | -5 → -15 dB / 15 epochs |
| Hard examples | 45% / 10 dB span | 45% / 10 dB span |
| Speech-only probability | 6% | 6% |
| Noise-only probability | 6% | 6% |
| Burst-noise probability | 55% | 55% |
| Mix RMS | 0.1 | 0.1 |
| FFT / hop | 512 / 256 | 512 / 256 |
| TRA bands | 8 | 8 |
| Epochs | 120 | 150 |
| Steps / epoch | 400 | 500 |
| Validation items | 768 | 768 |
| Batch size | 16 | 16 |
| Learning rate | 1e-3 | 1e-3 |
| Warmup | 3 epochs | 3 epochs |
| Minimum LR ratio | 0.02 | 0.02 |
| Weight decay | 1e-5 | 1e-5 |
| Gradient clipping | 5.0 | 5.0 |
| EMA decay | 0.999 | 0.999 |

## Loss Configuration

| Parameter | Value |
|---|---:|
| Spectral loss weight | 1.0 |
| SNR loss weight | 0.25 |
| Multi-resolution STFT loss weight | 0.35 |
| Speech preservation weight | 3.0 |
| Active-frame suppression | 1.0 |
| Silent-frame suppression | 2.0 → 8.0 |
| Silent suppression ramp | 40 epochs (lite) / 50 epochs (high) |
| Magnitude compression power | 0.3 |
| Speech band | 250–5000 Hz |
| Speech-band weight | 2.0 |
| Speech activity threshold | -40 dB |

### Checkpoints

Each model directory contains:

- `best_model.pt` — best validation checkpoint
- `last_model.pt` — final training checkpoint
- `history.csv` — training history
- `run_args.json` — exact configuration used for the run