### Dry vs reverberant speech

Computed from `per_file.csv` and `../test_set_mix_log.csv` (`reverb` column). The target for reverberant items is the direct path + first 50 ms of the real room response. `new_model` in the other files is `model_lite_v2`.

| Group | n | Method | SI-SDR (dB) | PESQ | STOI | eSTOI |
|---|---:|---|---:|---:|---:|---:|
| dry | 455 | noisy | -0.75 ± 0.98 | 1.35 ± 0.04 | 0.74 ± 0.02 | 0.58 ± 0.02 |
| dry | 455 | wiener | -0.79 ± 1.01 | 1.38 ± 0.04 | 0.73 ± 0.02 | 0.59 ± 0.02 |
| dry | 455 | model_lite | 4.71 ± 0.77 | 1.46 ± 0.04 | 0.75 ± 0.02 | 0.59 ± 0.02 |
| dry | 455 | model_high | 5.08 ± 0.76 | 1.47 ± 0.04 | 0.75 ± 0.02 | 0.60 ± 0.02 |
| dry | 455 | model_lite_v2 | 9.44 ± 0.70 | 1.73 ± 0.06 | 0.80 ± 0.02 | 0.66 ± 0.02 |
| reverberant (real RIR) | 145 | noisy | -4.01 ± 1.56 | 1.23 ± 0.05 | 0.67 ± 0.03 | 0.51 ± 0.04 |
| reverberant (real RIR) | 145 | wiener | -3.92 ± 1.65 | 1.25 ± 0.05 | 0.66 ± 0.03 | 0.52 ± 0.04 |
| reverberant (real RIR) | 145 | model_lite | 1.45 ± 1.38 | 1.29 ± 0.04 | 0.67 ± 0.03 | 0.50 ± 0.04 |
| reverberant (real RIR) | 145 | model_high | 1.66 ± 1.29 | 1.31 ± 0.05 | 0.68 ± 0.03 | 0.51 ± 0.04 |
| reverberant (real RIR) | 145 | model_lite_v2 | 4.44 ± 1.46 | 1.46 ± 0.07 | 0.72 ± 0.03 | 0.56 ± 0.04 |
