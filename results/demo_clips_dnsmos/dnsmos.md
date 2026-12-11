DNSMOS P.835 on 2 real recording(s) (no clean reference; 1-5 scale, higher is better).

| File | Method | SIG | BAK | OVRL |
|---|---|---:|---:|---:|
| extreme_noisy.wav | input | 1.27 | 1.21 | 1.12 |
| extreme_noisy.wav | wiener | 1.38 | 1.31 | 1.19 |
| extreme_noisy.wav | model_high | 2.40 | 3.23 | 1.97 |
| extreme_noisy.wav | model_lite | 2.17 | 3.11 | 1.76 |
| normal_noisy.wav | input | 3.25 | 1.83 | 1.87 |
| normal_noisy.wav | wiener | 3.27 | 1.91 | 1.96 |
| normal_noisy.wav | model_high | 3.13 | 3.63 | 2.69 |
| normal_noisy.wav | model_lite | 3.14 | 3.62 | 2.68 |

| Method | mean SIG | mean BAK | mean OVRL |
|---|---:|---:|---:|
| input | 2.26 | 1.52 | 1.50 |
| wiener | 2.32 | 1.61 | 1.58 |
| model_high | 2.77 | 3.43 | 2.33 |
| model_lite | 2.65 | 3.36 | 2.22 |
