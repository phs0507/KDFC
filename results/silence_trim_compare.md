# Silence-trimmed retraining (101,876 common trials)

| Model | Train/eval audio | Clean K | Clean U | Codec K | Codec U | RIR K | RIR U | Both K | Both U |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RawNet2 | original | 0.27 | 1.84 | 14.84 | 19.17 | 28.97 | 30.91 | 35.97 | 38.11 |
| RawNet2 | silence-trimmed | 1.70 | 9.83 | 13.04 | 22.61 | 28.09 | 34.08 | 33.80 | 38.43 |
| RawGAT-ST | original | 0.06 | 2.99 | 8.31 | 15.95 | 32.67 | 35.00 | 34.12 | 36.38 |
| RawGAT-ST | silence-trimmed | 0.41 | 3.80 | 14.96 | 26.39 | 35.21 | 39.43 | 38.39 | 42.70 |
| AASIST | original | 0.06 | 2.11 | 11.66 | 19.06 | 36.79 | 39.05 | 38.51 | 40.97 |
| AASIST | silence-trimmed | 0.29 | 4.47 | 13.40 | 22.10 | 37.70 | 40.29 | 39.45 | 42.11 |
| SSL-AASIST | original | 2.00 | 8.29 | 7.26 | 14.80 | 25.34 | 31.03 | 30.33 | 34.80 |
| SSL-AASIST | silence-trimmed | 5.29 | 11.67 | 9.65 | 17.16 | 29.98 | 33.54 | 33.20 | 36.51 |
