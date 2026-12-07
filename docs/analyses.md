# KDFC detailed analyses

Supplementary analyses of the KDFC evaluation set, each followed by a short summary. Unless stated otherwise, every table
is recomputed from score files on the **101,897 common trials** (7,284 bona fide, 94,613 spoof): the source IDs present
in all four processing conditions. EERs are in %. *K* and *U* are attack-macro EERs: the equal-weight mean of
per-generator EERs over the 6 known and 9 unseen generators, each generator scored against all bona fide trials.
K/U refer to exposure in KDFC training. Differences are in percentage points ("points"). Recomputed values can differ
from the paper tables by 0.01 points because the paper tables use the ASVspoof DET scorer; see *Result provenance* in the
[README](../README.md#reproducing-the-analyses). Scripts are in [`analysis/`](../analysis/) and machine-readable results in
[`results/`](../results/).

| Section | Content |
|---|---|
| [1. Per-generator EER](#1-per-generator-eer) | Per-generator EER for each detector and processing condition |
| [2. Codec breakdown](#2-codec-breakdown) | Per-generator EER by codec under the Codec condition |
| [3. RIR breakdown](#3-rir-breakdown) | Measured and simulated RIRs under the RIR condition |
| [4. Both condition](#4-both-condition-codec--rir) | Codec and RIR breakdowns when both are applied |
| [5. Errors at a fixed threshold](#5-errors-at-a-fixed-threshold) | FRR and FAR at the development-set EER threshold; channel augmentation |
| [6. Class ratio](#6-class-ratio) | Pooled EER with spoofs subsampled to 1:1 |
| [7. Statistical uncertainty](#7-statistical-uncertainty) | Speaker-cluster bootstrap CIs and training seeds |
| [8. Silence](#8-silence) | Silence-trimmed retraining; leading-silence-only detector |
| [9. Signal statistics and perceptual quality](#9-signal-statistics-and-perceptual-quality) | Duration, loudness, bandwidth, UTMOSv2, loudness-normalized evaluation |
| [10. SpeechFake-KO](#10-cross-dataset-evaluation-on-speechfake-ko) | Cross-dataset evaluation with class substitution |

---

## 1. Per-generator EER

Attack-macro K / U EER for every detector (rows below the Table 4 detectors are the Table 5 KDFC run and the Table 6 models).

| Model | Clean K / U | Codec K / U | RIR K / U | Both K / U |
|---|---:|---:|---:|---:|
| RawNet2 | 0.27 / 1.84 | 14.84 / 19.17 | 28.97 / 30.91 | 35.97 / 38.11 |
| RawGAT-ST | 0.06 / 2.99 | 8.31 / 15.95 | 32.66 / 35.00 | 34.12 / 36.38 |
| AASIST | 0.06 / 2.11 | 11.66 / 19.06 | 36.79 / 39.05 | 38.51 / 40.98 |
| SSL-AASIST | 2.00 / 8.29 | 7.26 / 14.80 | 25.34 / 31.03 | 30.33 / 34.80 |
| SSL-AASIST (Table 5 run) | 2.71 / 10.13 | 6.57 / 15.91 | 30.35 / 35.60 | 34.27 / 38.38 |
| M0 | 16.22 / 20.00 | 23.45 / 27.61 | 40.10 / 40.99 | 43.26 / 43.25 |
| M+M | 14.90 / 20.11 | 21.54 / 27.39 | 39.29 / 40.54 | 41.97 / 42.68 |
| M+K | 9.72 / 15.96 | 17.01 / 23.92 | 38.11 / 40.66 | 41.11 / 42.59 |
| M+M aug | 14.82 / 20.77 | 19.72 / 26.80 | 35.55 / 39.44 | 37.38 / 41.38 |
| M+K aug | 10.95 / 17.71 | 15.82 / 23.99 | 34.62 / 39.71 | 35.90 / 40.77 |

<p align="center"><img src="../assets/per_generator_eer.png" width="100%" alt="Heat maps of per-generator EER for the four Table 4 detectors under Clean, Codec, RIR and Both"></p>

<details>
<summary>Per-generator tables for every detector</summary>

#### RawNet2

Known: first six rows; unseen: next nine.

| Generator | Clean | Codec | RIR | Both |
|---|---:|---:|---:|---:|
| GPT-SoVITS | 0.15 | 14.55 | 27.94 | 34.32 |
| XTTS | 0.03 | 12.55 | 30.55 | 37.27 |
| Zonos | 0.51 | 15.80 | 28.72 | 35.34 |
| Fish-Speech | 0.62 | 18.00 | 30.39 | 37.91 |
| RVC | 0.03 | 13.98 | 27.01 | 34.36 |
| SeedVC | 0.30 | 14.17 | 29.23 | 36.60 |
| OpenVoice | 0.00 | 11.21 | 24.06 | 29.56 |
| Chatterbox | 2.56 | 23.32 | 32.74 | 40.65 |
| CosyVoice | 5.89 | 26.57 | 34.42 | 42.52 |
| FreeVC | 4.44 | 26.29 | 34.35 | 42.60 |
| Diff-HierVC | 2.18 | 20.72 | 36.63 | 43.24 |
| Tacotron2 | 0.03 | 15.95 | 29.20 | 37.22 |
| SuperTonic | 0.51 | 16.38 | 29.19 | 35.28 |
| ElevenLabs | 0.40 | 15.81 | 29.01 | 36.05 |
| Typecast | 0.52 | 16.30 | 28.61 | 35.86 |
| **K (macro)** | 0.27 | 14.84 | 28.97 | 35.97 |
| **U (macro)** | 1.84 | 19.17 | 30.91 | 38.11 |

#### RawGAT-ST

Known: first six rows; unseen: next nine.

| Generator | Clean | Codec | RIR | Both |
|---|---:|---:|---:|---:|
| GPT-SoVITS | 0.03 | 4.57 | 26.70 | 26.85 |
| XTTS | 0.00 | 3.24 | 31.26 | 30.45 |
| Zonos | 0.16 | 9.20 | 32.62 | 34.39 |
| Fish-Speech | 0.04 | 13.04 | 33.38 | 35.62 |
| RVC | 0.07 | 7.39 | 34.83 | 37.25 |
| SeedVC | 0.04 | 12.43 | 37.19 | 40.14 |
| OpenVoice | 0.00 | 4.49 | 30.53 | 29.67 |
| Chatterbox | 0.11 | 8.95 | 31.66 | 31.62 |
| CosyVoice | 1.17 | 27.35 | 37.59 | 40.52 |
| FreeVC | 22.39 | 41.46 | 45.47 | 48.28 |
| Diff-HierVC | 0.07 | 9.79 | 36.12 | 38.81 |
| Tacotron2 | 0.00 | 5.58 | 31.01 | 32.73 |
| SuperTonic | 0.70 | 15.32 | 33.18 | 34.78 |
| ElevenLabs | 1.45 | 17.00 | 37.00 | 37.38 |
| Typecast | 1.06 | 13.62 | 32.45 | 33.62 |
| **K (macro)** | 0.06 | 8.31 | 32.66 | 34.12 |
| **U (macro)** | 2.99 | 15.95 | 35.00 | 36.38 |

#### AASIST

Known: first six rows; unseen: next nine.

| Generator | Clean | Codec | RIR | Both |
|---|---:|---:|---:|---:|
| GPT-SoVITS | 0.03 | 10.12 | 36.37 | 38.96 |
| XTTS | 0.00 | 4.51 | 33.92 | 32.87 |
| Zonos | 0.19 | 14.36 | 36.92 | 38.85 |
| Fish-Speech | 0.07 | 20.22 | 39.32 | 44.22 |
| RVC | 0.00 | 5.73 | 34.28 | 34.91 |
| SeedVC | 0.04 | 15.00 | 39.92 | 41.27 |
| OpenVoice | 0.01 | 5.89 | 33.10 | 32.99 |
| Chatterbox | 0.27 | 19.91 | 39.13 | 41.82 |
| CosyVoice | 3.83 | 29.71 | 41.79 | 43.31 |
| FreeVC | 12.73 | 37.54 | 46.40 | 50.03 |
| Diff-HierVC | 0.30 | 11.71 | 37.37 | 38.80 |
| Tacotron2 | 0.00 | 6.30 | 34.73 | 34.91 |
| SuperTonic | 0.16 | 18.05 | 38.87 | 41.27 |
| ElevenLabs | 0.45 | 24.02 | 41.96 | 45.65 |
| Typecast | 1.28 | 18.41 | 38.10 | 40.01 |
| **K (macro)** | 0.06 | 11.66 | 36.79 | 38.51 |
| **U (macro)** | 2.11 | 19.06 | 39.05 | 40.98 |

#### SSL-AASIST

Known: first six rows; unseen: next nine.

| Generator | Clean | Codec | RIR | Both |
|---|---:|---:|---:|---:|
| GPT-SoVITS | 0.55 | 3.83 | 17.74 | 21.16 |
| XTTS | 0.70 | 4.76 | 28.31 | 33.12 |
| Zonos | 2.72 | 7.66 | 27.68 | 31.59 |
| Fish-Speech | 2.00 | 8.28 | 19.43 | 24.65 |
| RVC | 2.98 | 10.35 | 30.12 | 36.49 |
| SeedVC | 3.06 | 8.68 | 28.75 | 34.98 |
| OpenVoice | 0.07 | 2.87 | 13.36 | 19.86 |
| Chatterbox | 6.11 | 13.96 | 26.86 | 30.37 |
| CosyVoice | 20.10 | 27.41 | 43.02 | 45.94 |
| FreeVC | 12.98 | 21.06 | 39.62 | 42.12 |
| Diff-HierVC | 1.08 | 7.29 | 28.73 | 35.27 |
| Tacotron2 | 9.80 | 16.48 | 45.32 | 46.99 |
| SuperTonic | 7.69 | 14.20 | 23.85 | 25.73 |
| ElevenLabs | 6.99 | 14.53 | 28.83 | 33.33 |
| Typecast | 9.78 | 15.38 | 29.67 | 33.61 |
| **K (macro)** | 2.00 | 7.26 | 25.34 | 30.33 |
| **U (macro)** | 8.29 | 14.80 | 31.03 | 34.80 |

#### SSL-AASIST (Table 5 run)

Known: first six rows; unseen: next nine.

| Generator | Clean | Codec | RIR | Both |
|---|---:|---:|---:|---:|
| GPT-SoVITS | 0.81 | 3.31 | 22.12 | 24.16 |
| XTTS | 0.71 | 3.60 | 30.44 | 35.04 |
| Zonos | 3.68 | 7.59 | 32.12 | 36.14 |
| Fish-Speech | 2.75 | 7.11 | 28.69 | 32.15 |
| RVC | 4.21 | 9.61 | 34.95 | 39.79 |
| SeedVC | 4.10 | 8.18 | 33.74 | 38.33 |
| OpenVoice | 0.13 | 1.99 | 22.13 | 25.42 |
| Chatterbox | 9.05 | 16.27 | 34.61 | 37.79 |
| CosyVoice | 23.22 | 30.30 | 43.48 | 46.48 |
| FreeVC | 14.19 | 21.07 | 41.70 | 43.36 |
| Diff-HierVC | 1.21 | 5.55 | 33.20 | 37.82 |
| Tacotron2 | 11.72 | 19.42 | 42.08 | 44.74 |
| SuperTonic | 11.40 | 17.33 | 31.23 | 31.73 |
| ElevenLabs | 9.13 | 15.21 | 36.15 | 39.58 |
| Typecast | 11.15 | 16.10 | 35.83 | 38.54 |
| **K (macro)** | 2.71 | 6.57 | 30.35 | 34.27 |
| **U (macro)** | 10.13 | 15.91 | 35.60 | 38.38 |

#### M0

Known: first six rows; unseen: next nine.

| Generator | Clean | Codec | RIR | Both |
|---|---:|---:|---:|---:|
| GPT-SoVITS | 15.31 | 26.35 | 38.75 | 43.27 |
| XTTS | 1.64 | 6.70 | 30.80 | 34.37 |
| Zonos | 28.69 | 34.07 | 46.97 | 49.59 |
| Fish-Speech | 25.58 | 34.20 | 46.21 | 50.17 |
| RVC | 17.01 | 24.07 | 42.25 | 44.53 |
| SeedVC | 9.06 | 15.30 | 35.60 | 37.63 |
| OpenVoice | 2.03 | 6.67 | 25.51 | 27.01 |
| Chatterbox | 25.26 | 33.11 | 43.70 | 47.04 |
| CosyVoice | 25.68 | 33.82 | 46.56 | 48.93 |
| FreeVC | 18.17 | 27.41 | 40.23 | 42.93 |
| Diff-HierVC | 7.22 | 13.11 | 39.64 | 41.66 |
| Tacotron2 | 16.05 | 27.03 | 39.85 | 42.44 |
| SuperTonic | 24.11 | 31.77 | 39.12 | 40.54 |
| ElevenLabs | 32.46 | 40.75 | 48.44 | 51.61 |
| Typecast | 29.00 | 34.82 | 45.83 | 47.05 |
| **K (macro)** | 16.22 | 23.45 | 40.10 | 43.26 |
| **U (macro)** | 20.00 | 27.61 | 40.99 | 43.25 |

#### M+M

Known: first six rows; unseen: next nine.

| Generator | Clean | Codec | RIR | Both |
|---|---:|---:|---:|---:|
| GPT-SoVITS | 14.62 | 24.97 | 38.20 | 41.93 |
| XTTS | 3.01 | 8.58 | 34.28 | 37.25 |
| Zonos | 29.60 | 33.68 | 48.68 | 50.01 |
| Fish-Speech | 20.45 | 28.46 | 42.15 | 45.44 |
| RVC | 14.23 | 20.39 | 39.61 | 41.78 |
| SeedVC | 7.52 | 13.13 | 32.85 | 35.39 |
| OpenVoice | 1.35 | 5.24 | 23.48 | 25.28 |
| Chatterbox | 23.77 | 31.51 | 42.17 | 45.14 |
| CosyVoice | 26.51 | 34.17 | 47.34 | 49.90 |
| FreeVC | 17.44 | 26.97 | 38.83 | 41.67 |
| Diff-HierVC | 10.06 | 14.45 | 38.85 | 39.75 |
| Tacotron2 | 25.31 | 35.20 | 47.08 | 49.31 |
| SuperTonic | 21.97 | 30.69 | 37.20 | 39.41 |
| ElevenLabs | 27.57 | 35.54 | 45.44 | 48.25 |
| Typecast | 26.98 | 32.77 | 44.46 | 45.38 |
| **K (macro)** | 14.90 | 21.54 | 39.29 | 41.97 |
| **U (macro)** | 20.11 | 27.39 | 40.54 | 42.68 |

#### M+K

Known: first six rows; unseen: next nine.

| Generator | Clean | Codec | RIR | Both |
|---|---:|---:|---:|---:|
| GPT-SoVITS | 5.17 | 14.87 | 34.41 | 38.33 |
| XTTS | 1.11 | 5.93 | 31.89 | 35.58 |
| Zonos | 18.61 | 24.63 | 44.95 | 47.42 |
| Fish-Speech | 13.58 | 23.01 | 41.02 | 44.64 |
| RVC | 12.54 | 19.89 | 40.46 | 42.89 |
| SeedVC | 7.33 | 13.72 | 35.90 | 37.80 |
| OpenVoice | 0.99 | 5.17 | 25.45 | 27.13 |
| Chatterbox | 17.58 | 26.00 | 41.24 | 44.08 |
| CosyVoice | 24.31 | 32.40 | 47.15 | 49.17 |
| FreeVC | 13.65 | 24.17 | 41.01 | 43.47 |
| Diff-HierVC | 5.90 | 11.67 | 40.07 | 41.79 |
| Tacotron2 | 15.82 | 26.34 | 43.09 | 44.75 |
| SuperTonic | 20.88 | 28.93 | 39.01 | 39.59 |
| ElevenLabs | 21.35 | 30.70 | 45.25 | 48.50 |
| Typecast | 23.16 | 29.88 | 43.68 | 44.85 |
| **K (macro)** | 9.72 | 17.01 | 38.11 | 41.11 |
| **U (macro)** | 15.96 | 23.92 | 40.66 | 42.59 |

#### M+M aug

Known: first six rows; unseen: next nine.

| Generator | Clean | Codec | RIR | Both |
|---|---:|---:|---:|---:|
| GPT-SoVITS | 12.66 | 22.56 | 38.41 | 42.60 |
| XTTS | 1.80 | 5.58 | 26.73 | 28.24 |
| Zonos | 28.83 | 30.80 | 43.11 | 43.44 |
| Fish-Speech | 22.59 | 27.34 | 39.29 | 41.65 |
| RVC | 14.86 | 19.56 | 36.43 | 37.60 |
| SeedVC | 8.15 | 12.48 | 29.31 | 30.72 |
| OpenVoice | 1.22 | 4.31 | 19.46 | 20.31 |
| Chatterbox | 28.09 | 32.89 | 41.69 | 44.24 |
| CosyVoice | 24.56 | 31.96 | 44.83 | 48.03 |
| FreeVC | 21.52 | 27.84 | 40.37 | 42.54 |
| Diff-HierVC | 8.77 | 12.60 | 35.45 | 35.57 |
| Tacotron2 | 21.04 | 33.20 | 50.96 | 54.60 |
| SuperTonic | 24.52 | 31.98 | 38.58 | 40.91 |
| ElevenLabs | 28.96 | 34.28 | 42.12 | 44.06 |
| Typecast | 28.26 | 32.16 | 41.52 | 42.20 |
| **K (macro)** | 14.82 | 19.72 | 35.55 | 37.38 |
| **U (macro)** | 20.77 | 26.80 | 39.44 | 41.38 |

#### M+K aug

Known: first six rows; unseen: next nine.

| Generator | Clean | Codec | RIR | Both |
|---|---:|---:|---:|---:|
| GPT-SoVITS | 5.36 | 13.73 | 35.10 | 37.97 |
| XTTS | 1.05 | 4.51 | 25.31 | 25.85 |
| Zonos | 22.23 | 24.37 | 40.44 | 40.44 |
| Fish-Speech | 15.88 | 21.94 | 38.42 | 40.19 |
| RVC | 13.40 | 18.36 | 36.99 | 38.37 |
| SeedVC | 7.77 | 12.03 | 31.46 | 32.58 |
| OpenVoice | 1.04 | 4.45 | 20.59 | 20.66 |
| Chatterbox | 21.63 | 27.35 | 40.46 | 41.90 |
| CosyVoice | 23.56 | 31.54 | 45.92 | 47.61 |
| FreeVC | 17.24 | 24.49 | 41.96 | 43.51 |
| Diff-HierVC | 6.91 | 10.54 | 35.35 | 35.34 |
| Tacotron2 | 17.02 | 28.04 | 51.12 | 53.28 |
| SuperTonic | 23.35 | 30.63 | 39.66 | 40.91 |
| ElevenLabs | 23.20 | 29.53 | 41.64 | 42.79 |
| Typecast | 25.41 | 29.36 | 40.74 | 40.92 |
| **K (macro)** | 10.95 | 15.82 | 34.62 | 35.90 |
| **U (macro)** | 17.71 | 23.99 | 39.71 | 40.77 |

</details>

**Observations.**
- On Clean, the three raw-waveform detectors have EERs below 1% for every known generator.
- Across the four Table 4 detectors, per-generator EERs range from 3 to 41% under Codec, 13 to 46% under RIR and 20 to 50% under Both.
- Across the four Table 4 detectors, the unseen FreeVC and CosyVoice rank among the four highest-EER generators in every condition (RawGAT-ST, FreeVC: 22.4% even on Clean). Other generators lead in some cells: Diff-HierVC for RawNet2 and Tacotron2 for SSL-AASIST under RIR and Both. OpenVoice is among the lowest-EER generators.
- U exceeds K for every detector and condition except M0 under Both (43.25 vs. 43.26).

## 2. Codec breakdown

Per-generator EER by codec under the *Codec* condition. Each cell scores one generator against the bona fide trials processed with the same codec; `pooled` scores all spoof trials of that codec.

Pooled EER by codec:

| Model | AAC | MP3 | Opus | Vorbis | AMR-WB | Speex | EnCodec | DAC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RawNet2 | 1.6 | 1.6 | 3.0 | 2.5 | 15.9 | 37.0 | 20.7 | 2.4 |
| RawGAT-ST | 5.1 | 4.7 | 7.1 | 4.4 | 9.0 | 21.0 | 16.0 | 6.4 |
| AASIST | 4.2 | 3.1 | 6.6 | 3.2 | 13.7 | 35.5 | 18.4 | 4.5 |
| SSL-AASIST | 8.0 | 6.8 | 8.8 | 7.0 | 10.0 | 12.2 | 30.1 | 8.2 |

<p align="center"><img src="../assets/attack_x_codec.png" width="100%" alt="Heat maps of per-generator EER by codec for the four Table 4 detectors"></p>

<details>
<summary>Per-generator tables (Codec condition)</summary>

#### RawNet2

| Generator | AAC | MP3 | Opus | Vorbis | AMR-WB | Speex | EnCodec | DAC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GPT-SoVITS | 0.1 | 0.1 | 0.3 | 0.1 | 9.2 | 39.5 | 19.4 | 0.2 |
| XTTS | 0.1 | 0.0 | 0.1 | 0.0 | 8.2 | 27.7 | 2.7 | 0.1 |
| Zonos | 0.5 | 0.1 | 1.2 | 0.5 | 11.2 | 33.5 | 16.9 | 1.3 |
| Fish-Speech | 0.7 | 0.6 | 0.7 | 1.3 | 13.1 | 38.9 | 33.2 | 1.3 |
| RVC | 0.1 | 0.1 | 0.3 | 0.3 | 8.8 | 34.6 | 14.2 | 0.0 |
| SeedVC | 0.5 | 0.7 | 1.2 | 0.5 | 16.0 | 24.5 | 12.2 | 0.7 |
| OpenVoice | 0.0 | 0.0 | 0.1 | 0.0 | 2.9 | 15.0 | 7.7 | 0.0 |
| Chatterbox | 2.6 | 2.4 | 2.5 | 4.1 | 16.5 | 50.8 | 29.1 | 3.3 |
| CosyVoice | 6.4 | 5.6 | 7.1 | 7.1 | 27.5 | 43.9 | 34.9 | 7.6 |
| FreeVC | 4.4 | 4.1 | 10.3 | 7.4 | 40.5 | 45.6 | 40.1 | 7.4 |
| Diff-HierVC | 2.8 | 2.4 | 5.1 | 4.4 | 24.9 | 26.4 | 6.4 | 4.1 |
| Tacotron2 | 0.1 | 0.0 | 0.1 | 0.0 | 15.0 | 50.5 | 11.2 | 0.1 |
| SuperTonic | 0.5 | 0.2 | 1.6 | 1.3 | 8.7 | 36.9 | 17.7 | 0.6 |
| ElevenLabs | 0.2 | 0.2 | 0.7 | 1.1 | 12.2 | 40.9 | 27.4 | 0.9 |
| Typecast | 0.7 | 0.2 | 2.2 | 0.8 | 14.4 | 44.8 | 27.5 | 1.8 |
| K-macro | 0.3 | 0.3 | 0.6 | 0.5 | 11.1 | 33.1 | 16.4 | 0.6 |
| U-macro | 2.0 | 1.7 | 3.3 | 2.9 | 18.1 | 39.4 | 22.4 | 2.9 |
| pooled | 1.6 | 1.6 | 3.0 | 2.5 | 15.9 | 37.0 | 20.7 | 2.4 |

#### RawGAT-ST

| Generator | AAC | MP3 | Opus | Vorbis | AMR-WB | Speex | EnCodec | DAC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GPT-SoVITS | 0.2 | 0.1 | 0.2 | 0.1 | 2.1 | 9.4 | 10.2 | 0.2 |
| XTTS | 0.0 | 0.0 | 0.1 | 0.0 | 1.9 | 2.1 | 2.7 | 1.2 |
| Zonos | 1.3 | 0.5 | 2.3 | 0.3 | 4.9 | 16.9 | 7.2 | 3.9 |
| Fish-Speech | 3.4 | 1.3 | 4.8 | 0.3 | 5.4 | 11.7 | 18.5 | 3.6 |
| RVC | 0.1 | 0.2 | 0.2 | 0.1 | 8.6 | 25.4 | 10.2 | 1.8 |
| SeedVC | 1.5 | 1.5 | 2.7 | 0.5 | 8.7 | 10.8 | 13.4 | 3.8 |
| OpenVoice | 0.0 | 0.1 | 0.2 | 0.0 | 2.1 | 4.5 | 2.8 | 2.3 |
| Chatterbox | 0.8 | 0.9 | 1.3 | 0.3 | 5.1 | 15.0 | 8.3 | 4.4 |
| CosyVoice | 10.1 | 8.8 | 14.6 | 4.0 | 13.0 | 23.8 | 27.4 | 13.5 |
| FreeVC | 20.8 | 20.4 | 34.5 | 22.8 | 27.5 | 53.7 | 51.2 | 22.3 |
| Diff-HierVC | 0.5 | 0.4 | 3.8 | 0.1 | 10.9 | 6.9 | 6.2 | 1.8 |
| Tacotron2 | 0.1 | 0.0 | 0.2 | 0.0 | 4.7 | 21.5 | 5.7 | 0.2 |
| SuperTonic | 2.8 | 1.4 | 3.6 | 1.4 | 10.6 | 43.1 | 15.5 | 2.8 |
| ElevenLabs | 4.7 | 3.6 | 4.2 | 1.8 | 7.9 | 16.7 | 20.8 | 7.0 |
| Typecast | 3.5 | 3.8 | 5.7 | 2.4 | 8.7 | 21.1 | 22.5 | 6.2 |
| K-macro | 1.1 | 0.6 | 1.8 | 0.2 | 5.3 | 12.7 | 10.4 | 2.4 |
| U-macro | 4.8 | 4.4 | 7.6 | 3.6 | 10.0 | 22.9 | 17.8 | 6.7 |
| pooled | 5.1 | 4.7 | 7.1 | 4.4 | 9.0 | 21.0 | 16.0 | 6.4 |

#### AASIST

| Generator | AAC | MP3 | Opus | Vorbis | AMR-WB | Speex | EnCodec | DAC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GPT-SoVITS | 0.0 | 0.1 | 0.2 | 0.1 | 6.8 | 38.6 | 13.8 | 0.3 |
| XTTS | 0.0 | 0.0 | 0.0 | 0.0 | 2.2 | 4.5 | 3.0 | 0.1 |
| Zonos | 1.3 | 0.6 | 2.3 | 0.2 | 10.0 | 35.1 | 10.1 | 2.0 |
| Fish-Speech | 3.5 | 1.6 | 6.6 | 0.2 | 14.2 | 40.4 | 29.0 | 1.7 |
| RVC | 0.0 | 0.0 | 0.0 | 0.0 | 5.5 | 16.0 | 6.7 | 0.1 |
| SeedVC | 2.1 | 1.1 | 1.8 | 0.2 | 9.3 | 20.1 | 14.5 | 1.1 |
| OpenVoice | 0.0 | 0.0 | 0.1 | 0.0 | 1.8 | 8.5 | 5.3 | 0.2 |
| Chatterbox | 2.8 | 2.3 | 4.0 | 0.7 | 11.7 | 44.3 | 20.7 | 3.0 |
| CosyVoice | 9.8 | 6.9 | 14.0 | 4.0 | 16.9 | 33.9 | 26.0 | 11.7 |
| FreeVC | 13.1 | 10.2 | 25.4 | 12.7 | 37.1 | 61.2 | 45.9 | 15.6 |
| Diff-HierVC | 0.1 | 0.2 | 1.7 | 0.0 | 9.6 | 4.6 | 8.6 | 0.7 |
| Tacotron2 | 0.0 | 0.0 | 0.0 | 0.0 | 7.2 | 35.1 | 3.0 | 0.5 |
| SuperTonic | 1.8 | 0.9 | 1.8 | 1.0 | 14.4 | 51.2 | 10.9 | 1.6 |
| ElevenLabs | 4.8 | 3.1 | 4.8 | 2.5 | 19.6 | 48.0 | 24.2 | 4.1 |
| Typecast | 3.4 | 2.7 | 5.5 | 2.5 | 14.0 | 33.8 | 24.8 | 4.7 |
| K-macro | 1.1 | 0.6 | 1.8 | 0.1 | 8.0 | 25.8 | 12.8 | 0.9 |
| U-macro | 4.0 | 2.9 | 6.4 | 2.6 | 14.7 | 35.6 | 18.8 | 4.7 |
| pooled | 4.2 | 3.1 | 6.6 | 3.2 | 13.7 | 35.5 | 18.4 | 4.5 |

#### SSL-AASIST

| Generator | AAC | MP3 | Opus | Vorbis | AMR-WB | Speex | EnCodec | DAC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GPT-SoVITS | 1.1 | 0.6 | 0.7 | 0.9 | 1.8 | 2.3 | 19.1 | 0.7 |
| XTTS | 1.1 | 0.9 | 1.0 | 0.7 | 2.7 | 5.0 | 23.1 | 1.1 |
| Zonos | 3.5 | 2.4 | 3.5 | 3.1 | 4.7 | 8.2 | 25.3 | 3.6 |
| Fish-Speech | 3.5 | 2.4 | 2.9 | 1.9 | 3.6 | 5.2 | 34.3 | 3.4 |
| RVC | 3.6 | 3.5 | 4.6 | 3.7 | 9.7 | 12.0 | 37.0 | 4.1 |
| SeedVC | 3.7 | 4.2 | 5.6 | 4.3 | 5.0 | 5.5 | 30.0 | 3.4 |
| OpenVoice | 0.1 | 0.1 | 0.1 | 0.0 | 0.7 | 2.3 | 18.0 | 0.0 |
| Chatterbox | 9.5 | 8.2 | 10.2 | 7.2 | 11.0 | 13.3 | 30.7 | 7.4 |
| CosyVoice | 22.5 | 22.5 | 25.2 | 24.1 | 25.4 | 26.5 | 41.5 | 22.5 |
| FreeVC | 15.5 | 14.3 | 17.2 | 14.2 | 16.6 | 16.5 | 39.7 | 14.6 |
| Diff-HierVC | 1.7 | 1.7 | 1.9 | 1.0 | 5.6 | 8.6 | 32.1 | 2.0 |
| Tacotron2 | 13.7 | 6.6 | 9.4 | 9.9 | 15.6 | 22.6 | 25.5 | 14.0 |
| SuperTonic | 10.4 | 9.4 | 9.8 | 9.3 | 11.2 | 15.4 | 28.8 | 9.5 |
| ElevenLabs | 8.7 | 8.2 | 10.2 | 7.1 | 12.0 | 14.5 | 37.2 | 9.1 |
| Typecast | 11.9 | 10.3 | 13.6 | 11.2 | 13.3 | 17.2 | 32.6 | 10.7 |
| K-macro | 2.8 | 2.3 | 3.1 | 2.4 | 4.6 | 6.4 | 28.1 | 2.7 |
| U-macro | 10.5 | 9.0 | 10.9 | 9.3 | 12.4 | 15.2 | 31.8 | 10.0 |
| pooled | 8.0 | 6.8 | 8.8 | 7.0 | 10.0 | 12.2 | 30.1 | 8.2 |

</details>

Trials per codec (identical for every detector):

| Trials | AAC | MP3 | Opus | Vorbis | AMR-WB | Speex | EnCodec | DAC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bona fide | 911 | 911 | 911 | 911 | 910 | 910 | 910 | 910 |
| Spoof per generator (min–max) | 378–889 | 378–888 | 378–889 | 378–888 | 378–888 | 378–888 | 361–888 | 377–888 |

**Observations.**
- For the raw-waveform detectors, pooled EER is highest for Speex (21.0–37.0%), EnCodec and AMR-WB.
- AAC, MP3, Opus, Vorbis and DAC stay at 1.6–8.8% pooled EER for all four detectors.
- SSL-AASIST differs: its highest codec EER is EnCodec (30.1%), while Speex gives 12.2%.
- A single codec-averaged EER would hide these differences.

## 3. RIR breakdown

Per-generator EER by RIR group under the *RIR* condition. *Sim.* = simulated evaluation RIRs; *Meas. A/B/C* = measured BUT ReverbDB RIRs in the wet ranges α = .15–.30 / .30–.45 / .45–.60 (A/B/C are wet ranges, not room identities or physical reverberation grades).

Pooled EER by RIR group:

| Model | Sim. | Meas. A | Meas. B | Meas. C |
|---|---:|---:|---:|---:|
| RawNet2 | 4.6 | 26.7 | 42.8 | 50.7 |
| RawGAT-ST | 6.1 | 31.2 | 43.6 | 50.6 |
| AASIST | 5.5 | 33.9 | 37.4 | 47.4 |
| SSL-AASIST | 17.7 | 29.9 | 34.9 | 48.4 |

<p align="center"><img src="../assets/attack_x_rir.png" width="80%" alt="Heat maps of per-generator EER by RIR group for the four Table 4 detectors"></p>

<details>
<summary>Per-generator tables (RIR condition)</summary>

#### RawNet2

| Generator | Sim. | Meas. A | Meas. B | Meas. C |
|---|---:|---:|---:|---:|
| GPT-SoVITS | 0.4 | 25.3 | 45.3 | 53.8 |
| XTTS | 2.4 | 21.1 | 39.8 | 57.3 |
| Zonos | 1.3 | 25.1 | 39.2 | 47.8 |
| Fish-Speech | 1.6 | 28.6 | 42.9 | 46.4 |
| RVC | 0.5 | 20.5 | 33.3 | 39.0 |
| SeedVC | 2.7 | 23.5 | 36.4 | 41.8 |
| OpenVoice | 0.7 | 15.7 | 27.4 | 40.8 |
| Chatterbox | 3.2 | 31.4 | 47.1 | 53.1 |
| CosyVoice | 7.4 | 33.4 | 50.8 | 60.1 |
| FreeVC | 7.8 | 37.2 | 56.0 | 56.3 |
| Diff-HierVC | 15.7 | 30.1 | 44.0 | 50.4 |
| Tacotron2 | 0.1 | 26.7 | 53.0 | 75.5 |
| SuperTonic | 1.2 | 28.7 | 46.3 | 53.9 |
| ElevenLabs | 1.0 | 26.0 | 41.8 | 46.8 |
| Typecast | 1.8 | 24.7 | 40.0 | 49.5 |
| K-macro | 1.5 | 24.0 | 39.5 | 47.7 |
| U-macro | 4.3 | 28.2 | 45.1 | 54.0 |
| pooled | 4.6 | 26.7 | 42.8 | 50.7 |

#### RawGAT-ST

| Generator | Sim. | Meas. A | Meas. B | Meas. C |
|---|---:|---:|---:|---:|
| GPT-SoVITS | 0.4 | 24.0 | 40.7 | 50.9 |
| XTTS | 0.9 | 18.3 | 28.6 | 39.3 |
| Zonos | 1.4 | 30.1 | 45.2 | 57.5 |
| Fish-Speech | 1.4 | 32.2 | 49.5 | 68.3 |
| RVC | 2.2 | 29.6 | 41.7 | 48.3 |
| SeedVC | 4.7 | 34.1 | 46.3 | 55.9 |
| OpenVoice | 1.0 | 19.0 | 23.5 | 27.8 |
| Chatterbox | 1.2 | 28.1 | 40.1 | 42.6 |
| CosyVoice | 7.0 | 39.5 | 46.1 | 48.3 |
| FreeVC | 30.1 | 52.4 | 56.2 | 54.0 |
| Diff-HierVC | 4.0 | 27.5 | 38.6 | 47.8 |
| Tacotron2 | 0.1 | 31.7 | 44.1 | 29.6 |
| SuperTonic | 1.2 | 35.2 | 47.2 | 52.2 |
| ElevenLabs | 5.9 | 34.8 | 50.8 | 67.9 |
| Typecast | 3.8 | 28.4 | 42.7 | 55.5 |
| K-macro | 1.8 | 28.0 | 42.0 | 53.4 |
| U-macro | 6.0 | 33.0 | 43.2 | 47.3 |
| pooled | 6.1 | 31.2 | 43.6 | 50.6 |

#### AASIST

| Generator | Sim. | Meas. A | Meas. B | Meas. C |
|---|---:|---:|---:|---:|
| GPT-SoVITS | 0.2 | 40.4 | 46.7 | 57.4 |
| XTTS | 0.2 | 20.1 | 27.1 | 45.3 |
| Zonos | 0.7 | 30.6 | 32.8 | 45.2 |
| Fish-Speech | 1.9 | 40.1 | 46.7 | 59.0 |
| RVC | 0.5 | 21.1 | 27.4 | 38.3 |
| SeedVC | 2.8 | 37.6 | 42.6 | 55.5 |
| OpenVoice | 0.4 | 17.3 | 22.4 | 38.2 |
| Chatterbox | 1.8 | 38.9 | 42.6 | 52.6 |
| CosyVoice | 6.5 | 41.7 | 41.4 | 45.2 |
| FreeVC | 26.2 | 52.4 | 53.3 | 49.8 |
| Diff-HierVC | 0.6 | 23.2 | 30.0 | 41.9 |
| Tacotron2 | 0.0 | 18.8 | 15.9 | 12.0 |
| SuperTonic | 0.6 | 39.8 | 43.8 | 50.1 |
| ElevenLabs | 5.3 | 40.9 | 47.7 | 58.2 |
| Typecast | 3.5 | 31.3 | 38.0 | 51.1 |
| K-macro | 1.1 | 31.6 | 37.2 | 50.1 |
| U-macro | 5.0 | 33.8 | 37.2 | 44.3 |
| pooled | 5.5 | 33.9 | 37.4 | 47.4 |

#### SSL-AASIST

| Generator | Sim. | Meas. A | Meas. B | Meas. C |
|---|---:|---:|---:|---:|
| GPT-SoVITS | 3.8 | 21.7 | 25.3 | 43.2 |
| XTTS | 9.8 | 26.3 | 38.4 | 67.7 |
| Zonos | 11.0 | 29.4 | 37.8 | 59.5 |
| Fish-Speech | 8.0 | 21.8 | 27.2 | 37.6 |
| RVC | 19.4 | 26.7 | 34.0 | 47.6 |
| SeedVC | 17.4 | 25.4 | 33.5 | 48.3 |
| OpenVoice | 3.7 | 9.3 | 13.7 | 38.3 |
| Chatterbox | 13.7 | 31.2 | 33.7 | 45.0 |
| CosyVoice | 35.0 | 44.1 | 44.4 | 56.5 |
| FreeVC | 31.9 | 42.4 | 44.3 | 50.7 |
| Diff-HierVC | 16.7 | 25.6 | 36.1 | 48.5 |
| Tacotron2 | 32.4 | 54.1 | 59.3 | 63.2 |
| SuperTonic | 12.8 | 28.6 | 29.0 | 40.0 |
| ElevenLabs | 17.4 | 31.2 | 34.3 | 44.2 |
| Typecast | 19.5 | 30.0 | 35.3 | 46.2 |
| K-macro | 11.6 | 25.2 | 32.7 | 50.7 |
| U-macro | 20.3 | 33.0 | 36.7 | 48.1 |
| pooled | 17.7 | 29.9 | 34.9 | 48.4 |

</details>

Trials per RIR group:

| Trials | Sim. | Meas. A | Meas. B | Meas. C |
|---|---:|---:|---:|---:|
| Bona fide | 3,642 | 1,093 | 1,092 | 1,457 |
| Spoof per generator (min–max) | 1,500–3,553 | 451–1,066 | 453–1,066 | 602–1,421 |

**Observations.**
- Simulated evaluation RIRs give 4.6–6.1% pooled EER for the raw-waveform detectors and 17.7% for SSL-AASIST.
- Measured RIRs give 26.7–33.9% pooled EER even in the lowest wet range (A) and 47.4–50.7% in C. Measured RIRs appear only in evaluation, and they also differ from the simulated RIRs in α range and filter characteristics, so the gap is not an effect of measurement alone.

## 4. Both condition (codec → RIR)

Pooled EER by codec:

| Model | AAC | MP3 | Opus | Vorbis | AMR-WB | Speex | EnCodec | DAC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RawNet2 | 29.3 | 30.0 | 29.2 | 30.7 | 34.3 | 42.5 | 37.4 | 28.7 |
| RawGAT-ST | 33.7 | 33.5 | 32.2 | 33.8 | 33.8 | 37.3 | 37.6 | 33.1 |
| AASIST | 38.0 | 37.4 | 37.4 | 38.2 | 41.9 | 44.5 | 38.7 | 37.1 |
| SSL-AASIST | 29.4 | 32.2 | 31.5 | 30.1 | 33.4 | 32.1 | 46.0 | 29.5 |

<details>
<summary>Per-generator tables (Both condition, by codec)</summary>

#### RawNet2

| Generator | AAC | MP3 | Opus | Vorbis | AMR-WB | Speex | EnCodec | DAC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GPT-SoVITS | 27.9 | 26.9 | 27.7 | 28.0 | 30.4 | 41.5 | 36.8 | 26.5 |
| XTTS | 29.6 | 30.7 | 29.6 | 30.9 | 33.1 | 47.2 | 33.2 | 29.2 |
| Zonos | 28.4 | 29.1 | 29.1 | 30.0 | 31.0 | 39.9 | 35.7 | 27.6 |
| Fish-Speech | 29.3 | 30.3 | 29.1 | 31.6 | 33.7 | 42.1 | 42.5 | 29.2 |
| RVC | 27.6 | 27.2 | 27.6 | 29.8 | 33.9 | 40.9 | 37.8 | 25.7 |
| SeedVC | 29.5 | 30.3 | 30.0 | 30.1 | 36.9 | 35.1 | 36.0 | 29.0 |
| OpenVoice | 25.1 | 25.2 | 25.1 | 24.8 | 23.8 | 28.6 | 36.6 | 23.5 |
| Chatterbox | 31.7 | 32.9 | 31.1 | 33.7 | 36.3 | 50.4 | 41.3 | 31.1 |
| CosyVoice | 33.8 | 34.4 | 33.4 | 34.4 | 41.0 | 50.1 | 41.8 | 33.1 |
| FreeVC | 34.1 | 34.2 | 35.9 | 35.2 | 43.2 | 44.9 | 44.2 | 34.2 |
| Diff-HierVC | 36.8 | 38.0 | 37.4 | 38.8 | 43.9 | 39.8 | 39.6 | 35.6 |
| Tacotron2 | 28.9 | 28.7 | 28.9 | 30.0 | 36.8 | 50.5 | 33.0 | 27.8 |
| SuperTonic | 29.3 | 28.9 | 28.5 | 30.3 | 29.5 | 41.9 | 36.3 | 26.8 |
| ElevenLabs | 28.4 | 28.8 | 28.8 | 30.1 | 33.1 | 43.3 | 41.0 | 27.8 |
| Typecast | 28.4 | 28.8 | 29.1 | 30.0 | 32.2 | 48.1 | 39.5 | 27.6 |
| K-macro | 28.7 | 29.1 | 28.9 | 30.1 | 33.2 | 41.1 | 37.0 | 27.9 |
| U-macro | 30.7 | 31.1 | 30.9 | 31.9 | 35.5 | 44.2 | 39.3 | 29.7 |
| pooled | 29.3 | 30.0 | 29.2 | 30.7 | 34.3 | 42.5 | 37.4 | 28.7 |

#### RawGAT-ST

| Generator | AAC | MP3 | Opus | Vorbis | AMR-WB | Speex | EnCodec | DAC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GPT-SoVITS | 25.5 | 24.5 | 24.7 | 24.3 | 23.8 | 28.7 | 34.7 | 23.5 |
| XTTS | 30.9 | 29.6 | 30.7 | 31.0 | 24.4 | 25.9 | 33.6 | 30.5 |
| Zonos | 33.3 | 32.8 | 32.2 | 33.2 | 32.3 | 38.0 | 35.6 | 32.8 |
| Fish-Speech | 35.2 | 34.0 | 33.7 | 34.4 | 31.2 | 35.0 | 39.8 | 34.7 |
| RVC | 33.7 | 34.0 | 32.6 | 35.0 | 43.1 | 45.3 | 41.0 | 33.6 |
| SeedVC | 38.9 | 38.2 | 37.4 | 39.4 | 40.7 | 37.8 | 43.5 | 39.5 |
| OpenVoice | 30.0 | 29.9 | 29.2 | 29.5 | 24.2 | 29.6 | 34.6 | 26.3 |
| Chatterbox | 31.7 | 30.2 | 30.3 | 30.8 | 28.2 | 32.4 | 35.2 | 30.5 |
| CosyVoice | 39.7 | 38.7 | 39.5 | 39.2 | 40.2 | 41.0 | 41.3 | 39.5 |
| FreeVC | 45.4 | 45.4 | 46.4 | 46.2 | 45.5 | 49.0 | 50.7 | 45.0 |
| Diff-HierVC | 38.0 | 38.2 | 41.0 | 37.4 | 36.8 | 35.3 | 45.7 | 37.5 |
| Tacotron2 | 32.1 | 29.4 | 30.8 | 31.5 | 35.6 | 40.4 | 33.6 | 28.5 |
| SuperTonic | 33.6 | 32.6 | 31.2 | 33.5 | 35.6 | 42.5 | 36.8 | 30.9 |
| ElevenLabs | 37.1 | 36.6 | 34.1 | 37.1 | 34.6 | 38.3 | 40.5 | 35.4 |
| Typecast | 32.4 | 31.3 | 30.6 | 32.5 | 32.2 | 37.8 | 40.0 | 31.0 |
| K-macro | 32.9 | 32.2 | 31.9 | 32.9 | 32.6 | 35.1 | 38.0 | 32.5 |
| U-macro | 35.6 | 34.7 | 34.8 | 35.3 | 34.8 | 38.5 | 39.8 | 33.8 |
| pooled | 33.7 | 33.5 | 32.2 | 33.8 | 33.8 | 37.3 | 37.6 | 33.1 |

#### AASIST

| Generator | AAC | MP3 | Opus | Vorbis | AMR-WB | Speex | EnCodec | DAC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GPT-SoVITS | 37.7 | 36.8 | 36.8 | 37.3 | 42.4 | 48.4 | 40.5 | 35.3 |
| XTTS | 33.1 | 33.0 | 33.9 | 33.5 | 30.3 | 33.4 | 31.4 | 31.9 |
| Zonos | 37.6 | 37.4 | 37.9 | 37.0 | 41.5 | 47.0 | 34.4 | 37.4 |
| Fish-Speech | 41.7 | 41.8 | 40.8 | 42.0 | 45.5 | 48.6 | 44.8 | 39.4 |
| RVC | 31.4 | 32.6 | 32.2 | 33.5 | 40.6 | 44.5 | 34.3 | 33.1 |
| SeedVC | 40.6 | 40.0 | 39.2 | 42.0 | 41.9 | 40.8 | 41.7 | 39.3 |
| OpenVoice | 31.8 | 32.8 | 33.0 | 32.5 | 34.2 | 37.9 | 33.9 | 30.9 |
| Chatterbox | 40.3 | 39.4 | 39.1 | 40.7 | 44.0 | 48.6 | 41.7 | 38.0 |
| CosyVoice | 42.6 | 42.9 | 42.1 | 42.6 | 44.2 | 45.7 | 40.2 | 41.1 |
| FreeVC | 47.4 | 46.3 | 49.9 | 46.3 | 49.1 | 53.0 | 51.4 | 44.9 |
| Diff-HierVC | 38.7 | 38.2 | 40.5 | 38.5 | 38.2 | 34.6 | 42.7 | 37.0 |
| Tacotron2 | 33.2 | 34.2 | 33.8 | 33.8 | 41.1 | 44.6 | 22.2 | 35.0 |
| SuperTonic | 39.6 | 38.5 | 37.4 | 40.9 | 45.0 | 50.0 | 36.3 | 37.7 |
| ElevenLabs | 42.2 | 42.9 | 40.9 | 42.6 | 48.3 | 52.5 | 44.3 | 39.2 |
| Typecast | 38.6 | 38.3 | 37.8 | 38.5 | 43.4 | 45.6 | 40.3 | 37.4 |
| K-macro | 37.0 | 36.9 | 36.8 | 37.5 | 40.4 | 43.8 | 37.8 | 36.0 |
| U-macro | 39.4 | 39.3 | 39.4 | 39.6 | 43.1 | 45.8 | 39.2 | 37.9 |
| pooled | 38.0 | 37.4 | 37.4 | 38.2 | 41.9 | 44.5 | 38.7 | 37.1 |

#### SSL-AASIST

| Generator | AAC | MP3 | Opus | Vorbis | AMR-WB | Speex | EnCodec | DAC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| GPT-SoVITS | 19.2 | 19.8 | 18.9 | 17.8 | 20.4 | 21.0 | 32.1 | 18.9 |
| XTTS | 29.4 | 32.8 | 30.5 | 30.6 | 33.3 | 33.3 | 42.6 | 29.3 |
| Zonos | 27.8 | 30.6 | 30.9 | 29.8 | 32.2 | 30.8 | 41.1 | 27.4 |
| Fish-Speech | 20.5 | 22.4 | 21.0 | 19.5 | 23.7 | 22.8 | 44.8 | 19.8 |
| RVC | 30.0 | 34.6 | 34.3 | 31.2 | 38.2 | 36.1 | 56.8 | 31.1 |
| SeedVC | 29.8 | 33.4 | 34.1 | 30.5 | 34.2 | 30.5 | 55.9 | 29.5 |
| OpenVoice | 14.4 | 15.9 | 17.2 | 13.8 | 17.7 | 16.8 | 46.1 | 13.5 |
| Chatterbox | 29.4 | 29.5 | 29.0 | 28.1 | 30.0 | 30.2 | 37.5 | 27.0 |
| CosyVoice | 41.5 | 46.8 | 45.2 | 43.9 | 49.4 | 46.3 | 49.6 | 42.2 |
| FreeVC | 37.7 | 42.5 | 40.8 | 38.7 | 42.2 | 40.9 | 49.8 | 40.7 |
| Diff-HierVC | 29.2 | 32.5 | 32.9 | 30.9 | 34.8 | 33.3 | 61.1 | 28.5 |
| Tacotron2 | 43.9 | 45.4 | 44.7 | 44.9 | 49.8 | 52.5 | 43.5 | 47.3 |
| SuperTonic | 23.5 | 24.4 | 22.3 | 24.5 | 24.7 | 25.7 | 35.9 | 23.5 |
| ElevenLabs | 28.7 | 33.2 | 32.7 | 30.3 | 34.6 | 29.0 | 46.6 | 28.5 |
| Typecast | 29.9 | 32.3 | 32.1 | 31.0 | 32.2 | 34.5 | 46.2 | 29.5 |
| K-macro | 26.1 | 28.9 | 28.3 | 26.6 | 30.3 | 29.1 | 45.6 | 26.0 |
| U-macro | 30.9 | 33.6 | 33.0 | 31.8 | 35.0 | 34.4 | 46.3 | 31.2 |
| pooled | 29.4 | 32.2 | 31.5 | 30.1 | 33.4 | 32.1 | 46.0 | 29.5 |

</details>

Pooled EER by RIR group:

| Model | Sim. | Meas. A | Meas. B | Meas. C |
|---|---:|---:|---:|---:|
| RawNet2 | 19.4 | 34.2 | 44.4 | 49.9 |
| RawGAT-ST | 17.9 | 33.8 | 44.7 | 51.4 |
| AASIST | 21.2 | 37.0 | 41.1 | 48.0 |
| SSL-AASIST | 24.8 | 33.5 | 38.6 | 47.8 |

<details>
<summary>Per-generator tables (Both condition, by RIR group)</summary>

#### RawNet2

| Generator | Sim. | Meas. A | Meas. B | Meas. C |
|---|---:|---:|---:|---:|
| GPT-SoVITS | 13.6 | 34.3 | 47.7 | 53.9 |
| XTTS | 19.4 | 27.1 | 42.2 | 56.2 |
| Zonos | 16.7 | 32.0 | 41.1 | 48.0 |
| Fish-Speech | 18.6 | 35.9 | 43.1 | 44.9 |
| RVC | 16.2 | 27.4 | 37.5 | 40.2 |
| SeedVC | 19.9 | 30.1 | 39.8 | 42.4 |
| OpenVoice | 15.2 | 21.1 | 30.1 | 41.1 |
| Chatterbox | 22.0 | 38.9 | 46.0 | 51.6 |
| CosyVoice | 26.8 | 41.5 | 52.6 | 58.5 |
| FreeVC | 27.5 | 45.8 | 56.0 | 53.0 |
| Diff-HierVC | 36.6 | 34.8 | 42.8 | 48.5 |
| Tacotron2 | 13.3 | 36.3 | 57.6 | 75.3 |
| SuperTonic | 15.7 | 36.2 | 48.4 | 53.4 |
| ElevenLabs | 16.5 | 34.4 | 43.9 | 45.4 |
| Typecast | 17.8 | 32.5 | 43.1 | 49.3 |
| K-macro | 17.4 | 31.2 | 41.9 | 47.6 |
| U-macro | 21.3 | 35.7 | 46.7 | 52.9 |
| pooled | 19.4 | 34.2 | 44.4 | 49.9 |

#### RawGAT-ST

| Generator | Sim. | Meas. A | Meas. B | Meas. C |
|---|---:|---:|---:|---:|
| GPT-SoVITS | 3.9 | 27.2 | 41.6 | 51.9 |
| XTTS | 6.4 | 20.9 | 29.8 | 40.1 |
| Zonos | 11.3 | 32.2 | 46.2 | 59.2 |
| Fish-Speech | 15.4 | 35.0 | 50.3 | 68.5 |
| RVC | 16.4 | 32.1 | 42.8 | 47.3 |
| SeedVC | 27.2 | 36.4 | 48.6 | 55.7 |
| OpenVoice | 6.0 | 22.1 | 28.4 | 31.6 |
| Chatterbox | 8.3 | 29.6 | 40.1 | 41.8 |
| CosyVoice | 29.2 | 41.7 | 47.9 | 47.7 |
| FreeVC | 41.4 | 54.4 | 56.1 | 52.6 |
| Diff-HierVC | 28.6 | 31.2 | 42.4 | 47.8 |
| Tacotron2 | 4.5 | 36.8 | 44.3 | 28.7 |
| SuperTonic | 10.0 | 40.3 | 49.2 | 54.2 |
| ElevenLabs | 19.9 | 37.0 | 52.1 | 69.4 |
| Typecast | 14.3 | 31.5 | 44.4 | 56.8 |
| K-macro | 13.4 | 30.6 | 43.2 | 53.8 |
| U-macro | 18.0 | 36.1 | 45.0 | 47.8 |
| pooled | 17.9 | 33.8 | 44.7 | 51.4 |

#### AASIST

| Generator | Sim. | Meas. A | Meas. B | Meas. C |
|---|---:|---:|---:|---:|
| GPT-SoVITS | 10.9 | 46.1 | 50.7 | 58.7 |
| XTTS | 8.2 | 24.6 | 31.1 | 46.7 |
| Zonos | 17.2 | 35.0 | 39.1 | 48.5 |
| Fish-Speech | 26.6 | 45.9 | 50.8 | 58.8 |
| RVC | 9.2 | 25.7 | 32.4 | 39.5 |
| SeedVC | 24.4 | 39.9 | 44.6 | 53.3 |
| OpenVoice | 8.0 | 23.3 | 28.1 | 40.1 |
| Chatterbox | 21.3 | 42.3 | 46.9 | 53.1 |
| CosyVoice | 30.7 | 42.3 | 44.6 | 44.7 |
| FreeVC | 41.5 | 53.0 | 53.7 | 48.4 |
| Diff-HierVC | 19.6 | 30.1 | 36.3 | 42.7 |
| Tacotron2 | 2.2 | 21.7 | 17.1 | 12.6 |
| SuperTonic | 14.2 | 44.0 | 46.8 | 49.8 |
| ElevenLabs | 27.9 | 44.6 | 51.2 | 59.0 |
| Typecast | 20.2 | 35.3 | 41.8 | 51.0 |
| K-macro | 16.1 | 36.2 | 41.5 | 50.9 |
| U-macro | 20.6 | 37.4 | 40.7 | 44.6 |
| pooled | 21.2 | 37.0 | 41.1 | 48.0 |

#### SSL-AASIST

| Generator | Sim. | Meas. A | Meas. B | Meas. C |
|---|---:|---:|---:|---:|
| GPT-SoVITS | 8.9 | 24.6 | 27.7 | 43.0 |
| XTTS | 19.3 | 31.5 | 41.2 | 64.4 |
| Zonos | 18.4 | 33.3 | 39.6 | 58.3 |
| Fish-Speech | 16.4 | 25.4 | 31.9 | 38.9 |
| RVC | 30.9 | 32.9 | 39.1 | 46.0 |
| SeedVC | 28.2 | 30.5 | 38.9 | 48.7 |
| OpenVoice | 12.9 | 15.8 | 20.0 | 39.8 |
| Chatterbox | 20.9 | 33.2 | 36.3 | 43.8 |
| CosyVoice | 40.5 | 44.6 | 49.4 | 55.2 |
| FreeVC | 35.6 | 43.4 | 47.3 | 50.1 |
| Diff-HierVC | 29.5 | 31.4 | 39.7 | 47.4 |
| Tacotron2 | 35.0 | 53.2 | 62.0 | 61.0 |
| SuperTonic | 16.9 | 29.3 | 30.7 | 40.3 |
| ElevenLabs | 25.0 | 35.5 | 36.4 | 44.5 |
| Typecast | 26.6 | 33.3 | 38.3 | 45.8 |
| K-macro | 20.4 | 29.7 | 36.4 | 49.9 |
| U-macro | 27.0 | 35.5 | 40.0 | 47.6 |
| pooled | 24.8 | 33.5 | 38.6 | 47.8 |

</details>

**Observations.** When codec and RIR are combined, Speex and EnCodec remain the codecs with the highest pooled EER for the raw-waveform detectors, and measured RIRs remain the RIR groups with the highest pooled EER.

## 5. Errors at a fixed threshold

For each detector, the threshold is the one at which its development-set FAR and FRR are equal (or closest), computed from development-set scores of the evaluated checkpoint (AASIST Clean: the SWA weights used for its Table 4 scores); no evaluation data is used. FRR is the bona fide rejection rate; FAR K/U are attack-macro false acceptance rates over the known/unseen generators.

| Model | Cond. | FRR | FAR K (macro) | FAR U (macro) |
|---|---:|---:|---:|---:|
| RawNet2 | Clean | 0.69 | 0.19 | 5.95 |
| RawNet2 | Codec | 30.37 | 0.66 | 6.01 |
| RawNet2 | RIR | 36.93 | 1.36 | 10.15 |
| RawNet2 | Both | 53.84 | 2.38 | 8.88 |
| RawGAT-ST | Clean | 0.19 | 0.02 | 12.89 |
| RawGAT-ST | Codec | 34.87 | 0.87 | 9.32 |
| RawGAT-ST | RIR | 40.76 | 3.65 | 12.65 |
| RawGAT-ST | Both | 58.39 | 3.36 | 8.65 |
| AASIST | Clean | 0.11 | 0.07 | 12.18 |
| AASIST | Codec | 39.20 | 0.72 | 6.88 |
| AASIST | RIR | 43.96 | 2.73 | 12.80 |
| AASIST | Both | 62.10 | 2.77 | 8.02 |
| SSL-AASIST | Clean | 2.65 | 1.82 | 19.69 |
| SSL-AASIST | Codec | 17.20 | 2.47 | 14.87 |
| SSL-AASIST | RIR | 34.02 | 17.56 | 29.94 |
| SSL-AASIST | Both | 43.89 | 19.63 | 27.41 |

<p align="center"><img src="../assets/fixed_threshold_errors.png" width="100%" alt="Bar charts of FRR and known/unseen FAR per condition at the development-set EER threshold"></p>

**Observations.**
- For the raw-waveform detectors, processing raises FRR far more than FAR (AASIST under Both: FRR 62.1% vs. known-attack FAR 2.8%). This suggests that these detectors treat codec/RIR artifacts as evidence of spoofing. These are rates; spoof trials outnumber bona fide trials 13 to 1.
- SSL-AASIST behaves differently: under RIR and Both its FAR also rises (K 17.6–19.6%, U 27.4–29.9%).
- The four conditions contain the same source utterances, so these changes are not due to differences in content.

#### Channel augmentation

Frozen SSL-AASIST trained on KDFC with codec/RIR augmentation of both classes, compared with the same setup without augmentation (paper Table 5 KDFC run). One seed; six conventional codecs and simulated training RIRs only.

| Train | Clean K | Clean U | Codec K | Codec U | RIR K | RIR U | Both K | Both U |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| KDFC (no augmentation, Table 5 run) | 2.71 | 10.13 | 6.57 | 15.91 | 30.35 | 35.60 | 34.27 | 38.38 |
| KDFC + codec/RIR augmentation | 2.37 | 11.51 | 4.24 | 15.43 | 22.25 | 33.05 | 22.70 | 33.25 |

- Augmentation lowers the known-generator EER under reverberation most: RIR-K 30.35 → 22.25 and Both-K 34.27 → 22.70.
- Unseen generators under RIR and Both stay at 33.05 and 33.25%.

## 6. Class ratio

| Model | Cond. | Pooled (1:13) | Pooled, spoofs subsampled to 1:1 (mean ± SD) | Pooled, attack-balanced | Attack-macro (15) |
|---|---:|---:|---:|---:|---:|
| RawNet2 | Clean | 1.55 | 1.55 ± 0.07 | 1.87 | 1.21 |
| RawNet2 | Codec | 17.16 | 17.15 ± 0.12 | 17.76 | 17.44 |
| RawNet2 | RIR | 29.86 | 29.86 ± 0.06 | 30.15 | 30.14 |
| RawNet2 | Both | 36.93 | 36.92 ± 0.12 | 37.23 | 37.25 |
| RawGAT-ST | Clean | 4.32 | 4.31 ± 0.15 | 4.28 | 1.82 |
| RawGAT-ST | Codec | 13.65 | 13.63 ± 0.23 | 14.20 | 12.89 |
| RawGAT-ST | RIR | 33.51 | 33.53 ± 0.08 | 33.63 | 34.07 |
| RawGAT-ST | Both | 34.86 | 34.86 ± 0.12 | 34.92 | 35.47 |
| AASIST | Clean | 2.54 | 2.55 ± 0.13 | 2.64 | 1.29 |
| AASIST | Codec | 17.67 | 17.64 ± 0.20 | 18.16 | 16.10 |
| AASIST | RIR | 37.45 | 37.45 ± 0.11 | 37.58 | 38.14 |
| AASIST | Both | 39.10 | 39.13 ± 0.16 | 39.24 | 39.99 |
| SSL-AASIST | Clean | 6.55 | 6.52 ± 0.16 | 7.24 | 5.77 |
| SSL-AASIST | Codec | 12.42 | 12.39 ± 0.16 | 13.09 | 11.78 |
| SSL-AASIST | RIR | 29.06 | 29.08 ± 0.21 | 29.62 | 28.75 |
| SSL-AASIST | Both | 33.33 | 33.33 ± 0.27 | 33.86 | 33.01 |

**Observations.** Subsampling spoofs to 1:1 (200 random draws) changes the mean pooled EER by at most 0.03 points (SD across draws ≤ 0.27). Pooled and attack-macro EER differ mainly because generators differ in difficulty and in score distribution, which pooling weights by trial count.

## 7. Statistical uncertainty

**Speaker-cluster bootstrap** (B = 2,000). The 28 evaluation speakers are resampled with replacement; every bona fide and spoof trial labeled with a drawn speaker enters the replicate. SuperTonic, ElevenLabs, Typecast and Tacotron2 do not imitate corpus speakers, so for them the label is not the voice. The intervals describe evaluation uncertainty for fixed trained models; they do not include training-seed variance. Paired differences use the same resampled speakers for both models. * = 95% CI excludes zero. p<sub>boot</sub> = 0 means that no replicate crossed zero in the 2,000 draws.

| Model | Clean K | Clean U | Codec K | Codec U | RIR K | RIR U | Both K | Both U |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RawNet2 | 0.27 [0.2, 0.3] | 1.84 [1.5, 2.2] | 14.84 [14.0, 15.6] | 19.17 [18.0, 20.1] | 28.97 [27.5, 30.3] | 30.91 [29.7, 32.0] | 35.97 [34.9, 37.1] | 38.11 [37.2, 39.1] |
| RawGAT-ST | 0.06 [0.0, 0.1] | 2.99 [2.2, 3.7] | 8.31 [7.2, 9.4] | 15.95 [15.0, 16.9] | 32.66 [31.2, 34.0] | 35.00 [33.7, 36.2] | 34.12 [32.9, 35.2] | 36.38 [35.4, 37.3] |
| AASIST | 0.06 [0.0, 0.1] | 2.11 [1.6, 2.6] | 11.66 [10.7, 12.6] | 19.06 [18.2, 19.9] | 36.79 [35.7, 37.9] | 39.05 [38.0, 40.0] | 38.51 [37.5, 39.6] | 40.98 [40.1, 42.0] |
| SSL-AASIST | 2.00 [1.3, 2.8] | 8.29 [6.7, 9.9] | 7.26 [6.3, 8.3] | 14.80 [13.3, 16.3] | 25.34 [24.1, 26.7] | 31.03 [29.8, 32.2] | 30.33 [28.7, 32.0] | 34.80 [33.2, 36.6] |
| SSL-AASIST (Table 5 run) | 2.71 [1.9, 3.4] | 10.13 [8.5, 11.6] | 6.57 [5.6, 7.5] | 15.91 [14.4, 17.4] | 30.35 [29.4, 31.4] | 35.60 [34.5, 36.6] | 34.27 [32.8, 35.9] | 38.38 [36.9, 40.1] |
| M0 | 16.22 [14.1, 18.4] | 20.00 [17.3, 22.7] | 23.45 [21.6, 25.3] | 27.61 [25.2, 30.1] | 40.10 [38.4, 41.9] | 40.99 [38.9, 43.1] | 43.26 [41.7, 44.7] | 43.25 [41.2, 45.4] |
| M+M | 14.90 [13.0, 16.7] | 20.11 [17.9, 22.3] | 21.54 [19.9, 23.2] | 27.39 [25.4, 29.3] | 39.29 [37.6, 40.9] | 40.54 [38.6, 42.4] | 41.97 [40.6, 43.3] | 42.68 [41.0, 44.4] |
| M+K | 9.72 [8.3, 11.1] | 15.96 [14.2, 17.7] | 17.01 [15.7, 18.4] | 23.92 [22.1, 25.7] | 38.11 [36.8, 39.4] | 40.66 [38.9, 42.3] | 41.11 [39.7, 42.5] | 42.59 [40.9, 44.3] |
| M+M aug | 14.82 [13.3, 16.0] | 20.77 [18.8, 22.6] | 19.72 [18.5, 20.9] | 26.80 [25.0, 28.5] | 35.55 [34.6, 36.5] | 39.44 [38.1, 40.7] | 37.38 [36.5, 38.2] | 41.38 [40.1, 42.6] |
| M+K aug | 10.95 [9.8, 12.0] | 17.71 [16.0, 19.1] | 15.82 [14.7, 17.0] | 23.99 [22.4, 25.5] | 34.62 [33.7, 35.5] | 39.71 [38.5, 40.8] | 35.90 [35.0, 36.8] | 40.77 [39.6, 42.0] |

#### Equal-budget adaptation: M+K − M+M (paper Table 6)

Negative values favour M+K. Each difference compares M+K with M+M trained with the same augmentation setting.

| Condition | ΔK | ΔU | ΔK (aug.) | ΔU (aug.) |
|---|---:|---:|---:|---:|
| Clean | −5.18 [−6.05, −4.36]* | −4.15 [−5.29, −3.15]* | −3.87 [−4.48, −3.30]* | −3.06 [−4.00, −2.28]* |
| Codec | −4.53 [−5.02, −3.89]* | −3.48 [−4.29, −2.61]* | −3.90 [−4.34, −3.41]* | −2.81 [−3.55, −2.03]* |
| RIR | −1.19 [−1.79, −0.56]* | +0.12 [−0.46, +0.79] | −0.93 [−1.43, −0.38]* | +0.27 [−0.36, +0.87] |
| Both | −0.86 [−1.38, −0.37]* | −0.08 [−0.56, +0.49] | −1.47 [−1.83, −1.07]* | −0.62 [−1.20, −0.06]* |

<details>
<summary>Other paired differences</summary>

| Difference (points) | Clean K | Clean U | Codec K | Codec U | RIR K | RIR U | Both K | Both U |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M+K aug − M+K | +1.23 [+0.54, +1.96]* | +1.75 [+0.68, +2.83]* | −1.18 [−2.01, −0.40]* | +0.07 [−0.90, +1.05] | −3.48 [−4.42, −2.49]* | −0.95 [−1.83, −0.01]* | −5.21 [−6.11, −4.35]* | −1.82 [−2.61, −1.01]* |
| M+M aug − M+M | −0.09 [−1.00, +0.79] | +0.67 [−0.35, +1.74] | −1.81 [−2.50, −1.13]* | −0.59 [−1.36, +0.25] | −3.75 [−4.90, −2.63]* | −1.10 [−2.16, +0.02] | −4.59 [−5.45, −3.84]* | −1.29 [−2.10, −0.43]* |
| SSL-AASIST − AASIST | +1.95 [+1.21, +2.70]* | +6.17 [+4.70, +7.59]* | −4.40 [−5.70, −3.07]* | −4.26 [−5.71, −2.89]* | −11.45 [−13.30, −9.58]* | −8.02 [−9.67, −6.28]* | −8.18 [−10.40, −5.83]* | −6.17 [−8.35, −3.80]* |
| SSL-AASIST − RawGAT-ST | +1.94 [+1.21, +2.71]* | +5.30 [+3.96, +6.51]* | −1.05 [−2.33, +0.20] | −1.15 [−2.61, +0.21] | −7.33 [−9.67, −4.81]* | −3.97 [−5.87, −1.99]* | −3.79 [−6.16, −1.28]* | −1.58 [−3.64, +0.51] |
| SSL-AASIST − RawNet2 | +1.73 [+0.99, +2.51]* | +6.45 [+4.96, +7.93]* | −7.58 [−8.60, −6.48]* | −4.37 [−5.88, −2.91]* | −3.64 [−5.91, −1.18]* | +0.12 [−1.77, +2.09] | −5.64 [−8.06, −3.23]* | −3.31 [−5.51, −1.10]* |

</details>

<p align="center"><img src="../assets/adaptation_bootstrap_ci.png" width="80%" alt="M+K minus M+M EER differences with 95% CIs for each condition, with and without augmentation"></p>

#### Equal-budget adaptation over three training seeds (mean ± SD, attack-macro EER %)

| Model | Clean K | Clean U | Codec K | Codec U | RIR K | RIR U | Both K | Both U |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M+M | 14.86 ± 0.06 | 20.06 ± 0.05 | 21.45 ± 0.11 | 27.33 ± 0.06 | 39.17 ± 0.21 | 40.46 ± 0.10 | 41.85 ± 0.18 | 42.61 ± 0.08 |
| M+K | 9.77 ± 0.04 | 15.99 ± 0.04 | 17.11 ± 0.09 | 23.96 ± 0.04 | 38.14 ± 0.08 | 40.71 ± 0.09 | 41.17 ± 0.13 | 42.60 ± 0.10 |
| M+M aug | 14.96 ± 0.12 | 20.90 ± 0.15 | 19.96 ± 0.21 | 27.03 ± 0.21 | 35.66 ± 0.13 | 39.55 ± 0.09 | 37.54 ± 0.16 | 41.46 ± 0.07 |
| M+K aug | 11.02 ± 0.06 | 17.64 ± 0.11 | 15.94 ± 0.10 | 24.01 ± 0.03 | 34.67 ± 0.07 | 39.72 ± 0.08 | 36.01 ± 0.10 | 40.85 ± 0.07 |

**Observations.**
- M+K − M+M excludes zero in all eight Clean/Codec × K/U comparisons, with and without augmentation (Clean-K without augmentation: −5.18 [−6.05, −4.36]).
- For unseen generators, both RIR intervals include zero. Under Both, only the augmented comparison excludes zero (−0.62 points, 95% CI [−1.20, −0.06]). The paper does not claim an adaptation benefit for RIR-U or Both-U.
- The SSL-AASIST rows of paper Tables 4 and 5 come from separate training runs (Clean-K 2.00 and 2.71).
- **Training seeds.** The equal-budget adaptation was repeated with seeds 1235 and 1236 (the paper uses 1234), starting from the same M0. The seed SD is at most 0.21 points, and M+K is better than M+M in every seed on Clean and Codec (K and U), with and without augmentation. Per-seed values: [`results/seed_sweep.md`](../results/seed_sweep.md).

## 8. Silence

Detectors retrained **and** evaluated on silence-trimmed audio (−45 dBFS, 10-ms blocks), compared with the original Table 4 models. Both versions are scored on the 101,876 trials common to the trimmed and untrimmed score files, so the *original* rows can differ from Table 4 by 0.01.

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

Leading-silence-only detector, using the leading-silence feature of Müller et al. (librosa trim, `top_db=40`):

| Training/eval data | Classifier | Pooled EER |
|---|---:|---:|
| KDFC | FCNN (paper; mean of 4 runs) | 26.92 |
| KDFC | GBDT | 26.84 |
| KDFC | kNN (k = 50) | 45.68 |
| ASVspoof 2019 LA | FCNN (paper; mean of 4 runs) | 16.23 |
| ASVspoof 2019 LA | GBDT | 16.23 |
| ASVspoof 2019 LA | kNN (k = 50) | 54.16 |

**Observations.**
- After trimming, Clean-K EER is 0.3–1.7% for the raw-waveform detectors and 5.29% for SSL-AASIST (from 2.00%).
- Clean-U rises by 0.8–8.0 points (e.g., SSL-AASIST 8.29 → 11.67%). Silence is a partial cue, mainly for unseen generators; substantial discriminative information remains after trimming.
- Under processing the effect depends on the detector: RawNet2 changes little (Both-K 35.97 → 33.80), RawGAT-ST degrades mainly under Codec (Codec-U 15.95 → 26.39), and SSL-AASIST rises in every condition.
- [`data_prep/build_silence_trim.py`](../data_prep/build_silence_trim.py) builds the silence-trimmed variant of the dataset.

## 9. Signal statistics and perceptual quality

Signal statistics of the Clean evaluation set (median [IQR]). Bandwidth is the highest frequency within 50 dB of the spectral peak (Welch PSD). Leading silence is the duration before the first 10-ms block above −45 dBFS. These are descriptive statistics.

| Class | Duration (s) | LUFS | RMS (dBFS) | Peak (dBFS) | Bandwidth (kHz) | Lead. sil. (s) |
|---|---:|---:|---:|---:|---:|---:|
| Bona fide | 3.28 [3.12, 3.57] | -24.00 [-25.61, -22.47] | -23.98 [-25.67, -22.49] | -7.83 [-9.34, -6.31] | 7.88 [7.58, 7.98] | 0.35 [0.34, 0.36] |
| GPT-SoVITS | 3.18 [2.82, 3.58] | -28.30 [-30.03, -26.44] | -28.22 [-29.91, -26.40] | -12.97 [-14.70, -11.15] | 7.55 [7.11, 7.80] | 0.14 [0.11, 0.16] |
| XTTS | 5.98 [5.43, 6.82] | -15.23 [-16.02, -14.37] | -15.45 [-16.32, -14.58] | -0.01 [-0.05, -0.00] | 7.61 [6.81, 7.92] | 0.00 [0.00, 0.00] |
| Zonos | 3.59 [3.20, 4.03] | -22.25 [-24.77, -19.90] | -22.25 [-24.78, -19.87] | -5.62 [-8.15, -3.35] | 7.98 [7.92, 8.00] | 0.05 [0.00, 0.10] |
| Fish-Speech | 2.69 [2.37, 3.07] | -23.40 [-25.34, -21.67] | -23.03 [-24.93, -21.30] | -7.63 [-9.41, -5.80] | 7.75 [7.45, 7.98] | 0.13 [0.11, 0.16] |
| RVC | 3.26 [3.10, 3.54] | -20.02 [-21.27, -18.81] | -20.07 [-21.39, -18.80] | -4.47 [-5.55, -3.56] | 7.95 [7.66, 7.98] | 0.35 [0.33, 0.35] |
| SeedVC | 3.27 [3.11, 3.55] | -18.68 [-20.16, -16.96] | -18.63 [-20.27, -17.08] | -2.03 [-3.64, -0.50] | 8.00 [7.95, 8.00] | 0.33 [0.31, 0.34] |
| OpenVoice | 3.84 [3.56, 4.19] | -17.91 [-18.89, -16.64] | -18.30 [-19.25, -17.07] | -3.16 [-4.50, -1.69] | 7.97 [7.84, 7.98] | 0.11 [0.11, 0.12] |
| Chatterbox | 3.08 [2.68, 3.80] | -24.32 [-25.90, -22.62] | -24.66 [-26.41, -22.98] | -7.75 [-9.51, -6.14] | 7.67 [7.19, 7.92] | 0.10 [0.09, 0.12] |
| CosyVoice | 3.88 [3.24, 4.80] | -22.85 [-24.44, -21.25] | -23.23 [-24.93, -21.62] | -6.62 [-8.25, -4.86] | 7.96 [7.64, 8.00] | 0.43 [0.25, 0.68] |
| FreeVC | 3.26 [3.10, 3.54] | -25.16 [-26.57, -23.90] | -25.26 [-26.70, -24.00] | -8.67 [-10.17, -7.21] | 7.55 [7.44, 7.62] | 0.35 [0.33, 0.35] |
| Diff-HierVC | 3.36 [3.20, 3.60] | -16.17 [-17.12, -15.27] | -16.27 [-17.25, -15.33] | -0.01 [-0.01, -0.01] | 8.00 [7.98, 8.00] | 0.31 [0.18, 0.34] |
| Tacotron2 | 5.21 [4.56, 8.31] | -24.59 [-25.33, -23.87] | -26.63 [-27.63, -25.69] | -7.45 [-8.59, -6.24] | 7.58 [7.42, 7.73] | 1.34 [1.01, 1.65] |
| SuperTonic | 3.31 [3.01, 3.67] | -27.76 [-28.64, -26.46] | -27.72 [-28.60, -26.59] | -12.38 [-13.55, -9.47] | 8.00 [7.88, 8.00] | 0.27 [0.24, 0.32] |
| ElevenLabs | 2.79 [2.41, 3.11] | -23.70 [-25.55, -21.84] | -23.32 [-25.20, -21.38] | -7.33 [-9.24, -5.51] | 7.89 [7.64, 7.98] | 0.12 [0.05, 0.16] |
| Typecast | 3.15 [2.75, 3.65] | -22.88 [-24.44, -21.09] | -23.10 [-24.66, -21.29] | -6.78 [-8.44, -5.14] | 8.00 [7.98, 8.00] | 0.18 [0.11, 0.22] |

Per-class distributions for the training and evaluation sets: [`results/signal_stats_by_class.csv`](../results/signal_stats_by_class.csv).

**[UTMOSv2](https://github.com/sarulab-speech/UTMOSv2)** (Baba et al., IEEE SLT 2024, [arXiv:2409.09305](https://arxiv.org/abs/2409.09305)), an automatic MOS predictor, on 300 utterances per class from the Clean evaluation set. UTMOSv2 is trained on English/Japanese ratings, so values on Korean speech are a relative measure only.

| Class | Group | n | Mean MOS | Median [IQR] |
|---|---:|---:|---:|---:|
| Bona fide | – | 300 | 2.99 | 3.04 [2.77, 3.23] |
| GPT-SoVITS | K | 300 | 2.59 | 2.57 [2.34, 2.88] |
| XTTS | K | 300 | 2.51 | 2.50 [2.27, 2.78] |
| Zonos | K | 300 | 2.82 | 2.85 [2.57, 3.08] |
| Fish-Speech | K | 300 | 3.02 | 3.04 [2.82, 3.22] |
| RVC | K | 300 | 2.90 | 2.93 [2.68, 3.14] |
| SeedVC | K | 300 | 2.90 | 2.92 [2.69, 3.12] |
| OpenVoice | U | 300 | 2.80 | 2.79 [2.59, 3.02] |
| Chatterbox | U | 300 | 2.96 | 2.98 [2.77, 3.19] |
| CosyVoice | U | 300 | 2.95 | 3.01 [2.75, 3.22] |
| FreeVC | U | 300 | 2.68 | 2.70 [2.47, 2.89] |
| Diff-HierVC | U | 300 | 2.88 | 2.91 [2.68, 3.11] |
| Tacotron2 | U | 300 | 2.45 | 2.45 [2.12, 2.75] |
| SuperTonic | U | 300 | 3.12 | 3.13 [2.93, 3.33] |
| ElevenLabs | U | 300 | 2.79 | 2.83 [2.60, 3.02] |
| Typecast | U | 300 | 2.93 | 2.94 [2.73, 3.15] |

**Observations.**
- Mean predicted MOS ranged from 2.68 to 3.12 for 12 of 15 generators (bona fide: 2.99); the others are GPT-SoVITS (2.59), XTTS (2.51), Tacotron2 (2.45).
- Across the 15 generators, mean MOS shows no clear association with Clean EER averaged over the four Table 4 detectors (Spearman ρ = 0.14, p = 0.63); for the individual detectors ρ ranges from 0.21 to 0.50 ([`results/utmos_correlation.json`](../results/utmos_correlation.json)).
- Duration, level and bandwidth vary by generator, as expected from their native output formats; for example, XTTS outputs are longer and peak-normalized. Neither class was level-normalized or trimmed, so each generator's native output is preserved. Bandwidth is close to the 8 kHz Nyquist limit for all classes.

**Loudness-normalized evaluation.** All evaluation audio (both classes) was normalized to a target of −26 LUFS (ITU-R BS.1770; 7 files were peak-limited to −1 dBFS and did not reach the target) and scored with the unchanged Table 4 checkpoints:

| Model | Clean K / U (original) | Clean K / U (−26 LUFS) |
|---|---:|---:|
| RawNet2 | 0.27 / 1.84 | 0.83 / 3.55 |
| RawGAT-ST | 0.06 / 2.99 | 0.53 / 2.96 |
| AASIST | 0.06 / 2.11 | 0.23 / 1.35 |
| SSL-AASIST | 2.00 / 8.29 | 4.08 / 8.49 |

Normalizing the level at test time changes Clean EER by at most 2.1 points; the largest change is SSL-AASIST Clean-K (2.00 → 4.08%).

## 10. Cross-dataset evaluation on SpeechFake-KO

Cross-dataset evaluation (no SpeechFake data in training) on the Korean subset of [SpeechFake](https://github.com/YMLLG/SpeechFake) (Huang et al., ACL 2025), called SpeechFake-KO here: Common Voice (CV) bona fide speech and 5 generators (CosyVoice, EdgeTTS, MeloTTS, OpenVoice, SeedVC; 15,000 trials). SeedVC is a known KDFC generator, and CosyVoice and OpenVoice are unseen KDFC generators, so SpeechFake-KO is an independent corpus but not entirely new in generator family. To see which class drives the errors, one class at a time is replaced by the corresponding KDFC Clean evaluation class. All detectors use the same frozen SSL-AASIST.

<p align="center"><img src="../assets/speechfake_decomposition.png" width="90%" alt="Pooled EER on SpeechFake-KO and on the two class-substituted combinations for each detector"></p>

| Train | SpeechFake-KO EER (CV bona fide vs. SF spoof) | EER, KDFC bona fide vs. SF spoof | EER, CV bona fide vs. KDFC spoof | CV bona fide rejected at the KDFC Clean EER threshold (FRR, %) |
|---|---:|---:|---:|---:|
| KDFC only | 25.57 | 1.69 | 40.47 | 89.1 |
| ASVspoof 2019 LA only | 70.09 | 31.49 | 68.87 | 89.3 |
| ASVspoof 5 only | 31.24 | 20.02 | 41.53 | 61.7 |
| MLAAD subset (M0) | 54.77 | 12.56 | 67.56 | 94.9 |
| M+M | 45.20 | 12.64 | 58.40 | 89.6 |
| M+K | 52.69 | 9.78 | 62.42 | 93.8 |
| M+M aug | 42.99 | 12.46 | 55.68 | 86.8 |
| M+K aug | 41.43 | 11.03 | 51.84 | 85.5 |

**Observations.**
- **Single-source training.** The KDFC-only detector has the lowest SpeechFake-KO EER among the single-source detectors (25.6%; ASVspoof 5 31.2%, MLAAD subset 54.8%, ASVspoof 2019 LA 70.1%). This is one external corpus and does not establish general cross-corpus superiority (paper Sec. 4).
- **Spoof class.** Against KDFC bona fide speech, SpeechFake-KO spoofs give 1.7–12.6% EER for the KDFC- and MLAAD-based detectors.
- **Bona fide class.** Replacing CV bona fide speech with KDFC bona fide speech reduces the KDFC-only detector's EER from 25.6% to 1.7%. At each detector's KDFC Clean EER threshold, 62–95% of CV bona fide speech is rejected, including by M0, which never saw KDFC (94.9%). CV bona fide speech is therefore the main source of the remaining errors for all training sources. The EER columns and the FRR column are different metrics and do not add up.
- **Equal-budget adaptation.** Without augmentation, M+K had a higher SpeechFake-KO EER than M+M (52.7% vs. 45.2%) and rejected more CV bona fide speech at the respective KDFC thresholds (93.8% vs. 89.6%), while its EER against KDFC bona fide speech was lower (9.8% vs. 12.6%). With matched channel augmentation, M+K had the lower SpeechFake-KO EER (41.4% vs. 43.0%). The paper states the single bona fide corpus as a limitation (Sec. 4).
