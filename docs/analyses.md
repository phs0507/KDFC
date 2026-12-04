# KDFC detailed analyses

This page collects the supplementary analyses prepared during the ICASSP 2027 review, each followed by a short summary.
Unless stated otherwise, every table is recomputed from score files on the **101,897-trial common cohort**
(7,284 bona fide) that exists in all four processing conditions. EERs are in %. *K* and *U* are equal-weight means of
attack-specific EERs over the 6 known and 9 unseen generators; each attack is scored against all bona fide trials.
K/U refer to exposure in KDFC training, not to generators that are unseen by every training source.
Differences are in percentage points ("points"). Values recomputed here can differ from the paper tables by 0.01 because of
rounding. Scripts are in [`analysis/`](../analysis/) and machine-readable results in [`results/`](../results/).

| Section | Question addressed |
|---|---|
| [1. Per-generator breakdown](#1-per-generator-breakdown) | Is degradation widespread or concentrated in particular generators? |
| [2. Codec breakdown](#2-codec-breakdown) | ... in particular codecs? |
| [3. RIR breakdown](#3-rir-breakdown) | ... in particular room responses? |
| [4. Both condition](#4-both-condition-codec--rir) | Do the same factors dominate when codec and RIR are combined? |
| [5. Errors at a fixed threshold](#5-errors-at-a-fixed-operating-point) | Which error type causes the degradation, and does standard augmentation remove it? |
| [6. Class ratio](#6-class-ratio) | Does the 1:13 bona fide:spoof ratio bias the EERs? |
| [7. Statistical uncertainty](#7-statistical-uncertainty) | Are the reported differences reliable once speaker dependence is accounted for? |
| [8. Silence](#8-silence) | Do detectors depend on leading/trailing silence? |
| [9. Duration, loudness, bandwidth and perceptual quality](#9-duration-loudness-bandwidth-and-perceptual-quality) | How do generators differ from bona fide speech in signal statistics and quality? |
| [10. Independent Korean corpus (SpeechFake-KO)](#10-independent-korean-corpus-speechfake-ko) | Does KDFC training transfer beyond its single bona fide corpus? |

---

## 1. Per-generator breakdown

| Model | Cond. | GPT-SoVITS | XTTS | Zonos | Fish-Speech | RVC | SeedVC | OpenVoice | Chatterbox | CosyVoice | FreeVC | Diff-HierVC | Tacotron2 | SuperTonic | ElevenLabs | Typecast | K | U |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| RawNet2 | Clean | 0.15 | 0.03 | 0.51 | 0.62 | 0.03 | 0.30 | 0.00 | 2.56 | 5.89 | 4.44 | 2.18 | 0.03 | 0.51 | 0.40 | 0.52 | 0.27 | 1.84 |
| RawNet2 | Codec | 14.55 | 12.55 | 15.80 | 18.00 | 13.98 | 14.17 | 11.21 | 23.32 | 26.57 | 26.29 | 20.72 | 15.95 | 16.38 | 15.81 | 16.30 | 14.84 | 19.17 |
| RawNet2 | RIR | 27.94 | 30.55 | 28.72 | 30.39 | 27.01 | 29.23 | 24.06 | 32.74 | 34.42 | 34.35 | 36.63 | 29.20 | 29.19 | 29.01 | 28.61 | 28.97 | 30.91 |
| RawNet2 | Both | 34.32 | 37.27 | 35.34 | 37.91 | 34.36 | 36.60 | 29.56 | 40.65 | 42.52 | 42.60 | 43.24 | 37.22 | 35.28 | 36.05 | 35.86 | 35.97 | 38.11 |
| RawGAT-ST | Clean | 0.03 | 0.00 | 0.16 | 0.04 | 0.07 | 0.04 | 0.00 | 0.11 | 1.17 | 22.39 | 0.07 | 0.00 | 0.70 | 1.45 | 1.06 | 0.06 | 2.99 |
| RawGAT-ST | Codec | 4.57 | 3.24 | 9.20 | 13.04 | 7.39 | 12.43 | 4.49 | 8.95 | 27.35 | 41.46 | 9.79 | 5.58 | 15.32 | 17.00 | 13.62 | 8.31 | 15.95 |
| RawGAT-ST | RIR | 26.70 | 31.26 | 32.62 | 33.38 | 34.83 | 37.19 | 30.53 | 31.66 | 37.59 | 45.47 | 36.12 | 31.01 | 33.18 | 37.00 | 32.45 | 32.66 | 35.00 |
| RawGAT-ST | Both | 26.85 | 30.45 | 34.39 | 35.62 | 37.25 | 40.14 | 29.67 | 31.62 | 40.52 | 48.28 | 38.81 | 32.73 | 34.78 | 37.38 | 33.62 | 34.12 | 36.38 |
| AASIST | Clean | 0.03 | 0.00 | 0.19 | 0.07 | 0.00 | 0.04 | 0.01 | 0.27 | 3.83 | 12.73 | 0.30 | 0.00 | 0.16 | 0.45 | 1.28 | 0.06 | 2.11 |
| AASIST | Codec | 10.12 | 4.51 | 14.36 | 20.22 | 5.73 | 15.00 | 5.89 | 19.91 | 29.71 | 37.54 | 11.71 | 6.30 | 18.05 | 24.02 | 18.41 | 11.66 | 19.06 |
| AASIST | RIR | 36.37 | 33.92 | 36.92 | 39.32 | 34.28 | 39.92 | 33.10 | 39.13 | 41.79 | 46.40 | 37.37 | 34.73 | 38.87 | 41.96 | 38.10 | 36.79 | 39.05 |
| AASIST | Both | 38.96 | 32.87 | 38.85 | 44.22 | 34.91 | 41.27 | 32.99 | 41.82 | 43.31 | 50.03 | 38.80 | 34.91 | 41.27 | 45.65 | 40.01 | 38.51 | 40.98 |
| SSL-AASIST | Clean | 0.55 | 0.70 | 2.72 | 2.00 | 2.98 | 3.06 | 0.07 | 6.11 | 20.10 | 12.98 | 1.08 | 9.80 | 7.69 | 6.99 | 9.78 | 2.00 | 8.29 |
| SSL-AASIST | Codec | 3.83 | 4.76 | 7.66 | 8.28 | 10.35 | 8.68 | 2.87 | 13.96 | 27.41 | 21.06 | 7.29 | 16.48 | 14.20 | 14.53 | 15.38 | 7.26 | 14.80 |
| SSL-AASIST | RIR | 17.74 | 28.31 | 27.68 | 19.43 | 30.12 | 28.75 | 13.36 | 26.86 | 43.02 | 39.62 | 28.73 | 45.32 | 23.85 | 28.83 | 29.67 | 25.34 | 31.03 |
| SSL-AASIST | Both | 21.16 | 33.12 | 31.59 | 24.65 | 36.49 | 34.98 | 19.86 | 30.37 | 45.94 | 42.12 | 35.27 | 46.99 | 25.73 | 33.33 | 33.61 | 30.33 | 34.80 |
| SSL-AASIST (Table 5 run) | Clean | 0.81 | 0.71 | 3.68 | 2.75 | 4.21 | 4.10 | 0.13 | 9.05 | 23.22 | 14.19 | 1.21 | 11.72 | 11.40 | 9.13 | 11.15 | 2.71 | 10.13 |
| SSL-AASIST (Table 5 run) | Codec | 3.31 | 3.60 | 7.59 | 7.11 | 9.61 | 8.18 | 1.99 | 16.27 | 30.30 | 21.07 | 5.55 | 19.42 | 17.33 | 15.21 | 16.10 | 6.57 | 15.91 |
| SSL-AASIST (Table 5 run) | RIR | 22.12 | 30.44 | 32.12 | 28.69 | 34.95 | 33.74 | 22.13 | 34.61 | 43.48 | 41.70 | 33.20 | 42.08 | 31.23 | 36.15 | 35.83 | 30.35 | 35.60 |
| SSL-AASIST (Table 5 run) | Both | 24.16 | 35.04 | 36.14 | 32.15 | 39.79 | 38.33 | 25.42 | 37.79 | 46.48 | 43.36 | 37.82 | 44.74 | 31.73 | 39.58 | 38.54 | 34.27 | 38.38 |
| M0 | Clean | 15.31 | 1.64 | 28.69 | 25.58 | 17.01 | 9.06 | 2.03 | 25.26 | 25.68 | 18.17 | 7.22 | 16.05 | 24.11 | 32.46 | 29.00 | 16.22 | 20.00 |
| M0 | Codec | 26.35 | 6.70 | 34.07 | 34.20 | 24.07 | 15.30 | 6.67 | 33.11 | 33.82 | 27.41 | 13.11 | 27.03 | 31.77 | 40.75 | 34.82 | 23.45 | 27.61 |
| M0 | RIR | 38.75 | 30.80 | 46.97 | 46.21 | 42.25 | 35.60 | 25.51 | 43.70 | 46.56 | 40.23 | 39.64 | 39.85 | 39.12 | 48.44 | 45.83 | 40.10 | 40.99 |
| M0 | Both | 43.27 | 34.37 | 49.59 | 50.17 | 44.53 | 37.63 | 27.01 | 47.04 | 48.93 | 42.93 | 41.66 | 42.44 | 40.54 | 51.61 | 47.05 | 43.26 | 43.25 |
| M+M | Clean | 14.62 | 3.01 | 29.60 | 20.45 | 14.23 | 7.52 | 1.35 | 23.77 | 26.51 | 17.44 | 10.06 | 25.31 | 21.97 | 27.57 | 26.98 | 14.90 | 20.11 |
| M+M | Codec | 24.97 | 8.58 | 33.68 | 28.46 | 20.39 | 13.13 | 5.24 | 31.51 | 34.17 | 26.97 | 14.45 | 35.20 | 30.69 | 35.54 | 32.77 | 21.54 | 27.39 |
| M+M | RIR | 38.20 | 34.28 | 48.68 | 42.15 | 39.61 | 32.85 | 23.48 | 42.17 | 47.34 | 38.83 | 38.85 | 47.08 | 37.20 | 45.44 | 44.46 | 39.29 | 40.54 |
| M+M | Both | 41.93 | 37.25 | 50.01 | 45.44 | 41.78 | 35.39 | 25.28 | 45.14 | 49.90 | 41.67 | 39.75 | 49.31 | 39.41 | 48.25 | 45.38 | 41.97 | 42.68 |
| M+K | Clean | 5.17 | 1.11 | 18.61 | 13.58 | 12.54 | 7.33 | 0.99 | 17.58 | 24.31 | 13.65 | 5.90 | 15.82 | 20.88 | 21.35 | 23.16 | 9.72 | 15.96 |
| M+K | Codec | 14.87 | 5.93 | 24.63 | 23.01 | 19.89 | 13.72 | 5.17 | 26.00 | 32.40 | 24.17 | 11.67 | 26.34 | 28.93 | 30.70 | 29.88 | 17.01 | 23.92 |
| M+K | RIR | 34.41 | 31.89 | 44.95 | 41.02 | 40.46 | 35.90 | 25.45 | 41.24 | 47.15 | 41.01 | 40.07 | 43.09 | 39.01 | 45.25 | 43.68 | 38.11 | 40.66 |
| M+K | Both | 38.33 | 35.58 | 47.42 | 44.64 | 42.89 | 37.80 | 27.13 | 44.08 | 49.17 | 43.47 | 41.79 | 44.75 | 39.59 | 48.50 | 44.85 | 41.11 | 42.59 |
| M+M aug | Clean | 12.66 | 1.80 | 28.83 | 22.59 | 14.86 | 8.15 | 1.22 | 28.09 | 24.56 | 21.52 | 8.77 | 21.04 | 24.52 | 28.96 | 28.26 | 14.82 | 20.77 |
| M+M aug | Codec | 22.56 | 5.58 | 30.80 | 27.34 | 19.56 | 12.48 | 4.31 | 32.89 | 31.96 | 27.84 | 12.60 | 33.20 | 31.98 | 34.28 | 32.16 | 19.72 | 26.80 |
| M+M aug | RIR | 38.41 | 26.73 | 43.11 | 39.29 | 36.43 | 29.31 | 19.46 | 41.69 | 44.83 | 40.37 | 35.45 | 50.96 | 38.58 | 42.12 | 41.52 | 35.55 | 39.44 |
| M+M aug | Both | 42.60 | 28.24 | 43.44 | 41.65 | 37.60 | 30.72 | 20.31 | 44.24 | 48.03 | 42.54 | 35.57 | 54.60 | 40.91 | 44.06 | 42.20 | 37.38 | 41.38 |
| M+K aug | Clean | 5.36 | 1.05 | 22.23 | 15.88 | 13.40 | 7.77 | 1.04 | 21.63 | 23.56 | 17.24 | 6.91 | 17.02 | 23.35 | 23.20 | 25.41 | 10.95 | 17.71 |
| M+K aug | Codec | 13.73 | 4.51 | 24.37 | 21.94 | 18.36 | 12.03 | 4.45 | 27.35 | 31.54 | 24.49 | 10.54 | 28.04 | 30.63 | 29.53 | 29.36 | 15.82 | 23.99 |
| M+K aug | RIR | 35.10 | 25.31 | 40.44 | 38.42 | 36.99 | 31.46 | 20.59 | 40.46 | 45.92 | 41.96 | 35.35 | 51.12 | 39.66 | 41.64 | 40.74 | 34.62 | 39.71 |
| M+K aug | Both | 37.97 | 25.85 | 40.44 | 40.19 | 38.37 | 32.58 | 20.66 | 41.90 | 47.61 | 43.51 | 35.34 | 53.28 | 40.91 | 42.79 | 40.92 | 35.90 | 40.77 |

**Observations.**
- *Clean* is the reference condition. Raw-waveform detectors trained on KDFC are near ceiling on the known generators (< 1%).
- Processing raises per-generator EERs to 3–41% under Codec, 13–46% under RIR and 20–50% under Both (four KDFC-trained models), so the benchmark is not saturated under channel effects.
- Degradation is not uniform. The unseen **FreeVC** and **CosyVoice** are among the hardest generators in every condition (top four for every model; RawGAT-ST FreeVC: 22.4% even in Clean). Other generators lead in some cells: Diff-HierVC for RawNet2 and Tacotron2 for SSL-AASIST under RIR and Both. **OpenVoice** is among the easiest.
- U > K for every model in every condition except M0 under Both (43.26 vs. 43.25), so the unseen split is harder than the known split.

## 2. Codec breakdown

Attack × codec EER under the *Codec* condition (each cell: one attack vs. all bona fide trials processed with the same codec).

#### RawNet2

| Attack | AAC | MP3 | Opus | Vorbis | AMR-WB | Speex | EnCodec | DAC |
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

| Attack | AAC | MP3 | Opus | Vorbis | AMR-WB | Speex | EnCodec | DAC |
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

| Attack | AAC | MP3 | Opus | Vorbis | AMR-WB | Speex | EnCodec | DAC |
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

| Attack | AAC | MP3 | Opus | Vorbis | AMR-WB | Speex | EnCodec | DAC |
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

**Observations.**
- Codec errors are concentrated in two speech codecs and one neural codec: **Speex** (pooled EER up to 37%), **EnCodec** (16–30%) and **AMR-WB** (9–16%).
- AAC, MP3, Opus, Vorbis and DAC stay at about 2–9% pooled EER (`pooled` rows).
- SSL-AASIST differs: EnCodec is its main codec failure (30.1%), while Speex hurts it much less (12.2%) than the raw-waveform models (21–37%).
- A single codec-averaged EER would hide these differences; per-codec results show which codecs channel augmentation should cover.

## 3. RIR breakdown

Attack × RIR EER under the *RIR* condition. *Sim.* = simulated evaluation RIRs; *Meas. A/B/C* = measured BUT ReverbDB RIRs with wet coefficient α in .15–.30 / .30–.45 / .45–.60.

#### RawNet2

| Attack | sim | meas-A | meas-B | meas-C |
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

| Attack | sim | meas-A | meas-B | meas-C |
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

| Attack | sim | meas-A | meas-B | meas-C |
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

| Attack | sim | meas-A | meas-B | meas-C |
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

**Observations.**
- Simulated evaluation RIRs affect the raw-waveform detectors far less than measured RIRs (4.6–6.1% pooled; SSL-AASIST 17.7%).
- **Measured** RIRs raise pooled EER to 27–34% even in the mildest wet range (A) and to 47–51% in C, so they are the main source of RIR difficulty. Measured RIRs appear only in evaluation, so this gap reflects generalization to rooms not seen in training or development.

## 4. Both condition (codec → RIR)

### By codec

#### RawNet2

| Attack | AAC | MP3 | Opus | Vorbis | AMR-WB | Speex | EnCodec | DAC |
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

| Attack | AAC | MP3 | Opus | Vorbis | AMR-WB | Speex | EnCodec | DAC |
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

| Attack | AAC | MP3 | Opus | Vorbis | AMR-WB | Speex | EnCodec | DAC |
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

| Attack | AAC | MP3 | Opus | Vorbis | AMR-WB | Speex | EnCodec | DAC |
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


### By RIR

#### RawNet2

| Attack | sim | meas-A | meas-B | meas-C |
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

| Attack | sim | meas-A | meas-B | meas-C |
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

| Attack | sim | meas-A | meas-B | meas-C |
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

| Attack | sim | meas-A | meas-B | meas-C |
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

**Observations.** The same factors dominate when codec and RIR are combined: Speex and EnCodec among codecs, and
measured RIRs among room responses.

## 5. Errors at a fixed operating point

FRR and FAR at each model's **development-set EER threshold**, which is fixed without access to evaluation data.

| Model | Cond. | FRR (bona fide) | FAR K (macro) | FAR U (macro) |
|---|---:|---:|---:|---:|
| RawNet2 | Clean | 0.03 | 1.24 | 14.90 |
| RawNet2 | Codec | 22.58 | 2.77 | 14.53 |
| RawNet2 | RIR | 33.95 | 4.95 | 17.73 |
| RawNet2 | Both | 47.23 | 7.19 | 16.12 |
| RawGAT-ST | Clean | 0.16 | 0.03 | 13.17 |
| RawGAT-ST | Codec | 33.88 | 0.96 | 9.68 |
| RawGAT-ST | RIR | 40.51 | 3.96 | 13.09 |
| RawGAT-ST | Both | 57.67 | 3.64 | 9.02 |
| AASIST | Clean | 0.00 | 0.55 | 21.38 |
| AASIST | Codec | 36.08 | 1.09 | 8.67 |
| AASIST | RIR | 43.36 | 3.95 | 14.72 |
| AASIST | Both | 60.58 | 3.84 | 9.58 |
| SSL-AASIST | Clean | 1.98 | 2.60 | 22.61 |
| SSL-AASIST | Codec | 14.54 | 3.21 | 17.35 |
| SSL-AASIST | RIR | 30.75 | 20.78 | 33.73 |
| SSL-AASIST | Both | 40.17 | 22.48 | 31.16 |

<p align="center"><img src="../assets/fixed_threshold_errors.png" width="100%"></p>

**Observations.**
- For the raw-waveform detectors, processing raises the **bona fide rejection rate** far more than the false acceptance rate (AASIST under Both: FRR 60.6% vs. known-attack FAR 3.8%). This suggests that the detectors treat codec/RIR artifacts themselves as evidence of spoofing. Because spoofed trials outnumber bona fide trials, this is a statement about rates, not error counts.
- SSL-AASIST shows a different failure mode: under RIR and Both its FAR also rises (21–34%).
- Because the same utterances appear in every condition, these FRR/FAR changes can be attributed to processing rather than to differences in content.

#### Channel augmentation

Frozen SSL-AASIST trained on KDFC with codec/RIR augmentation applied to both classes during training, compared with the
same setup without augmentation (paper Table 5 run). One seed; [`results/kdfc_aug_baseline.md`](../results/kdfc_aug_baseline.md).

| Train | Clean K | Clean U | Codec K | Codec U | RIR K | RIR U | Both K | Both U |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| KDFC (no aug, Table 5 run) | 2.71 | 10.13 | 6.57 | 15.91 | 30.35 | 35.60 | 34.27 | 38.38 |
| KDFC + codec/RIR aug | 2.37 | 11.51 | 4.24 | 15.43 | 22.25 | 33.05 | 22.70 | 33.25 |

- Augmentation mainly helps **known** generators under reverberation: RIR-K 30.35 → 22.25 and Both-K 34.27 → 22.70.
- **Unseen** generators under RIR and Both remain at about 33%, so standard augmentation does not close the gap that the processed conditions expose.

## 6. Class ratio

| Model | Cond. | Pooled (1:13) | Pooled, spoof subsampled 1:1 (mean ± sd) | Pooled, attack-balanced | Attack-macro (15) |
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

**Observations.** EER is invariant to the class ratio. Subsampling spoofs to 1:1 changes pooled EER by ≤ 0.3 points.
Differences between pooled and attack-macro EER come from **attack composition** (some generators are harder than
others), not from imbalance. This is why the paper reports attack-macro K/U.

## 7. Statistical uncertainty

**Speaker-cluster bootstrap** (B = 2,000). We resample the 28 evaluation speakers with replacement. Every bona fide trial
of a drawn speaker and every spoof that targets that speaker enter the replicate, so intervals account for the
dependence among utterances from the same speaker. Paired differences use the same resampled speakers for both systems.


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

#### Paired differences (same resampled speakers; * = 95% CI excludes 0)

| Difference (points) | Clean K | Clean U | Codec K | Codec U | RIR K | RIR U | Both K | Both U |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M+K − M+M | -5.18 [-6.1, -4.4]* | -4.15 [-5.3, -3.1]* | -4.53 [-5.0, -3.9]* | -3.48 [-4.3, -2.6]* | -1.19 [-1.8, -0.6]* | +0.12 [-0.5, +0.8] | -0.86 [-1.4, -0.4]* | -0.08 [-0.6, +0.5] |
| M+K aug − M+M aug | -3.87 [-4.5, -3.3]* | -3.06 [-4.0, -2.3]* | -3.90 [-4.3, -3.4]* | -2.81 [-3.5, -2.0]* | -0.93 [-1.4, -0.4]* | +0.27 [-0.4, +0.9] | -1.47 [-1.8, -1.1]* | -0.62 [-1.2, -0.1]* |
| M+K aug − M+K | +1.23 [+0.5, +2.0]* | +1.75 [+0.7, +2.8]* | -1.18 [-2.0, -0.4]* | +0.07 [-0.9, +1.1] | -3.48 [-4.4, -2.5]* | -0.95 [-1.8, -0.0]* | -5.21 [-6.1, -4.3]* | -1.82 [-2.6, -1.0]* |
| M+M aug − M+M | -0.09 [-1.0, +0.8] | +0.67 [-0.4, +1.7] | -1.81 [-2.5, -1.1]* | -0.59 [-1.4, +0.2] | -3.75 [-4.9, -2.6]* | -1.10 [-2.2, +0.0] | -4.59 [-5.5, -3.8]* | -1.29 [-2.1, -0.4]* |
| SSL-AASIST − AASIST | +1.95 [+1.2, +2.7]* | +6.17 [+4.7, +7.6]* | -4.40 [-5.7, -3.1]* | -4.26 [-5.7, -2.9]* | -11.45 [-13.3, -9.6]* | -8.02 [-9.7, -6.3]* | -8.18 [-10.4, -5.8]* | -6.17 [-8.3, -3.8]* |
| SSL-AASIST − RawGAT-ST | +1.94 [+1.2, +2.7]* | +5.30 [+4.0, +6.5]* | -1.05 [-2.3, +0.2] | -1.15 [-2.6, +0.2] | -7.33 [-9.7, -4.8]* | -3.97 [-5.9, -2.0]* | -3.79 [-6.2, -1.3]* | -1.58 [-3.6, +0.5] |
| SSL-AASIST − RawNet2 | +1.73 [+1.0, +2.5]* | +6.45 [+5.0, +7.9]* | -7.58 [-8.6, -6.5]* | -4.37 [-5.9, -2.9]* | -3.64 [-5.9, -1.2]* | +0.12 [-1.8, +2.1] | -5.64 [-8.1, -3.2]* | -3.31 [-5.5, -1.1]* |

<p align="center"><img src="../assets/adaptation_bootstrap_ci.png" width="80%"></p>

**Observations.**
- The KDFC adaptation benefit (M+K − M+M) is significant (95% CI excludes zero) in all eight Clean/Codec × K/U comparisons, with and without augmentation: −5.18 [−6.1, −4.4] on Clean-K and −4.15 [−5.3, −3.1] on Clean-U.
- **RIR-U and Both-U** differences are small, and their intervals include zero without augmentation. The paper does not claim an adaptation benefit there.
- The SSL-AASIST models in paper Tables 4 and 5 come from separate training runs (Clean-K 2.00 [1.3, 2.8] and 2.71 [1.9, 3.4]).
- **Training seeds.** We repeated the equal-budget adaptation (paper Table 6) with two more seeds (1235 and 1236, in addition to the paper's 1234). The seed SD is at most 0.21 points for every model and condition, and M+K is better than M+M in every seed on Clean and Codec (K and U), with and without augmentation. Per-seed values and paired differences: [`results/seed_sweep.md`](../results/seed_sweep.md).

#### Table 6 over three training seeds (mean ± SD, attack-macro EER %)

| Model | seeds | Clean K | Clean U | Codec K | Codec U | RIR K | RIR U | Both K | Both U |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M+M | 3 | 14.86 ± 0.06 | 20.06 ± 0.05 | 21.45 ± 0.11 | 27.33 ± 0.06 | 39.17 ± 0.21 | 40.46 ± 0.10 | 41.85 ± 0.18 | 42.61 ± 0.08 |
| M+K | 3 | 9.77 ± 0.04 | 15.99 ± 0.04 | 17.11 ± 0.09 | 23.96 ± 0.04 | 38.14 ± 0.08 | 40.71 ± 0.09 | 41.17 ± 0.13 | 42.60 ± 0.10 |
| M+M aug | 3 | 14.96 ± 0.12 | 20.90 ± 0.15 | 19.96 ± 0.21 | 27.03 ± 0.21 | 35.66 ± 0.13 | 39.55 ± 0.09 | 37.54 ± 0.16 | 41.46 ± 0.07 |
| M+K aug | 3 | 11.02 ± 0.06 | 17.64 ± 0.11 | 15.94 ± 0.10 | 24.01 ± 0.03 | 34.67 ± 0.07 | 39.72 ± 0.08 | 36.01 ± 0.10 | 40.85 ± 0.07 |

## 8. Silence

Detectors retrained **and** evaluated on silence-trimmed audio, compared with the original models (paper Table 4). Both versions are scored on the 101,876 trials common to the trimmed sets, so the *original* rows can differ from Table 4 by 0.01.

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

Leading-silence-only detector, using the feature of Müller et al. (librosa trim, `top_db=40`) as in the paper:

| Training/eval data | Classifier | Pooled EER |
|---|---|---:|
| KDFC | FCNN (paper) | 26.92 |
| ASVspoof 2019 LA | FCNN (paper) | 16.23 |

**Observations.**
- After trimming, Clean-K EER stays at 0.3–1.7% for the raw-waveform models and 5.3% for SSL-AASIST (from 2.0%), so the detectors do **not** rely on silence alone.
- Clean-U EER rises (AASIST 2.11 → 4.47%; RawNet2 1.84 → 9.83%; SSL-AASIST 8.29 → 11.67%). Silence is therefore one of the cues the detectors use, mainly for unseen generators.
- Under processing the effect is model-dependent: RawNet2 changes little (Both-K 35.97 → 33.80), whereas RawGAT-ST degrades mainly on Codec (Codec-U 15.95 → 26.39) and SSL-AASIST by 1.7–4.6 points in every condition.
- [`data_prep/build_silence_trim.py`](../data_prep/build_silence_trim.py) builds the silence-trimmed variant, so future work can report results on both versions.

## 9. Duration, loudness, bandwidth and perceptual quality

Signal statistics of the clean evaluation set (median [IQR]). Bandwidth is the highest frequency within 50 dB of the
spectral peak (Welch PSD). Leading silence is the duration before the first 10-ms block above −45 dBFS.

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

Per-class distributions for the train and evaluation sets: [`results/signal_stats_by_class.csv`](../results/signal_stats_by_class.csv).

**[UTMOSv2](https://github.com/sarulab-speech/UTMOSv2)** (Baba et al., IEEE SLT 2024, [arXiv:2409.09305](https://arxiv.org/abs/2409.09305)), an automatic MOS predictor (300 utterances per class, clean evaluation set). UTMOSv2 is trained on English/Japanese ratings, so values
on Korean speech are a relative proxy only.


| Class | Group | n | Mean UTMOS | Median [IQR] |
|---|---:|---:|---:|---:|
| Bona fide | - | 300 | 2.99 | 3.04 [2.77, 3.23] |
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
| Typecast | U | 300 | 2.93 | 2.94 [2.72, 3.15] |

**Observations.**
- **Speech quality.** Most generators are close to bona fide speech in predicted quality: 12 of 15 fall within 2.68–3.12 vs. 2.99 for bona fide. Generator MOS shows **no clear correlation** with generator EER (Spearman ρ = 0.14, p = .63 on Clean), so easier generators are not simply lower-quality ones.
- **Signal statistics.**
  - Duration, level and bandwidth vary by generator, as expected from their native output formats; for example, XTTS outputs are longer and peak-normalized.
  - Neither class was level-normalized or trimmed, so that each generator's native output is preserved.
  - Bandwidth is close to the 8 kHz Nyquist limit for all classes.

**Loudness-normalized evaluation.** All evaluation audio (both classes) was normalized to −26 LUFS (ITU-R BS.1770; 7 files peak-limited) and scored with the unchanged Table 4 models:

| Model | Clean K/U (original) | Clean K/U (all eval audio at −26 LUFS) |
|---|---:|---:|
| RawNet2 | 0.27 / 1.84 | 0.83 / 3.55 |
| RawGAT-ST | 0.06 / 2.99 | 0.53 / 2.96 |
| AASIST | 0.06 / 2.11 | 0.23 / 1.35 |
| SSL-AASIST | 2.00 / 8.29 | 4.08 / 8.49 |

Removing level differences at test time changes Clean EER by at most 2.1 points, and every detector stays at or below 4.1% K / 8.5% U. Level differences between classes or generators are therefore not a major cue for these detectors.

## 10. Independent Korean corpus (SpeechFake-KO)

Cross-dataset evaluation (no SpeechFake data in training) on the Korean subset of [SpeechFake](https://github.com/YMLLG/SpeechFake) (Huang et al., ACL 2025): Common Voice (CV) bona fide speech plus 5 generators
(CosyVoice, EdgeTTS, MeloTTS, OpenVoice, SeedVC; 15,000 trials). To find which side the errors come from, we swap one class
at a time between the two corpora.

<p align="center"><img src="../assets/speechfake_decomposition.png" width="90%"></p>


| Train | KDFC Clean (pooled) | SpeechFake-KO (CV bona fide vs. SF spoof) | KDFC bona fide vs. SF spoof | CV bona fide vs. KDFC spoof | CV bona fide rejected at KDFC EER threshold (%) |
|---|---:|---:|---:|---:|---:|
| KDFC only | 7.99 | 25.57 | 1.69 | 40.47 | 89.1 |
| 19LA only | 31.26 | 70.09 | 31.49 | 68.87 | 89.3 |
| ASV5 only | 30.81 | 31.24 | 20.02 | 41.53 | 61.7 |
| MLAAD (M0) | 20.36 | 54.77 | 12.56 | 67.56 | 94.9 |
| M+M | 19.41 | 45.20 | 12.64 | 58.40 | 89.6 |
| M+K | 14.69 | 52.69 | 9.78 | 62.42 | 93.8 |
| M+M aug | 20.10 | 42.99 | 12.46 | 55.68 | 86.8 |
| M+K aug | 16.34 | 41.43 | 11.03 | 51.84 | 85.5 |

**Observations.**
- **Single-source training.** All detectors use the same frozen SSL-AASIST and differ only in training data. The **KDFC-only detector has the lowest SpeechFake-KO EER: 25.6%**, vs. ASVspoof 5 31.2%, multilingual MLAAD 54.8% and ASVspoof 2019 LA 70.1%. In this evaluation, KDFC training transfers to the independent Korean corpus better than the English or multilingual sources. This is a single external corpus and does not establish general cross-corpus superiority (paper Sec. 4).
- **Spoof side.** For the KDFC- and MLAAD-based models, SpeechFake spoofs remain detectable against KDFC bona fide speech (1.7–12.6%). Every model that saw KDFC is better on this side than the corresponding model that did not.
- **Bona fide side.** CV bona fide speech (crowd-sourced, compressed recordings) is the main source of the remaining errors. At each model's KDFC threshold, 62–95% of CV bona fide speech is rejected, including models that never saw KDFC (MLAAD M0: 94.9%). This bona fide domain shift is common to all training sources.
- **Equal-budget adaptation.** Without augmentation, M+K is worse than M+M on SpeechFake-KO (52.7 vs. 45.2%) because it rejects more CV bona fide speech, although it detects SpeechFake spoofs better (9.8 vs. 12.6%). With matched channel augmentation, M+K is better (41.4 vs. 43.0%). The paper states the single bona fide corpus as a limitation (Sec. 4).
