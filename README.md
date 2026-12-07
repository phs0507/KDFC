# KDFC: A Korean Deepfake Speech Dataset with Utterance-Paired Codec and RIR Conditions

**Hyeseong Park, Donghee Kim, Bongsu Jung, Ki-mu Yoon, Wooil Kim**
Incheon National University

![ICASSP 2027](https://img.shields.io/badge/ICASSP-2027%20(under%20review)-blue)
![Code license](https://img.shields.io/badge/code-MIT-green)
![Audio](https://img.shields.io/badge/audio-not%20redistributable-lightgrey)

Official code, protocols and analysis results for **KDFC**, a Korean speech deepfake detection dataset.

<p align="center"><img src="assets/kdfc_overview.png" width="520" alt="KDFC construction: bona fide speech, zero-shot or target-adapted spoofing, CER filtering, and Clean/Codec/RIR/Both variations; attack IDs A01–A21 for clean and A07–A30 for processed audio"></p>
<p align="center"><sub>Attack IDs of the 15 generators for clean audio (A01–A21) and processed audio (Proc., A07–A30).</sub></p>

- **15 generators:** 9 open-source TTS, 4 open-source VC and 2 commercial TTS APIs. Six generators are *known* (seen in training); nine are *unseen* (evaluation only).
- **Disjoint splits:** 70 speakers (35 female, 35 male) from a Korean multi-speaker TTS corpus ([AI-Hub](https://www.aihub.or.kr/aihubdata/data/view.do?dataSetSn=542)) are split into train/dev/eval groups of 30/12/28, with no shared speakers or transcripts. All audio is 16-kHz mono FLAC.
- **Utterance-paired evaluation:** the evaluation protocol defines **Clean**, **Codec**, **RIR** and **Both** (codec→RIR) versions of each utterance, so conditions are compared on the same source utterances. Both bona fide and spoof utterances are processed.

> **Data availability.** The bona fide speech comes from the AI-Hub *다화자 음성합성 데이터* corpus. AI-Hub does not allow redistribution of its data in original or processed form, including for non-commercial use or with restricted access, and speech synthesized from it may fall under the same rule. **KDFC audio is therefore not released.** This repository provides code, configuration files and aggregated results; utterance lists (without transcripts or audio) and detector weights are planned. See [Data](#data).

---

## Contents

1. [Dataset](#dataset)
2. [Main results](#main-results)
3. [Detailed analyses](#detailed-analyses)
4. [Installation](#installation)
5. [Data](#data)
6. [Training and evaluation](#training-and-evaluation)
7. [Reproducing the analyses](#reproducing-the-analyses)
8. [Issues and corrections](#issues-and-corrections) · [Citation](#citation) · [Acknowledgements](#acknowledgements) · [License](#license)

---

## Dataset

### Base-utterance statistics

Counts are before codec/RIR processing.

| Split | Speakers | Bona fide | Spoof | Systems |
|---|---:|---:|---:|---:|
| Train | 30 | 10,112 | 56,547 | 6 |
| Dev | 12 | 3,600 | 19,925 | 6 |
| Eval | 28 | 7,284 | 94,844 | 15 |
| **Total** | **70** | **20,996** | **171,316** | **15** |

### Generators

| Group | Generators |
|---|---|
| Known (train/dev/eval) | [GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS), [XTTS](https://github.com/coqui-ai/TTS), [Zonos](https://github.com/Zyphra/Zonos), [Fish-Speech](https://github.com/fishaudio/fish-speech), [RVC](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI), [SeedVC](https://github.com/Plachtaa/seed-vc) |
| Unseen (eval only) | [OpenVoice](https://github.com/myshell-ai/OpenVoice), [Chatterbox](https://github.com/resemble-ai/chatterbox), [CosyVoice](https://github.com/FunAudioLLM/CosyVoice), [FreeVC](https://github.com/OlaWod/FreeVC), [Diff-HierVC](https://github.com/hayeong0/Diff-HierVC), [Tacotron2](https://github.com/NVIDIA/tacotron2), [SuperTonic](https://github.com/supertone-inc/supertonic), [ElevenLabs](https://elevenlabs.io)\*, [Typecast](https://typecast.ai)\* |

\* Commercial APIs.

<details>
<summary>Code versions and checkpoints used for generation</summary>

| Generator | Group | Type | Code (commit) | Checkpoint / model |
|---|---|---|---|---|
| GPT-SoVITS | known | TTS | [RVC-Boss/GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS/tree/c767f0b83b998e996a4d230d86da575a03f54a3f) `c767f0b` | v2Pro pretrained (`s1v3.ckpt`, `s2Gv2Pro.pth`) |
| XTTS | known | TTS | [idiap/coqui-ai-TTS](https://github.com/idiap/coqui-ai-TTS/tree/fb71e2a585957de722615786876549c6233eaec2) `fb71e2a` (maintained fork of coqui-ai/TTS) | `xtts_v2` |
| Zonos | known | TTS | [Zyphra/Zonos](https://github.com/Zyphra/Zonos/tree/bc40d98e1e1ab54fc65c483be127a90e3c7c0645) `bc40d98` | `Zyphra/Zonos-v0.1-transformer` |
| Fish-Speech | known | TTS | [fishaudio/fish-speech](https://github.com/fishaudio/fish-speech/tree/d3df50503b36314a964f66cac1af1e19e95bcfa3) `d3df505` | `openaudio-s1-mini` |
| RVC | known | VC | [RVC-Project/Retrieval-based-Voice-Conversion-WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/tree/7ef19867780cf703841ebafb565a4e47d1ea86ff) `7ef1986` | v2, 48 kHz, RMVPE F0; one model per source speaker, fine-tuned from `pretrained_v2/f0G48k` for 120 epochs |
| SeedVC | known | VC | [Plachtaa/seed-vc](https://github.com/Plachtaa/seed-vc/tree/51383efd921027683c89e5348211d93ff12ac2a8) `51383ef` | Seed-VC v2 (`v2/cfm_small.pth`, `v2/ar_base.pth`) |
| OpenVoice | unseen | TTS | [myshell-ai/OpenVoice](https://github.com/myshell-ai/OpenVoice/tree/74a1d147b17a8c3092dd5430504bd83ef6c7eb23) `74a1d14` | OpenVoice V2 (`checkpoints_v2`, Korean base speaker `kr`) |
| Chatterbox | unseen | TTS | [resemble-ai/chatterbox](https://github.com/resemble-ai/chatterbox/tree/ed27b95ee46b95be201147bafe5ca85ac57ac4f2) `ed27b95` | Chatterbox Multilingual |
| CosyVoice | unseen | TTS | [FunAudioLLM/CosyVoice](https://github.com/FunAudioLLM/CosyVoice/tree/e15222b17cb0c48c810a0b014405c1a42f3a080c) `e15222b` | `Fun-CosyVoice3-0.5B` |
| FreeVC | unseen | VC | [OlaWod/FreeVC](https://github.com/OlaWod/FreeVC/tree/60032a7b1b030831ae17a4b6959656d88df6cc9c) `60032a7` | `freevc.pth` (official) |
| Diff-HierVC | unseen | VC | [hayeong0/Diff-HierVC](https://github.com/hayeong0/Diff-HierVC/tree/3ed2253cbe5bdd13f3934eae7e40ab5102ab2bde) `3ed2253` | `model_diffhier.pth` + BigVGAN vocoder (official) |
| Tacotron2 | unseen | TTS | [NVIDIA/tacotron2](https://github.com/NVIDIA/tacotron2) | Tacotron2 + WaveGlow, fine-tuned on KSS (single speaker) |
| SuperTonic | unseen | TTS | [supertone-inc/supertonic](https://github.com/supertone-inc/supertonic/tree/6fc89ea89eb29defb0ff2230b77c5a519acfe2a9) `6fc89ea` | Supertonic v2 (ONNX) |
| ElevenLabs\* | unseen | TTS (API) | [elevenlabs-python v2.34.0](https://github.com/elevenlabs/elevenlabs-python/tree/v2.34.0) | `eleven_multilingual_v2` |
| Typecast\* | unseen | TTS (API) | [typecast-python 0.1.5](https://pypi.org/project/typecast-python/0.1.5/) ([source](https://github.com/neosapience/typecast-sdk/tree/main/typecast-python)) | `ssfm-v21` (5 voices), `ssfm-v30` (5 voices) |

</details>

TTS target texts are sampled within each split (texts can be reused across generators but never across splits). Zero-shot generators use their public pretrained checkpoints. Four evaluation-only generators do not imitate corpus speakers: SuperTonic, ElevenLabs and Typecast use built-in voices, and Tacotron2 is fine-tuned on the single-speaker KSS corpus. Their utterances still carry an evaluation-speaker label in the protocol. Tacotron2 (an older RNN + attention model) and the commercial ElevenLabs and Typecast services are included only to test detector robustness in the paper's experiments; their generation scripts are not provided. Generator adaptation is part of corpus construction and separate from detector training.

All synthesized speech was filtered by character error rate ([Faster-Whisper](https://github.com/SYSTRAN/faster-whisper) large-v2, CER ≤ 15%). Neither class was silence-trimmed or loudness-normalized.

**Labels.** Labels describe authenticity *before* processing: bona fide speech keeps its bona fide label after codec (including neural-codec) or RIR processing. This differs from CodecFake, which treats codec resynthesis itself as a spoof source.

### Processing conditions

The development set assigns each utterance to one condition (Clean 60%, Codec 20%, RIR 15%, Both 5%). The evaluation protocol defines all four versions of each evaluation utterance; "paired" refers to these processed versions of the same utterance, not to a pairing of bona fide and spoof trials. Each evaluation utterance is assigned one codec configuration and one RIR, and codec assignments are balanced within each attack group, including bona fide. Both applies the codec before RIR convolution; the Codec and RIR versions reuse the same plan and seeds. RIR outputs are cropped to the input length and peak-limited for storage.

| Codec | Dev. | Eval. |
|---|---|---|
| AAC | 48–64 kbps | 24–48 kbps |
| Opus | 24–32 kbps | 8–16 kbps |
| MP3 | 64–96 kbps | 24–48 kbps |
| Vorbis | q4–q5 | q1–q3 |
| AMR-WB | – | 6.60–23.85 kbps |
| Speex | – | 5.75–34.2 kbps |
| EnCodec | – | 1.5–24 kbps |
| DAC | – | 8 kbps |

| RIR | Wet coefficient α in y=(1−α)x+α(x∗h) | Room L/W/H (m) | Distance (m) |
|---|---|---|---|
| Simulated (dev) | .10–.30 | 3–8 / 3–6 / 2.4–3.5 | 0.1–2.5 |
| Simulated (eval) | .30–.60 | 4–10 / 4–8 / 2.4–3.6 | 0.5–3.0 |
| Measured, BUT ReverbDB (eval only) | A .15–.30 · B .30–.45 · C .45–.60 | various | – |

Simulated RT60 is 0.30–0.60 s (dev) and 0.60–1.10 s (eval), with 0–20 ms pre-delay. A/B/C denote wet ranges, not room identities. α is a linear mixing weight; RIR convolution models reverberation and coloration, not complete physical replay.

The evaluation sets contain 102,128 (Clean), 101,897 (Codec), 102,128 (RIR) and 102,002 (Both) trials. Tables 4–6 use the **101,897 source IDs available in all four conditions** (7,284 bona fide, 94,613 spoof). K/U (attack-macro EER) is the equal-weight mean of per-generator EERs over the 6 known / 9 unseen generators, each generator scored against all bona fide trials. K/U refer to exposure in KDFC training; for detectors trained on other sources (Table 5, SpeechFake-KO), they do not mean globally unseen generators.

### Scope and limitations

- The bona fide speech comes from one corpus.
- The codec and RIR ranges define a stress test with controlled exposure. They do not cover all channels or physical replay, and they do not reflect how often each condition occurs in real recordings.
- The equal-budget adaptation changes corpus, language and generator composition together. Its KDFC-domain gains do not establish a causal language effect or general Korean cross-corpus superiority.

---

## Main results

The tables below are the paper tables: attack-macro EER (%) on the common trials. Values recomputed from score files in [`docs/analyses.md`](docs/analyses.md) can differ by 0.01 points because the analysis scripts and the paper tables count a trial at the EER threshold differently (see *Result provenance* under [Reproducing the analyses](#reproducing-the-analyses)).

**In-domain robustness (paper Table 4).** All models are trained on KDFC Clean.

| Model | Clean K | Clean U | Codec K | Codec U | RIR K | RIR U | Both K | Both U |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RawNet2 | 0.27 | 1.84 | 14.84 | 19.17 | 28.97 | 30.91 | 35.97 | 38.11 |
| RawGAT-ST | 0.06 | 2.99 | 8.31 | 15.95 | 32.66 | 35.00 | 34.12 | 36.38 |
| AASIST | 0.06 | 2.11 | 11.66 | 19.06 | 36.79 | 39.05 | 38.51 | 40.98 |
| SSL-AASIST (frozen XLS-R 300M) | 2.00 | 8.29 | 7.26 | 14.80 | 25.34 | 31.03 | 30.33 | 34.80 |

The KDFC-trained SSL-AASIST in Table 4 and the KDFC row of Table 5 come from separate training runs (Table 5 setup: batch 64, mixed precision).

**Cross-domain generalization (paper Table 5).** Frozen SSL-AASIST. KDFC columns are attack-macro EER; external columns are pooled EER. C = Clean, B = Both. The MLAAD model (M0) uses a subset of generators in eight languages (de/en/es/fr/it/pl/ru/uk) with M-AILABS bona fide speech; it does not represent full MLAAD.

| Train | KDFC KC | KDFC KB | KDFC UC | KDFC UB | 19LA | ASV5 | 21DF | ITW |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| KDFC | **2.71** | **34.28** | **10.13** | **38.39** | 8.74 | 22.25 | 16.46 | 22.39 |
| ASVspoof 2019 LA | 29.79 | 49.64 | 32.12 | 47.35 | **4.44** | 18.75 | **8.22** | 27.01 |
| ASVspoof 5 | 28.36 | 51.79 | 30.31 | 50.81 | 24.52 | **9.42** | 33.06 | **12.45** |
| MLAAD subset (8 languages) | 16.23 | 43.26 | 20.01 | 43.25 | 11.77 | 12.19 | 15.95 | 20.07 |

**Equal-budget adaptation (paper Table 6).** Both branches start from M0, reuse 6,000 MLAAD samples and add 6,000 class-balanced samples, either from a multilingual reserve that excludes M0 train/dev source utterances (M+M) or from KDFC Clean training data (M+K). Both use 20 epochs and the final checkpoint. *Aug.* = matched channel augmentation: within each class and data source, 25% of samples receive each of Clean, Codec, RIR and Both, using six conventional codec families and simulated RIRs (no measured evaluation RIRs).

| Model | Aug. | Clean K | Clean U | Codec K | Codec U | RIR K | RIR U | Both K | Both U |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M0 | – | 16.23 | 20.01 | 23.45 | 27.61 | 40.10 | 40.99 | 43.26 | 43.25 |
| M+M | No | 14.91 | 20.11 | 21.54 | 27.40 | 39.30 | **40.54** | 41.98 | 42.68 |
| M+K | No | **9.73** | **15.96** | **17.01** | **23.92** | **38.11** | 40.67 | **41.11** | **42.59** |
| M+M | Yes | 14.82 | 20.78 | 19.72 | 26.81 | 35.55 | **39.45** | 37.38 | 41.39 |
| M+K | Yes | **10.96** | **17.71** | **15.83** | **24.00** | **34.63** | 39.72 | **35.90** | **40.77** |

Bold marks the better of M+M and M+K within each augmentation setting. M+K − M+M differences with speaker-cluster bootstrap 95% CIs (percentage points; * = CI excludes zero):

| Condition | ΔK | ΔU | ΔK (Aug.) | ΔU (Aug.) |
|---|---:|---:|---:|---:|
| Clean | −5.18 [−6.05, −4.36]* | −4.15 [−5.29, −3.15]* | −3.87 [−4.48, −3.30]* | −3.06 [−4.00, −2.28]* |
| Codec | −4.53 [−5.02, −3.89]* | −3.48 [−4.29, −2.61]* | −3.90 [−4.34, −3.41]* | −2.81 [−3.55, −2.03]* |
| RIR | −1.19 [−1.79, −0.56]* | +0.12 [−0.46, +0.79] | −0.93 [−1.43, −0.38]* | +0.27 [−0.36, +0.87] |
| Both | −0.86 [−1.38, −0.37]* | −0.08 [−0.56, +0.49] | −1.47 [−1.83, −1.07]* | −0.62 [−1.20, −0.06]* |

---

## Detailed analyses

The scripts in [`analysis/`](analysis/) recompute the numbers in this section from model score files and evaluation metadata; the score files are not included in this repository. Full tables with short summaries are in [`docs/analyses.md`](docs/analyses.md).

### Per-generator, codec and RIR breakdown

<p align="center"><img src="assets/per_generator_eer.png" width="100%" alt="Heat maps of per-generator EER for the four Table 4 detectors under Clean, Codec, RIR and Both"></p>

Degradation is concentrated in a few codecs, RIR groups and generators:
- **Codec:** for the raw-waveform detectors, pooled EER is highest for Speex, EnCodec and AMR-WB; for SSL-AASIST, EnCodec is highest. AAC, MP3, Opus, Vorbis and DAC stay at 1.6–8.8% pooled EER ([attack × codec](assets/attack_x_codec.png)).
- **RIR:** measured BUT ReverbDB RIRs give 26.7–33.9% pooled EER even in the lowest wet range (A, α = .15–.30), against 4.6–6.1% for the simulated evaluation RIRs (raw-waveform detectors). Measured RIRs are evaluation-only and also differ in α range and filters ([attack × RIR](assets/attack_x_rir.png)).
- **Generators:** across the four Table 4 detectors, the unseen FreeVC and CosyVoice rank among the four highest-EER generators in every condition.

### Errors at a fixed threshold

For each detector, we use the threshold at which its development-set FAR and FRR are equal (or closest), computed from development-set scores of the evaluated checkpoint.

<p align="center"><img src="assets/fixed_threshold_errors.png" width="100%" alt="Bar charts of FRR and known/unseen FAR per condition at the development-set EER threshold"></p>

For the raw-waveform detectors, processing raises the false rejection rate of bona fide speech (FRR) far more than the false acceptance rate of spoofs (FAR): AASIST under Both has an FRR of 62.1% versus a known-attack FAR of 2.8% (FAR is attack-macro). This suggests that these detectors treat codec/RIR artifacts as evidence of spoofing. SSL-AASIST differs: its FAR also rises under RIR and Both (17.6–29.9%).

Training SSL-AASIST on KDFC with channel (codec/RIR) augmentation lowers Both K/U EER from 34.27/38.38% to 22.70/33.25%. Known generators benefit most; unseen generators under RIR and Both stay near 33% ([`results/kdfc_aug_baseline.md`](results/kdfc_aug_baseline.md)).

### Statistical uncertainty

<p align="center"><img src="assets/adaptation_bootstrap_ci.png" width="80%" alt="M+K minus M+M EER differences with 95% CIs for each condition, with and without augmentation"></p>

We resample the 28 evaluation speakers with replacement (B = 2,000). Every bona fide and spoof trial labeled with a drawn speaker enters the replicate, so the CIs account for dependence within speaker labels (for the four generators that do not imitate corpus speakers, the label is not the voice); they describe evaluation uncertainty for fixed trained models.
- M+K − M+M is significant (95% CI excludes zero) in all eight Clean/Codec comparisons (K/U, with and without augmentation).
- For unseen generators, both RIR intervals include zero. Under Both, only the augmented comparison excludes zero (−0.62 points, 95% CI [−1.20, −0.06]). The paper does not claim an adaptation benefit for RIR-U or Both-U.
- Over three training seeds, the seed SD is ≤ 0.21 points, and M+K beats M+M in every seed on Clean and Codec ([`results/seed_sweep.md`](results/seed_sweep.md)).

### Cross-dataset evaluation on SpeechFake-KO

<p align="center"><img src="assets/speechfake_decomposition.png" width="90%" alt="Pooled EER on SpeechFake-KO and on the two class-substituted combinations for each detector"></p>

We evaluate on the Korean subset of [SpeechFake](https://github.com/YMLLG/SpeechFake) (Huang et al., ACL 2025), called SpeechFake-KO here: Common Voice (CV) bona fide speech and 5 generators, without SpeechFake data in training. SeedVC (known), CosyVoice and OpenVoice (unseen) also appear in KDFC. All detectors use the same frozen SSL-AASIST.
- **Single-source training.** The KDFC-only detector gives the lowest SpeechFake-KO EER among single-source detectors (25.6%; ASVspoof 5 31.2%, MLAAD subset 54.8%, ASVspoof 2019 LA 70.1%). This is one external corpus and does not establish general cross-corpus superiority.
- **Class substitution.** Replacing CV bona fide speech with KDFC bona fide speech reduces the KDFC-only detector's EER from 25.6% to 1.7%. At each detector's KDFC Clean EER threshold, most CV bona fide speech is rejected, including by M0, which never saw KDFC (94.9% FRR). CV bona fide speech is the main source of the remaining errors; the paper states this single-corpus limitation (Sec. 4).
- **Equal-budget adaptation.** Without augmentation, M+K had a higher SpeechFake-KO EER than M+M (52.7% vs. 45.2%) and rejected more CV bona fide speech at the respective KDFC thresholds (93.8% vs. 89.6%). With matched channel augmentation, M+K had the lower EER (41.4% vs. 43.0%).

### Silence, signal statistics and perceptual quality

| Check | Main result | Details |
|---|---|---|
| Silence-trimmed retraining (training and evaluation audio trimmed) | Clean-K 0.3–1.7% (raw-waveform), SSL-AASIST 2.00 → 5.29%; Clean-U rises by 0.8–8.0 points. Silence is a partial cue; substantial discriminative information remains after trimming. | [§8](docs/analyses.md#8-silence) |
| Leading-silence-only detector (feature of Müller et al.) | KDFC 26.9% vs. ASVspoof 2019 LA 16.2% EER (FCNN, mean of 4 runs) | [§8](docs/analyses.md#8-silence) |
| [UTMOSv2](https://github.com/sarulab-speech/UTMOSv2) predicted MOS (300 utterances per class; a relative measure for Korean) | Bona fide 2.99; 12 of 15 generators between 2.68 and 3.12. No clear association with Clean EER averaged over the four Table 4 detectors (Spearman ρ = 0.14, p = 0.63). | [§9](docs/analyses.md#9-signal-statistics-and-perceptual-quality) |
| Loudness-normalized evaluation (target −26 LUFS) | Clean EER changes by at most 2.1 points (SSL-AASIST K/U 2.00/8.29 → 4.08/8.49%) | [§9](docs/analyses.md#9-signal-statistics-and-perceptual-quality) |
| Duration, loudness, bandwidth | Per-generator descriptive statistics | [§9](docs/analyses.md#9-signal-statistics-and-perceptual-quality) |
| Class ratio (1:13) | Subsampling spoofs to 1:1 changes the mean pooled EER by ≤ 0.03 points | [§6](docs/analyses.md#6-class-ratio) |

---

## Installation

```bash
git clone https://github.com/phs0507/KDFC.git && cd KDFC
python3.8 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# SSL front-end: fairseq source at the commit used by SSL_Anti-spoofing (no pip install;
# models/SSL_AASIST.py adds external/fairseq to sys.path, or set FAIRSEQ_DIR)
git clone https://github.com/facebookresearch/fairseq.git external/fairseq
git -C external/fairseq checkout a54021305d6b3c4c5959ac9395135f63202db8f1

# XLS-R 300M checkpoint
mkdir -p pretrained && wget -P pretrained https://dl.fbaipublicfiles.com/fairseq/wav2vec/xlsr2_300m.pt
```

Data preparation also needs `ffmpeg` built with `libopus`, `libvorbis`, `libmp3lame`, `libvo_amrwbenc` and `libspeex`. Tested on Ubuntu 20.04, Python 3.8, PyTorch 2.4.1 and CUDA 12.1 with 2× RTX 3090.

---

## Data

### Availability

| Item | Status |
|---|---|
| Code, configuration files, aggregated results | in this repository |
| Utterance lists (file names, splits, attack IDs, codec/RIR settings; no transcripts) | planned |
| Weights of the four Table 4 detectors | [`weights/`](weights/) (see [Pre-trained detectors](#pre-trained-detectors)) |
| Bona fide, spoofed and codec/RIR-processed audio; transcripts | not released |

The source corpus is available from [AI-Hub](https://www.aihub.or.kr/aihubdata/data/view.do?dataSetSn=542) on individual application. AI-Hub limits access to Korean nationals residing in Korea, and the data may not be shared with others or taken abroad, which includes uploading it to overseas cloud or AI services.

With the source corpus and the utterance lists, the bona fide set and its codec/RIR evaluation versions can be rebuilt with the scripts in [`data_prep/`](data_prep/). The development set is rebuilt from its recorded settings with [`data_prep/build_dev.py`](data_prep/build_dev.py), which reads the clean files from `data/KDFC/dev_clean/flac`. Spoofed speech has to be generated again with the [listed generators](#generators); the result will not be identical to the audio used in the paper, so EERs can differ.

### Expected layout

All configs use paths relative to the repository root.

```
data/
├── KDFC/
│   ├── train/flac/            # 66,659 clean
│   ├── dev/flac/              # 23,525 (Clean 60 / Codec 20 / RIR 15 / Both 5 %)
│   ├── eval/flac/             # 102,128 Clean
│   ├── eval_codec/flac/       # 101,897 Codec
│   ├── eval_rir/flac/         # 102,128 RIR
│   ├── eval_both/flac/        # 102,002 Codec → RIR
│   └── INFO/
│       ├── KDFC_{train,dev,eval}_info.txt
│       ├── KDFC_eval_{codec,rir,both}_info.txt
│       └── eval_processing_plan.jsonl   # per-utterance codec, bitrate, RIR type and seed
├── RIR/BUT_ReverbDB/          # only needed to regenerate processed audio
├── ASVspoof2019_LA/  ASVspoof5/  ASVspoof2021_DF/  in_the_wild/   # cross-domain experiments
```

Protocol rows have the form `<speaker> <utterance_id> - <attack_id|-> <bonafide|spoof>`.

---

## Training and evaluation

All commands run from the repository root and write to `exp_result/` with the layout that [`analysis/`](analysis/) reads (see [Reproducing the analyses](#reproducing-the-analyses)). Each detector is evaluated with its best development-set checkpoint (`weights/best.pth` or `best.pt`), except the equal-budget branches, which use the final checkpoint.

### Pre-trained detectors

[`weights/`](weights/) holds the Table 4 detectors, trained on KDFC Clean. The files contain model parameters only.

| File | Used for |
|---|---|
| `RawNet2_best.pth`, `RawGAT-ST_best.pth` | all conditions |
| `AASIST_best.pth` | Codec, RIR, Both |
| `AASIST_swa.pth` | Clean |
| `SSL-AASIST_backend.pth` | all conditions; back-end only (see below) |

**SSL-AASIST needs the XLS-R front-end separately.** `SSL-AASIST_backend.pth` does not include the front-end, which stayed frozen during training and is identical to the public XLS-R 300M checkpoint. Before running it, install fairseq and download `xlsr2_300m.pt` into `pretrained/` as described in [Installation](#installation). The model then takes the front-end from that file and the back-end from `--model_path`. Do not pass `--strict_load`, which expects a full checkpoint.

```bash
python main.py --config config/AASIST.conf --eval --eval_set codec --eval_model_weights weights/AASIST_best.pth \
    --output_dir exp_result/pretrained --experiment_name AASIST
python main_ssl_kdfc.py --config config/ssl_before_silence_trim.conf --eval --eval_name clean \
    --model_path weights/SSL-AASIST_backend.pth --output_dir exp_result/pretrained --experiment_name SSL-AASIST
```

### Training from scratch

**Raw-waveform baselines (Table 4)**

```bash
for m in RawNet2:RawNet2_baseline RawGAT-ST:RawGATST_baseline AASIST:AASIST; do
  name=${m%%:*}; cfg=config/${m##*:}.conf
  python main.py --config $cfg --output_dir exp_result/table4 --experiment_name $name        # train on KDFC Clean
  for s in clean codec rir both dev; do                                                      # dev: for the fixed threshold
    python main.py --config $cfg --eval --eval_set $s --eval_model_weights exp_result/table4/$name/weights/best.pth \
        --output_dir exp_result/table4 --experiment_name $name                               # -> eval_<s>/
  done
done
```

**Frozen SSL-AASIST (Table 4 reference and Table 5)**

```bash
python main_ssl_kdfc.py --config config/ssl_before_silence_trim.conf --output_dir exp_result/table4 --experiment_name SSL-AASIST
for s in clean codec rir both dev; do
  python main_ssl_kdfc.py --config config/ssl_before_silence_trim.conf --eval --eval_name $s \
      --model_path exp_result/table4/SSL-AASIST/weights/best.pth --output_dir exp_result/table4 --experiment_name SSL-AASIST
done

# Table 5: KDFC, ASVspoof 2019 LA and ASVspoof 5 sources (GPU per source) -> exp_result/table5_frozen_ssl/{KDFC,19LA,ASV5}
python run_table5_frozen_ssl.py --datasets config/table5_datasets.json --epochs 100 --batch-size 64 --workers 16 --gpus 0,0,1
```

**Equal-budget adaptation (Table 6)**

```bash
# 1) MLAAD (8 languages) spoofs + M-AILABS bona fide, split by source utterance
python data_prep/prepare_mlaad_binary.py --mlaad-root <MLAAD> --mailabs-root <M-AILABS> \
    --out protocols/MLAAD_8lang_4arch_natural --architecture-profile v3

# 2) M0: frozen SSL-AASIST trained on MLAAD -> exp_result/mlaad_frozen_ssl/MLAAD (also writes the target manifests)
python run_mlaad_frozen_ssl.py --datasets config/mlaad_frozen_datasets.json --epochs 100 --batch-size 64 --workers 16

# 3) M+M / M+K training manifests (6,000 added samples each). The first call lists the held-out MLAAD files
#    of the M+M branch in protocols/equal_budget/reserve_remote_paths.txt; download them from the MLAAD
#    Hugging Face repository, then rerun with --require-reserve-audio.
python data_prep/prepare_equal_budget_adaptation.py --mlaad-root <MLAAD> --mailabs-root <M-AILABS> \
    --m0-train protocols/MLAAD_8lang_4arch_natural/MLAAD_train.csv \
    --m0-dev protocols/MLAAD_8lang_4arch_natural/MLAAD_dev.csv \
    --kdfc-train exp_result/table5_frozen_ssl/manifests/KDFC_train.csv --out protocols/equal_budget

# 4) Adapt both branches from M0 (20 epochs, final checkpoint) -> exp_result/equal_budget/{MplusM,MplusK}
M0=exp_result/mlaad_frozen_ssl
python run_equal_budget_adaptation.py --protocols protocols/equal_budget --target-manifests $M0/manifests \
    --init $M0/MLAAD/best.pt --epochs 20 --batch-size 64 --workers 16 --seed 1234 --out exp_result/equal_budget

# 5) Matched channel augmentation (Aug. rows): Clean/Codec/RIR/Both manifests, then the same adaptation
python data_prep/prepare_channel_aug_adaptation.py --protocols protocols/equal_budget \
    --audio-out data/equal_budget_channel_aug --out protocols/equal_budget_aug --seed 20270920
python run_equal_budget_adaptation.py --protocols protocols/equal_budget_aug --target-manifests $M0/manifests \
    --init $M0/MLAAD/best.pt --epochs 20 --batch-size 64 --workers 16 --seed 1234 --out exp_result/equal_budget_aug \
    --branches MplusM_aug MplusK_aug --targets KDFC_clean KDFC_codec KDFC_rir KDFC_both

# 6) Additional training seeds (seed sweep, run with 12 data-loader workers); seed 1234 is the run above
for seed in 1235 1236; do
  python run_equal_budget_adaptation.py --protocols protocols/equal_budget --target-manifests $M0/manifests \
      --init $M0/MLAAD/best.pt --epochs 20 --batch-size 64 --workers 12 --seed $seed \
      --out exp_result/equal_budget_seed$seed --targets KDFC_clean KDFC_codec KDFC_rir KDFC_both
  python run_equal_budget_adaptation.py --protocols protocols/equal_budget_aug --target-manifests $M0/manifests \
      --init $M0/MLAAD/best.pt --epochs 20 --batch-size 64 --workers 12 --seed $seed \
      --out exp_result/equal_budget_aug_seed$seed --branches MplusM_aug MplusK_aug \
      --targets KDFC_clean KDFC_codec KDFC_rir KDFC_both
done
```

**KDFC-trained SSL-AASIST with channel augmentation**

Uses the six conventional codecs and the training-only simulated RIR cache of step 5 above; no measured RIRs, EnCodec or DAC.

```bash
python data_prep/prepare_kdfc_channel_aug.py --base exp_result/table5_frozen_ssl \
    --rir-cache protocols/equal_budget_aug/sim_rir_train_seed20270920.npz --out exp_result/kdfc_channel_aug
python run_table5_frozen_ssl.py --worker --source KDFC --out exp_result/kdfc_channel_aug --epochs 100 --batch-size 64 --workers 16 --gpu 0
```

**Regenerating processed audio**

```bash
python data_prep/build_eval.py              # Both (codec -> RIR); writes eval_processing_plan.jsonl
python data_prep/build_eval_codec_only.py   # Codec (reuses the plan and seeds)
python data_prep/build_eval_RIR_only.py     # RIR   (reuses the plan and seeds)
```

**Silence-trimmed and loudness-normalized variants**

```bash
# Silence trimming (-45 dBFS, 10-ms blocks): data/KDFC_silence_trim, same layout as data/KDFC; retrain and evaluate
python data_prep/build_silence_trim.py trim
for m in RawNet2:RawNet2_baseline RawGAT-ST:RawGATST_baseline AASIST:AASIST; do
  name=${m%%:*}; cfg=config/${m##*:}.conf; opt="--database_path data/KDFC_silence_trim --output_dir exp_result/silence_trim"
  [ $name = AASIST ] && opt="$opt --batch_size 32"   # batch size of the silence-trimmed AASIST run
  python main.py --config $cfg $opt --experiment_name $name
  for s in clean codec rir both; do
    python main.py --config $cfg $opt --experiment_name $name --eval --eval_set $s \
        --eval_model_weights exp_result/silence_trim/$name/weights/best.pth
  done
done
python main_ssl_kdfc.py --config config/ssl_after_silence_trim.conf --output_dir exp_result/silence_trim --experiment_name SSL-AASIST
for s in clean codec rir both; do
  python main_ssl_kdfc.py --config config/ssl_after_silence_trim.conf --eval --eval_name $s \
      --model_path exp_result/silence_trim/SSL-AASIST/weights/best.pth --output_dir exp_result/silence_trim --experiment_name SSL-AASIST
done

# Loudness normalization of all evaluation audio to -26 LUFS (inference only, Table 4 checkpoints)
python analysis/make_loudnorm_eval.py      # data/KDFC_loudnorm_eval
for m in RawNet2:RawNet2_baseline RawGAT-ST:RawGATST_baseline AASIST:AASIST; do
  name=${m%%:*}
  python main.py --config config/${m##*:}.conf --eval --eval_set clean --database_path data/KDFC_loudnorm_eval \
      --eval_model_weights exp_result/table4/$name/weights/best.pth --output_dir exp_result/loudnorm_eval --experiment_name $name
done
python main_ssl_kdfc.py --config config/ssl_before_silence_trim.conf --eval --eval_name clean \
    --eval_audio_dir data/KDFC_loudnorm_eval/eval/flac --eval_trial_path data/KDFC_loudnorm_eval/INFO/KDFC_eval_info.txt \
    --model_path exp_result/table4/SSL-AASIST/weights/best.pth --output_dir exp_result/loudnorm_eval --experiment_name SSL-AASIST

# Leading-silence-only detector (feature of Müller et al.); needs data/ASVspoof2019_LA or LA19_DATA
python analysis/silence_only_fcnn.py       # -> exp_result/silence_only_fcnn
```

**SpeechFake-KO cross-dataset evaluation**

```bash
python data_prep/prepare_speechfake_ko.py --repo <SpeechFake repo> --audio-root <SpeechFake audio> --out protocols/speechfake_ko
for run in T5_KDFC:table5_frozen_ssl/KDFC/best.pt T5_19LA:table5_frozen_ssl/19LA/best.pt T5_ASV5:table5_frozen_ssl/ASV5/best.pt \
           M0:mlaad_frozen_ssl/MLAAD/best.pt MplusM:equal_budget/MplusM/final.pt MplusK:equal_budget/MplusK/final.pt \
           MplusM_aug:equal_budget_aug/MplusM_aug/final.pt MplusK_aug:equal_budget_aug/MplusK_aug/final.pt; do
  python eval_speechfake_ko.py --manifest protocols/speechfake_ko/SpeechFake_KO_eval.csv --name ${run%%:*} \
      --checkpoint exp_result/${run##*:} --ssl pretrained/xlsr2_300m.pt --gpu 0 --out exp_result/speechfake_ko
done
```

---

## Reproducing the analyses

The analyses run in three stages; each stage needs the outputs of the previous one.

| Stage | Needs | Commands |
|---|---|---|
| (a) Figures | `results/*.json` (in this repository) | `python analysis/make_figures.py` |
| (b) Statistics from scores | score files under `exp_result/`, `data/KDFC/INFO/eval_processing_plan.jsonl` | see below |
| (c) Training and inference | audio and external corpora | [Training and evaluation](#training-and-evaluation) |

```bash
python analysis/breakdown.py            # per-generator, attack×codec/RIR, fixed threshold, class ratio; writes results/cohort_scores.npz
python analysis/speaker_bootstrap.py    # speaker-cluster bootstrap CIs (needs cohort_scores.npz)
python analysis/silence_trim_compare.py # silence-trimmed retraining (needs cohort_scores.npz)
python analysis/silence_gbdt.py         # leading-silence-only GBDT/kNN (needs exp_result/silence_only_fcnn)
python analysis/quality_features.py     # duration, loudness, bandwidth and silence statistics (reads audio)
python analysis/utmos_eval.py           # UTMOSv2 on 300 utterances per class (separate environment, below)
python analysis/post_experiments.py speechfake seeds loudnorm utmos aug
python analysis/make_figures.py
python tests/test_eer.py                # EER/FAR/FRR conventions on synthetic scores
```

Every script stops with the list of missing inputs; `post_experiments.py --allow-partial` aggregates only what is present. The scripts also check that the common cohort has 101,897 trials (7,284 bona fide); set `KDFC_EXPECT_COHORT=0` to analyse another subset, such as a rebuilt set with fewer generators. Set `KDFC_DATA` (default `data/KDFC`) and `KDFC_EXP_ROOT` (directory that contains `exp_result/`) if your layout differs.

UTMOSv2 needs its own environment (Python 3.10; the UTMOSv2 code at commit `cc2700d`, installed with `pip install git+https://github.com/sarulab-speech/UTMOSv2.git@cc2700db57bb83ee13dc31ebe1b868c254e15d09`).

<details>
<summary>Result provenance</summary>

| Item | Value |
|---|---|
| Trials | 101,897 source IDs present in all four conditions (7,284 bona fide, 94,613 spoof); silence-trim comparison: 101,876 |
| EER | Threshold sweep over observed scores, higher score = bona fide ([`analysis/common.py`](analysis/common.py)). The paper tables use the ASVspoof DET scorer ([`evaluation.py`](evaluation.py)); the two count a trial at the threshold differently, so recomputed values can differ from the paper by 0.01 points. |
| Attack-macro K/U | Mean of per-generator EERs over the 6 known / 9 unseen generators, each against all bona fide trials |
| Checkpoints | Best development-set EER (Tables 4 and 5, M0); final checkpoint after 20 epochs (equal-budget branches). Exception: the AASIST Clean column of Table 4 was scored with the SWA-averaged weights that `main.py` saves at the end of training (`swa.pth`; K/U 0.06/2.11). Scoring `best.pth`, as in the commands above, gives 0.01/1.37. The analyses use the same score files as the paper. |
| Seeds | 1234 for all runs; 1235 and 1236 for the equal-budget seed sweep |
| Bootstrap | 28 evaluation speakers resampled with replacement, B = 2,000; the same draws are used for both systems of a paired difference |
| Fixed threshold | Development-set EER threshold of the evaluated checkpoint: `eval_dev` scores of `best.pth`. During training, `metrics/dev_score.txt` is overwritten every epoch; `metrics/best_dev_score.txt` keeps the scores of the selected checkpoint. |

</details>

---

## Issues and corrections

If you find errors in the protocols, labels, code or reported numbers, please open a [GitHub issue](https://github.com/phs0507/KDFC/issues). Confirmed corrections will be listed in this README.

---

## Citation

```bibtex
@inproceedings{park2027kdfc,
  title     = {{KDFC}: A Korean Deepfake Speech Dataset with Utterance-Paired Codec and {RIR} Conditions},
  author    = {Park, Hyeseong and Kim, Donghee and Jung, Bongsu and Yoon, Ki-mu and Kim, Wooil},
  booktitle = {Proc. IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  year      = {2027},
  note      = {under review}
}
```

## Acknowledgements

This work was supported by a KOITA grant funded by MSIT (KOITA 20250002-38).

The bona fide speech is derived from the AI-Hub dataset *다화자 음성합성 데이터*. 이 데이터는 한국지능정보사회진흥원의 사업결과입니다 (it is a product of a National Information Society Agency (NIA) project).

Code and tools used, with the versions in this work:

| Component | Use | Version |
|---|---|---|
| [AASIST](https://github.com/clovaai/aasist/tree/a04c9863f63d44471dde8a6abcb3b082b07cd1d1) | AASIST baseline and training code (MIT, NAVER Corp.) | commit `a04c986` |
| [RawNet2 baseline](https://github.com/asvspoof-challenge/2021/tree/main/LA/Baseline-RawNet2) | RawNet2 model | ASVspoof 2021 LA baseline |
| [RawGAT-ST](https://github.com/eurecom-asp/RawGAT-ST-antispoofing) | RawGAT-ST model | – |
| [SSL_Anti-spoofing](https://github.com/TakHemlata/SSL_Anti-spoofing/tree/4acaa61dcef5f7610f43aa4d0b29c4559b970cd2) | SSL-AASIST model (MIT) | commit `4acaa61` |
| [fairseq](https://github.com/facebookresearch/fairseq/tree/a54021305d6b3c4c5959ac9395135f63202db8f1) | XLS-R 300M front-end (MIT) | commit `a540213` |
| [EnCodec](https://github.com/facebookresearch/encodec/tree/v0.1.1) | neural codec (24 kHz model) | v0.1.1 |
| [DAC](https://github.com/descriptinc/descript-audio-codec/tree/1.0.0) | neural codec (16 kHz model, 8 kbps) | 1.0.0 |
| [rir-generator](https://github.com/audiolabs/rir-generator/tree/v0.3.0) | simulated RIRs | v0.3.0 |
| [BUT ReverbDB](https://speech.fit.vut.cz/software/but-speech-fit-reverb-database) | measured RIRs (CC BY 4.0) | – |
| [Faster-Whisper](https://github.com/SYSTRAN/faster-whisper) | CER filtering (large-v2) | – |
| [UTMOSv2](https://github.com/sarulab-speech/UTMOSv2/tree/cc2700db57bb83ee13dc31ebe1b868c254e15d09) | predicted MOS (default pretrained model) | commit `cc2700d` |

## License

The code is released under the MIT license. Files derived from AASIST and SSL_Anti-spoofing keep their original notices ([`NOTICE`](NOTICE), [`LICENSE.AASIST`](LICENSE.AASIST), [`LICENSE.SSL_Anti-spoofing`](LICENSE.SSL_Anti-spoofing)). One exception to the MIT license: the EER and t-DCF functions in [`evaluation.py`](evaluation.py) (`compute_det_curve`, `compute_eer`, `compute_tDCF` and `obtain_asv_error_rates`) come from the [ASVspoof 2019 t-DCF package](https://www.asvspoof.org/resources/tDCF_python_v2.zip) and are under the [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) license. The license does not cover the AI-Hub data, which is subject to AI-Hub's terms of use.
