# KDFC: A Korean Deepfake Speech Dataset with Utterance-Paired Codec and RIR Conditions

**Hyeseong Park, Donghee Kim, Bongsu Jung, Ki-mu Yoon, Wooil Kim**
Incheon National University

![ICASSP 2027](https://img.shields.io/badge/ICASSP-2027%20(under%20review)-blue)
![Code license](https://img.shields.io/badge/code-MIT-green)
![Data](https://img.shields.io/badge/data-release%20pending%20approval-lightgrey)

Official code, protocols and analysis results for **KDFC**, a Korean speech deepfake detection dataset.

<p align="center"><img src="assets/kdfc_overview.png" width="520"></p>

- **15 generators:** 9 open-source TTS, 4 open-source VC and 2 commercial TTS APIs. Six generators are *known* (seen in training); nine are *unseen* (evaluation only).
- **Disjoint splits:** 70 speakers (35 female, 35 male) from a Korean multi-speaker TTS corpus ([AI-Hub](https://www.aihub.or.kr/aihubdata/data/view.do?dataSetSn=542)) are split into train/dev/eval groups of 30/12/28, with no shared speakers or transcripts. All audio is 16-kHz mono FLAC.
- **Utterance-paired evaluation:** every evaluation utterance exists as **Clean**, **Codec**, **RIR** and **Both** (codec→RIR) versions. Both bona fide and spoof utterances are processed.

> **Data availability.** The bona fide speech comes from the AI-Hub *다화자 음성합성 데이터* corpus. Redistribution requires approval from NIA (National Information Society Agency) and the data provider, which we have requested. Until then, this repository releases code, configuration files and aggregated results. Audio, utterance-level protocols and model checkpoints will be published on Hugging Face after approval; see [Data](#data).

---

## Contents

1. [Dataset](#dataset)
2. [Main results](#main-results)
3. [Detailed analyses](#detailed-analyses)
4. [Installation](#installation)
5. [Data](#data)
6. [Training and evaluation](#training-and-evaluation)
7. [Reproducing the analyses](#reproducing-the-analyses)
8. [Citation](#citation) · [Acknowledgements](#acknowledgements) · [License](#license)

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

\* Commercial APIs. Their outputs are **not** redistributed; see [Data](#data).

<details>
<summary>Code versions and checkpoints used for generation</summary>

| Generator | Group | Type | Code (commit) | Checkpoint / model |
|---|---|---|---|---|
| GPT-SoVITS | known | TTS | [RVC-Boss/GPT-SoVITS](https://github.com/RVC-Boss/GPT-SoVITS/tree/c767f0b83b998e996a4d230d86da575a03f54a3f) `c767f0b` | v2Pro pretrained (`s1v3.ckpt`, `s2Gv2Pro.pth`) |
| XTTS | known | TTS | [coqui-ai/TTS](https://github.com/coqui-ai/TTS) | `xtts_v2` |
| Zonos | known | TTS | [Zyphra/Zonos](https://github.com/Zyphra/Zonos/tree/bc40d98e1e1ab54fc65c483be127a90e3c7c0645) `bc40d98` | `Zyphra/Zonos-v0.1-transformer` |
| Fish-Speech | known | TTS | [fishaudio/fish-speech](https://github.com/fishaudio/fish-speech/tree/d3df50503b36314a964f66cac1af1e19e95bcfa3) `d3df505` | `openaudio-s1-mini` |
| RVC | known | VC | [RVC-Project/Retrieval-based-Voice-Conversion-WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/tree/7ef19867780cf703841ebafb565a4e47d1ea86ff) `7ef1986` | v2, 48 kHz, RMVPE F0; one model per source speaker, fine-tuned from `pretrained_v2/f0G48k` for 120 epochs |
| SeedVC | known | VC | [Plachtaa/seed-vc](https://github.com/Plachtaa/seed-vc/tree/51383efd921027683c89e5348211d93ff12ac2a8) `51383ef` | Seed-VC v2 (`v2/cfm_small.pth`, `v2/ar_base.pth`) |
| OpenVoice | unseen | TTS | [myshell-ai/OpenVoice](https://github.com/myshell-ai/OpenVoice/tree/74a1d147b17a8c3092dd5430504bd83ef6c7eb23) `74a1d14` | OpenVoice V2 (`checkpoints_v2`, Korean base speaker `kr`) |
| Chatterbox | unseen | TTS | [resemble-ai/chatterbox](https://github.com/resemble-ai/chatterbox/tree/ed27b95ee46b95be201147bafe5ca85ac57ac4f2) `ed27b95` | Chatterbox Multilingual |
| CosyVoice | unseen | TTS | [FunAudioLLM/CosyVoice](https://github.com/FunAudioLLM/CosyVoice/tree/e15222b17cb0c48c810a0b014405c1a42f3a080c) `e15222b` | `Fun-CosyVoice3-0.5B` |
| FreeVC | unseen | VC | [OlaWod/FreeVC](https://github.com/OlaWod/FreeVC/tree/60032a7b1b030831ae17a4b6959656d88df6cc9c) `60032a7` | `freevc.pth` (official) |
| Diff-HierVC | unseen | VC | [hayeong0/Diff-HierVC](https://github.com/hayeong0/Diff-HierVC/tree/3ed2253cbe5bdd13f3934eae7e40ab5102ab2bde) `3ed2253` | `model_diffhier.pth` + BigVGAN vocoder (official) |
| Tacotron2 | unseen | TTS | [NVIDIA/tacotron2](https://github.com/NVIDIA/tacotron2) | Tacotron2 + WaveGlow, fine-tuned on Korean speech |
| SuperTonic | unseen | TTS | [supertone-inc/supertonic](https://github.com/supertone-inc/supertonic/tree/6fc89ea89eb29defb0ff2230b77c5a519acfe2a9) `6fc89ea` | Supertonic v2 (ONNX) |
| ElevenLabs\* | unseen | TTS (API) | [elevenlabs-python v2.34.0](https://github.com/elevenlabs/elevenlabs-python/tree/v2.34.0) | `eleven_multilingual_v2` |
| Typecast\* | unseen | TTS (API) | [typecast-python 0.1.5](https://pypi.org/project/typecast-python/0.1.5/) ([source](https://github.com/neosapience/typecast-sdk/tree/main/typecast-python)) | `ssfm-v21` (5 voices), `ssfm-v30` (5 voices) |

</details>

All synthesized speech was filtered by character error rate ([Faster-Whisper](https://github.com/SYSTRAN/faster-whisper) large-v2, CER ≤ 15%). Neither class was silence-trimmed or loudness-normalized.

**Labels.** Labels describe authenticity *before* processing: bona fide speech keeps its bona fide label after codec (including neural-codec) or RIR processing. This differs from CodecFake, which treats codec resynthesis itself as a spoof source.

### Processing conditions

The development set assigns each utterance to one condition (Clean 60%, Codec 20%, RIR 15%, Both 5%). The evaluation set provides all four paired versions of every utterance. Each evaluation utterance is assigned one codec configuration and one RIR, and codec assignments are balanced within each attack group, including bona fide. Both applies the codec before RIR convolution; the Codec and RIR versions reuse the same plan and seeds. RIR outputs are cropped to the input length and peak-limited for storage.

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

All KDFC tables use the **101,897 common trials** (7,284 bona fide) that exist in all four conditions. K/U is the equal-weight mean of attack-specific EERs over the 6 known / 9 unseen generators. Each attack is scored against all bona fide trials. K/U refer to exposure in KDFC training; for detectors trained on other sources (Table 5, SpeechFake-KO), they do not mean globally unseen generators.

### Scope and limitations

- The bona fide speech comes from one corpus.
- The codec and RIR ranges define a stress test with controlled exposure. They do not cover all channels or physical replay, and they do not reflect how often each condition occurs in real recordings.
- The equal-budget adaptation changes corpus, language and generator composition together. Its KDFC-domain gains do not establish a causal language effect or general Korean cross-corpus superiority.

---

## Main results

The tables below report attack-macro EER (%) on the common trials. Brackets in the last row of the Table 6 block are speaker-cluster bootstrap 95% CIs ([details](docs/analyses.md#7-statistical-uncertainty)). Values recomputed from score files in [`docs/analyses.md`](docs/analyses.md) can differ from the paper tables by 0.01 because of rounding.

**In-domain robustness (paper Table 4).** All models are trained on KDFC Clean.

| Model | Clean K | Clean U | Codec K | Codec U | RIR K | RIR U | Both K | Both U |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RawNet2 | 0.27 | 1.84 | 14.84 | 19.17 | 28.97 | 30.91 | 35.97 | 38.11 |
| RawGAT-ST | 0.06 | 2.99 | 8.31 | 15.95 | 32.66 | 35.00 | 34.12 | 36.38 |
| AASIST | 0.06 | 2.11 | 11.66 | 19.06 | 36.79 | 39.05 | 38.51 | 40.98 |
| SSL-AASIST (frozen XLS-R 300M) | 2.00 | 8.29 | 7.26 | 14.80 | 25.34 | 31.03 | 30.33 | 34.80 |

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
| M+K − M+M | No | −5.18 [−6.1, −4.4] | −4.15 [−5.3, −3.1] | −4.53 [−5.0, −3.9] | −3.48 [−4.3, −2.6] | −1.19 [−1.8, −0.6] | +0.12 [−0.5, +0.8] | −0.86 [−1.4, −0.4] | −0.08 [−0.6, +0.5] |

---

## Detailed analyses

The scripts in [`analysis/`](analysis/) recompute every number in this section from model score files, which will be released with the checkpoints. Full tables, with an explanation of each, are in [`docs/analyses.md`](docs/analyses.md).

### Per-generator, codec and RIR breakdown

<p align="center"><img src="assets/per_generator_eer.png" width="100%"></p>

Degradation is concentrated in a few codecs, room responses and generators:
- **Codec:** most codec errors come from Speex, EnCodec and AMR-WB. The other codecs (AAC, MP3, Opus, Vorbis, DAC) stay at about 2–9% pooled EER.
- **RIR:** measured BUT RIRs raise pooled EER to 27–34% even in the mildest wet range (A), far above simulated evaluation RIRs for the raw-waveform models (4.6–6.1%).
- **Generators:** the unseen FreeVC and CosyVoice are among the hardest generators in every condition (top four for every model).

<p align="center"><img src="assets/attack_x_codec.png" width="100%"></p>
<p align="center"><img src="assets/attack_x_rir.png" width="100%"></p>

### Errors at a fixed threshold

The threshold is fixed at each model's development-set EER, so it is set without access to evaluation data.

<p align="center"><img src="assets/fixed_threshold_errors.png" width="100%"></p>

Processing raises the false rejection rate of bona fide speech (**FRR**) far more than the false acceptance rate of spoofs (FAR): AASIST under Both has an FRR of 60.6% versus a known-attack FAR of 3.8%. This suggests that the raw-waveform detectors treat codec/RIR artifacts as evidence of spoofing. SSL-AASIST also has a higher FAR under RIR and Both (21–34%).

Training SSL-AASIST on KDFC with channel (codec/RIR) augmentation lowers Both K/U EER from 34.27/38.38% to 22.70/33.25%. Known generators benefit most; unseen generators under RIR and Both stay near 33% ([`results/kdfc_aug_baseline.md`](results/kdfc_aug_baseline.md)).

### Statistical uncertainty

<p align="center"><img src="assets/adaptation_bootstrap_ci.png" width="80%"></p>

We resample the 28 evaluation speakers with replacement (B=2000). Every bona fide trial of a drawn speaker and every spoof that targets that speaker enters the replicate, so the CIs account for within-speaker dependence.
- The KDFC adaptation benefit (M+K − M+M) on Clean and Codec is significant (95% CI excludes zero) in all eight comparisons (K/U × Clean/Codec × with and without augmentation).
- Differences on RIR-U and Both-U are not significant, and the paper does not claim them.
- Over three training seeds, the seed SD is ≤ 0.21 points, and M+K beats M+M in every seed on Clean and Codec ([`results/seed_sweep.md`](results/seed_sweep.md)).

### Cross-dataset evaluation on SpeechFake-KO

<p align="center"><img src="assets/speechfake_decomposition.png" width="90%"></p>

We evaluate on the Korean subset of [SpeechFake](https://github.com/YMLLG/SpeechFake) (Huang et al., ACL 2025; Common Voice bona fide speech + 5 generators) without using any SpeechFake data in training (cross-dataset evaluation). All detectors use the same frozen SSL-AASIST.
- **Single-source training.** The KDFC-only detector gives the lowest SpeechFake-KO EER (25.6%) among single-source detectors: ASVspoof 5 31.2%, multilingual MLAAD 54.8%, ASVspoof 2019 LA 70.1%. This is a single external corpus and does not establish general cross-corpus superiority.
- **Bona fide side.** Swapping KDFC data in one class at a time identifies Common Voice bona fide speech as the main source of the remaining errors. SpeechFake spoofs stay detectable against KDFC bona fide speech (1.7–12.6% for KDFC- and MLAAD-based models), while Common Voice bona fide speech is largely rejected at the KDFC threshold, even by models that never saw KDFC (MLAAD M0: 94.9% rejected). The paper states this single-corpus limitation (Sec. 4).
- **Equal-budget adaptation.** Without augmentation, M+K trails M+M (52.7 vs. 45.2%) because it rejects more Common Voice bona fide speech, while detecting SpeechFake spoofs better (9.8 vs. 12.6%). With matched channel augmentation, M+K is better (41.4 vs. 43.0%).

Details: [`docs/analyses.md`](docs/analyses.md#10-independent-korean-corpus-speechfake-ko).

### Silence, signal statistics and perceptual quality

| Check | Result |
|---|---|
| Silence-trimmed retraining (train and eval trimmed) | Clean K stays at 0.3–1.7% for the raw-waveform models and 5.3% for SSL-AASIST (from 2.0%). Clean U rises (AASIST 2.11 → 4.47%, RawNet2 1.84 → 9.83%, SSL-AASIST 8.29 → 11.67%). Silence is a partial cue; substantial discriminative information remains after trimming. |
| Leading-silence-only detector (feature of Müller et al., as in the paper) | KDFC 26.9% vs. ASVspoof 2019 LA 16.2% pooled EER |
| [UTMOSv2](https://github.com/sarulab-speech/UTMOSv2) MOS predictor (300 utterances per class; trained on English/Japanese ratings, so a relative measure here) | Bona fide 2.99. 12 of 15 generators fall within 2.68–3.12. Generator MOS shows no clear correlation with EER (Spearman ρ = 0.14, p = .63). |
| Duration, loudness, bandwidth | Per-generator statistics: [`docs/analyses.md`](docs/analyses.md#9-duration-loudness-bandwidth-and-perceptual-quality). Evaluating on loudness-normalized audio (−26 LUFS) changes Clean EER by at most 2.1 points (SSL-AASIST K/U 2.00/8.29 → 4.08/8.49), so level differences are not a major cue. |
| Class ratio (1:13) | Subsampling spoofs to 1:1 changes pooled EER by ≤ 0.3 points. EER is ratio-invariant; pooled vs. macro differences come from attack composition. |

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

### Download

To be announced on Hugging Face after redistribution approval. Commercial-API outputs (ElevenLabs, Typecast) are excluded from the public release.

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

**Raw-waveform baselines (Table 4)**

```bash
python main.py --config config/AASIST.conf                       # train on KDFC Clean
for s in clean codec rir both; do
  python main.py --config config/AASIST.conf --eval --eval_set $s
done
```

Use `config/RawNet2_baseline.conf` and `config/RawGATST_baseline.conf` for the other two models.

**Frozen SSL-AASIST: in-domain and cross-domain (Table 5)**

```bash
python main_ssl_kdfc.py --config config/ssl_before_silence_trim.conf
python run_table5_frozen_ssl.py --datasets config/table5_datasets.json --epochs 100 --batch-size 64 \
    --gpus 0,0,1   # GPU for each training source: KDFC, ASVspoof 2019 LA, ASVspoof 5
```

**Equal-budget adaptation (Table 6)**

```bash
# 1) MLAAD (8 languages) spoofs + M-AILABS bona fide, split by source utterance
python data_prep/prepare_mlaad_binary.py --mlaad-root <MLAAD> --mailabs-root <M-AILABS> \
    --out protocols/MLAAD_8lang_4arch_natural --architecture-profile v3

# 2) M0: frozen SSL-AASIST trained on MLAAD; also writes KDFC/external target manifests
python run_mlaad_frozen_ssl.py --datasets config/mlaad_frozen_datasets.json \
    --out exp_result/Table5_MLAAD_frozen_bs64_w16 --epochs 100 --batch-size 64

# 3) Equal-budget M+M / M+K training manifests (6,000 added samples each).
#    KDFC_train.csv is written by run_table5_frozen_ssl.py (see above).
#    The first call lists the held-out MLAAD files for the M+M branch in reserve_remote_paths.txt;
#    download them from the MLAAD Hugging Face repository, then rerun with --require-reserve-audio.
python data_prep/prepare_equal_budget_adaptation.py --mlaad-root <MLAAD> --mailabs-root <M-AILABS> \
    --m0-train protocols/MLAAD_8lang_4arch_natural/MLAAD_train.csv \
    --m0-dev protocols/MLAAD_8lang_4arch_natural/MLAAD_dev.csv \
    --kdfc-train exp_result/Table5_frozen_SSL/manifests/KDFC_train.csv --out protocols/equal_budget

# 4) Adapt both branches from M0 (20 epochs, final checkpoint)
python run_equal_budget_adaptation.py --protocols protocols/equal_budget \
    --target-manifests exp_result/Table5_MLAAD_frozen_bs64_w16/manifests \
    --init exp_result/Table5_MLAAD_frozen_bs64_w16/MLAAD/best.pt --epochs 20 --batch-size 64
```

**Regenerating processed audio**

```bash
python data_prep/build_eval.py              # Both (codec → RIR); writes eval_processing_plan.jsonl
python data_prep/build_eval_codec_only.py   # Codec (reuses the plan and seeds)
python data_prep/build_eval_RIR_only.py     # RIR   (reuses the plan and seeds)
```

**Silence-trimmed and loudness-normalized variants**

```bash
python data_prep/build_silence_trim.py trim    # data/KDFC_silence_trim (same layout as data/KDFC; −45 dBFS, 10-ms blocks)
python main.py --config config/AASIST.conf     # retrain with "database_path": "data/KDFC_silence_trim/"
python main_ssl_kdfc.py --config config/ssl_after_silence_trim.conf
python analysis/make_loudnorm_eval.py          # data/KDFC_loudnorm_eval: all evaluation audio at −26 LUFS
```

---

## Reproducing the analyses

```bash
python analysis/breakdown.py          # per-generator, attack×codec, attack×RIR, fixed threshold, class ratio
python analysis/speaker_bootstrap.py  # speaker-cluster bootstrap CIs
python analysis/quality_features.py   # duration, loudness, bandwidth, silence statistics
python analysis/silence_trim_compare.py
python analysis/post_experiments.py speechfake seeds loudnorm utmos aug
python analysis/make_figures.py       # figures in assets/
```

Set `KDFC_DATA` (default `data/KDFC`) and `KDFC_EXP_ROOT` (directory containing `exp_result/`) when your layout differs.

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

The code is released under the MIT license. Files derived from AASIST and SSL_Anti-spoofing keep their original notices ([`NOTICE`](NOTICE), [`LICENSE.AASIST`](LICENSE.AASIST), [`LICENSE.SSL_Anti-spoofing`](LICENSE.SSL_Anti-spoofing)). The dataset license will be announced with the data release. Generated speech is subject to the terms of the respective generator licenses, which will be listed with the data release.
