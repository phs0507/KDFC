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

> **Data availability.** AI-Hub does not allow redistribution of the source corpus or of data derived from it, so **KDFC audio is not released**. This repository provides code, detector weights and aggregated results; see [Data](#data).

---

## Contents

1. [Dataset](#dataset)
2. [Main results](#main-results)
3. [Detailed analyses](#detailed-analyses)
4. [Installation](#installation)
5. [Data](#data)
6. [Training and evaluation](#training-and-evaluation)
7. [Issues and corrections](#issues-and-corrections) · [Citation](#citation) · [Acknowledgements](#acknowledgements) · [License](#license)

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

The tables below are the paper tables: attack-macro EER (%) on the common trials. Values recomputed from score files in [`docs/analyses.md`](docs/analyses.md) can differ by 0.01 pp because the analysis scripts and the paper tables count a trial at the EER threshold differently (see [result provenance](docs/reproduce.md#result-provenance)).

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

Bold marks the better of M+M and M+K within each augmentation setting. Confidence intervals for M+K − M+M are in [`docs/analyses.md` §7](docs/analyses.md#7-statistical-uncertainty).

---

## Detailed analyses

Full tables and figures are in [`docs/analyses.md`](docs/analyses.md).

- **Out-of-corpus generalization.** On SpeechFake-KO, the KDFC-only detector has the lowest EER among single-source detectors (25.6%). Class-wise substitution with KDFC data suggests that Common Voice bona fide speech is a major contributor to the remaining errors. This is one external corpus and does not establish general cross-corpus superiority ([§10](docs/analyses.md#10-cross-dataset-evaluation-on-speechfake-ko)).
- **Statistical reliability.** With a speaker-cluster bootstrap, M+K − M+M is significant in all eight Clean/Codec comparisons, e.g., Clean-K: −5.18 pp (95% CI: [−6.1, −4.4]); for unseen generators under RIR it is not ([§7](docs/analyses.md#7-statistical-uncertainty)).
- **Fine-grained analysis.** For the raw-waveform detectors, codec-induced degradation is mainly attributable to Speex, EnCodec, and AMR-WB, and measured RIRs give 26.7–33.9% EER even in the lowest wet range, against 4.6–6.1% for simulated RIRs. Unseen FreeVC and CosyVoice are among the four hardest generators in every condition ([§1–4](docs/analyses.md#1-per-generator-eer)). At a fixed threshold, processing raises the raw-waveform detectors' false rejections far more than false acceptances (AASIST, Both: FRR 62.1% vs. known-attack FAR 2.8%) ([§5](docs/analyses.md#5-errors-at-a-fixed-threshold)).
- **Shortcut cues.** Detectors partially rely on silence cues but retain substantial discriminative ability after trimming: Clean-K EER is 0.3–1.7% for the raw-waveform detectors and 5.29% for SSL-AASIST (from 2.00%). Loudness normalization changes Clean EER by at most 2.1 pp ([§8](docs/analyses.md#8-silence), [§9](docs/analyses.md#9-signal-statistics-and-perceptual-quality)).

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

### Training and reproduction

Training commands for all paper tables, the additional experiments and the analysis scripts are in [`docs/reproduce.md`](docs/reproduce.md), together with result provenance (checkpoints, seeds, thresholds).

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

The detectors build on [AASIST](https://github.com/clovaai/aasist), the [ASVspoof 2021 RawNet2 baseline](https://github.com/asvspoof-challenge/2021/tree/main/LA/Baseline-RawNet2), [RawGAT-ST](https://github.com/eurecom-asp/RawGAT-ST-antispoofing), [SSL_Anti-spoofing](https://github.com/TakHemlata/SSL_Anti-spoofing) and [fairseq](https://github.com/facebookresearch/fairseq). Measured RIRs come from [BUT ReverbDB](https://speech.fit.vut.cz/software/but-speech-fit-reverb-database) (CC BY 4.0). All tools and versions are listed in [`docs/reproduce.md`](docs/reproduce.md#tools-and-versions).

## License

The code is released under the MIT license. Files derived from AASIST and SSL_Anti-spoofing keep their original notices ([`NOTICE`](NOTICE), [`LICENSE.AASIST`](LICENSE.AASIST), [`LICENSE.SSL_Anti-spoofing`](LICENSE.SSL_Anti-spoofing)). One exception to the MIT license: the EER and t-DCF functions in [`evaluation.py`](evaluation.py) (`compute_det_curve`, `compute_eer`, `compute_tDCF` and `obtain_asv_error_rates`) come from the [ASVspoof 2019 t-DCF package](https://www.asvspoof.org/resources/tDCF_python_v2.zip) and are under the [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) license. The license does not cover the AI-Hub data, which is subject to AI-Hub's terms of use.
