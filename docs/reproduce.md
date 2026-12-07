# Training and reproduction

Part of the [KDFC repository](../README.md). Install the environment and prepare the data as described there.

1. [Training and evaluation](#training-and-evaluation)
2. [Reproducing the analyses](#reproducing-the-analyses)
3. [Result provenance](#result-provenance)
4. [Tools and versions](#tools-and-versions)

## Training and evaluation

All commands run from the repository root and write to `exp_result/` with the layout that [`analysis/`](../analysis/) reads (see [Reproducing the analyses](#reproducing-the-analyses)). Each detector is evaluated with its best development-set checkpoint (`weights/best.pth` or `best.pt`), except the equal-budget branches, which use the final checkpoint.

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

## Result provenance

| Item | Value |
|---|---|
| Trials | 101,897 source IDs present in all four conditions (7,284 bona fide, 94,613 spoof); silence-trim comparison: 101,876 |
| EER | Threshold sweep over observed scores, higher score = bona fide ([`analysis/common.py`](../analysis/common.py)). The paper tables use the ASVspoof DET scorer ([`evaluation.py`](../evaluation.py)); the two count a trial at the threshold differently, so recomputed values can differ from the paper by 0.01 points. |
| Attack-macro K/U | Mean of per-generator EERs over the 6 known / 9 unseen generators, each against all bona fide trials |
| Checkpoints | Best development-set EER (Tables 4 and 5, M0); final checkpoint after 20 epochs (equal-budget branches). Exception: the AASIST Clean column of Table 4 was scored with the SWA-averaged weights that `main.py` saves at the end of training (`swa.pth`; K/U 0.06/2.11). Scoring `best.pth`, as in the commands above, gives 0.01/1.37. The analyses use the same score files as the paper. |
| Seeds | 1234 for all runs; 1235 and 1236 for the equal-budget seed sweep |
| Bootstrap | 28 evaluation speakers resampled with replacement, B = 2,000; the same draws are used for both systems of a paired difference |
| Fixed threshold | Development-set EER threshold of the evaluated checkpoint: `eval_dev` scores of `best.pth`. During training, `metrics/dev_score.txt` is overwritten every epoch; `metrics/best_dev_score.txt` keeps the scores of the selected checkpoint. |


## Tools and versions

Versions used in this work:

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
