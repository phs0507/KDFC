#!/usr/bin/env python3
"""Aggregate the rebuttal experiments that need new inference/training.

  speechfake : SpeechFake-KO cross-dataset evaluation, decomposed into bona fide-side vs spoof-side shift
  seeds      : Table 6 adaptation over seeds {1234, 1235, 1236}
  loudnorm   : Table 4 models on loudness-normalized clean eval vs original clean
  utmos      : UTMOSv2 per class
  aug        : KDFC-trained SSL-AASIST with channel augmentation vs without (Table 5 KDFC run)
Run: python post_experiments.py [speechfake|seeds|loudnorm|utmos|aug ...]
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import (CONDS, KNOWN, OUT, RES, UNSEEN, Cohort, eer, load_meta, md_table, nice, read_csv,
                    read_txt)

SF = RES / "SpeechFake_KO_zero_shot"
SF_MODELS = {  # name -> KDFC clean score csv of the same checkpoint
    "T5_KDFC": RES / "Table5_frozen_bs64_w16/KDFC/KDFC_clean_scores.csv",
    "T5_19LA": RES / "Table5_frozen_bs64_w16/19LA/KDFC_clean_scores.csv",
    "T5_ASV5": RES / "Table5_frozen_bs64_w16/ASV5/KDFC_clean_scores.csv",
    "M0": RES / "Table5_MLAAD_frozen_bs64_w16/MLAAD/KDFC_clean_scores.csv",
    "MplusM": RES / "Equal_budget_MLAAD_KDFC_bs64/MplusM/KDFC_clean_scores.csv",
    "MplusK": RES / "Equal_budget_MLAAD_KDFC_bs64/MplusK/KDFC_clean_scores.csv",
    "MplusM_aug": RES / "E3_channel_aug_bs64/MplusM_aug/KDFC_clean_scores.csv",
    "MplusK_aug": RES / "E3_channel_aug_bs64/MplusK_aug/KDFC_clean_scores.csv",
}
LABEL = {"T5_KDFC": "KDFC only", "T5_19LA": "19LA only", "T5_ASV5": "ASV5 only", "M0": "MLAAD (M0)",
         "MplusM": "M+M", "MplusK": "M+K", "MplusM_aug": "M+M aug", "MplusK_aug": "M+K aug"}


def eer_thr(bona, spoof):
    bona, spoof = np.sort(bona), np.sort(spoof)
    thr = np.sort(np.concatenate((bona, spoof)))
    frr = np.searchsorted(bona, thr, side="left") / len(bona)
    far = (len(spoof) - np.searchsorted(spoof, thr, side="left")) / len(spoof)
    i = int(np.argmin(np.abs(frr - far)))
    return float(50 * (frr[i] + far[i])), float(thr[i])


def speechfake():
    rows, out = [], {}
    for name, kdfc_path in SF_MODELS.items():
        f = SF / name / "scores.csv"
        if not f.exists():
            continue
        sf = list(csv.DictReader(open(f)))
        cv = np.array([float(r["score"]) for r in sf if r["label"] == "bonafide"])
        sfs = np.array([float(r["score"]) for r in sf if r["label"] == "spoof"])
        kd = list(csv.DictReader(open(kdfc_path)))
        kb = np.array([float(r["score"]) for r in kd if r["label"] == "bonafide"])
        ks = np.array([float(r["score"]) for r in kd if r["label"] == "spoof"])
        native, _ = eer_thr(cv, sfs)
        kdfc, thr = eer_thr(kb, ks)
        spoof_side, _ = eer_thr(kb, sfs)   # KDFC bona fide vs SpeechFake spoof
        bona_side, _ = eer_thr(cv, ks)     # Common Voice bona fide vs KDFC spoof
        frr_cv = 100 * float(np.mean(cv < thr))  # CV real speech rejected at the KDFC EER threshold
        out[name] = dict(kdfc_clean=kdfc, speechfake=native, kdfc_bona_vs_sf_spoof=spoof_side,
                         cv_bona_vs_kdfc_spoof=bona_side, cv_frr_at_kdfc_threshold=frr_cv,
                         kdfc_frr_at_kdfc_threshold=100 * float(np.mean(kb < thr)))
        rows.append([LABEL[name], f"{kdfc:.2f}", f"{native:.2f}", f"{spoof_side:.2f}", f"{bona_side:.2f}",
                     f"{frr_cv:.1f}"])
    tab = md_table(["Train", "KDFC Clean (pooled)", "SpeechFake-KO (CV bona fide vs. SF spoof)",
                    "KDFC bona fide vs. SF spoof", "CV bona fide vs. KDFC spoof",
                    "CV bona fide rejected at KDFC EER threshold (%)"],
                   rows)
    json.dump(out, open(OUT / "speechfake_decomposition.json", "w"), indent=1)
    (OUT / "speechfake_decomposition.md").write_text(
        "# SpeechFake-KO cross-dataset evaluation, decomposed (pooled EER %)\n\n"
        "Swapping one class at a time shows which side shifts: a high 'CV bona fide vs. KDFC spoof' EER means that the\n"
        "detector rejects bona fide Korean speech from another corpus.\n\n" + tab + "\n")
    print(tab)


def macro_scores(run, meta):
    data = {c: read_csv(run / f"KDFC_{c.lower()}_scores.csv") for c in CONDS}
    ids = set.intersection(*(set(d) for d in data.values()))
    co = Cohort(meta, ids)
    res = {}
    for c in CONDS:
        s = co.scores(data[c])
        res[c] = (np.mean([eer(s[co.bona], s[co.algo == a]) for a in KNOWN]),
                  np.mean([eer(s[co.bona], s[co.algo == a]) for a in UNSEEN]))
    return res, len(ids)


def seeds():
    meta = load_meta()
    runs = {1234: {"MplusM": RES / "Equal_budget_MLAAD_KDFC_bs64/MplusM",
                   "MplusK": RES / "Equal_budget_MLAAD_KDFC_bs64/MplusK",
                   "MplusM_aug": RES / "E3_channel_aug_bs64/MplusM_aug",
                   "MplusK_aug": RES / "E3_channel_aug_bs64/MplusK_aug"}}
    for seed in (1235, 1236):
        base = RES / "Rebuttal_seed_sweep"
        runs[seed] = {b: base / f"{'aug' if 'aug' in b else 'noaug'}_seed{seed}" / b
                      for b in ("MplusM", "MplusK", "MplusM_aug", "MplusK_aug")}
    vals = {}
    for seed, br in runs.items():
        for b, run in br.items():
            if (run / "KDFC_both_scores.csv").exists():
                vals.setdefault(b, {})[seed] = macro_scores(run, meta)[0]
    rows, out = [], {}
    for b in ("MplusM", "MplusK", "MplusM_aug", "MplusK_aug"):
        if b not in vals:
            continue
        row = [LABEL[b], len(vals[b])]
        for c in CONDS:
            for j, g in enumerate("KU"):
                x = np.array([v[c][j] for v in vals[b].values()])
                out.setdefault(b, {}).setdefault(c, {})[g] = dict(mean=float(x.mean()), sd=float(x.std(ddof=1)) if len(x) > 1 else 0.0,
                                                                  per_seed={str(k): float(v[c][j]) for k, v in vals[b].items()})
                row.append(f"{x.mean():.2f} ± {x.std(ddof=1) if len(x) > 1 else 0:.2f}")
        rows.append(row)
    drows = []
    for a, b in (("MplusK", "MplusM"), ("MplusK_aug", "MplusM_aug")):
        common = sorted(set(vals.get(a, {})) & set(vals.get(b, {})))
        if not common:
            continue
        row = [f"{LABEL[a]} − {LABEL[b]}", len(common)]
        for c in CONDS:
            for j in range(2):
                d = np.array([vals[a][s][c][j] - vals[b][s][c][j] for s in common])
                sign = "all<0" if (d < 0).all() else ("all>0" if (d > 0).all() else "mixed")
                row.append(f"{d.mean():+.2f} ({sign})")
        drows.append(row)
    hdr = ["Model", "seeds"] + [f"{c} {g}" for c in CONDS for g in "KU"]
    json.dump(out, open(OUT / "seed_sweep.json", "w"), indent=1)
    (OUT / "seed_sweep.md").write_text("# Table 6 over training seeds (mean ± sd, attack-macro EER %)\n\n" +
                                       md_table(hdr, rows) + "\n\n## Paired differences per seed\n\n" +
                                       md_table(["Difference", "seeds"] + hdr[2:], drows) + "\n")
    print(md_table(hdr, rows)); print(md_table(["Difference", "seeds"] + hdr[2:], drows))


def loudnorm():
    meta = load_meta()
    base = np.load(OUT / "cohort_scores.npz")
    ids = list(base["ids"])
    co = Cohort(meta, ids)
    L = RES / "Rebuttal_loudnorm_eval"
    paths = {"RawNet2": L / "LA_RawNet2_baseline_ep100_bs32", "RawGAT-ST": L / "LA_RawGATST_baseline_ep100_bs24",
             "AASIST": L / "LA_AASIST_ep100_bs24", "SSL-AASIST": L / "SSL_before_silence_trim/eval_loudnorm"}
    rows, out = [], {}
    for m, d in paths.items():
        f = next(iter(sorted(d.rglob("eval_scores_using_best_dev_model.txt"))), None)
        if f is None:
            continue
        ln = read_txt(f)
        s1 = base[f"{m}|Clean"]
        s2 = co.scores(ln)
        r = {}
        for tag, s in (("original", s1), ("loudnorm", s2)):
            r[tag] = dict(K=float(np.mean([eer(s[co.bona], s[co.algo == a]) for a in KNOWN])),
                          U=float(np.mean([eer(s[co.bona], s[co.algo == a]) for a in UNSEEN])),
                          per_attack={nice(a): eer(s[co.bona], s[co.algo == a]) for a in KNOWN + UNSEEN})
        out[m] = r
        rows.append([m, f"{r['original']['K']:.2f} / {r['original']['U']:.2f}",
                     f"{r['loudnorm']['K']:.2f} / {r['loudnorm']['U']:.2f}"])
    json.dump(out, open(OUT / "loudnorm_eval.json", "w"), indent=1)
    tab = md_table(["Model", "Clean K/U (original)", "Clean K/U (all eval audio at −26 LUFS)"], rows)
    (OUT / "loudnorm_eval.md").write_text("# Loudness-normalization intervention (inference only)\n\n" + tab + "\n")
    print(tab)


def utmos():
    import pandas as pd
    d = pd.read_csv(OUT / "utmos_eval_sample.csv")
    order = ["bonafide"] + list(KNOWN) + list(UNSEEN)
    rows = []
    for a in order:
        x = d[d.algo == a].utmos.values
        q1, m, q3 = np.percentile(x, [25, 50, 75])
        rows.append([nice(a) if a != "bonafide" else "Bona fide", "K" if a in KNOWN else ("U" if a in UNSEEN else "-"),
                     len(x), f"{x.mean():.2f}", f"{m:.2f} [{q1:.2f}, {q3:.2f}]"])
    tab = md_table(["Class", "Group", "n", "Mean UTMOS", "Median [IQR]"], rows)
    (OUT / "utmos_summary.md").write_text(
        "# UTMOSv2 on KDFC clean eval (stratified sample)\n\nUTMOSv2 (sarulab-speech, VMC2024 T05) is trained "
        "on English/Japanese ratings; values on Korean are a relative proxy only.\n\n" + tab + "\n")
    print(tab)


def aug():
    meta = load_meta()
    rows, out = [], {}
    for tag, run in (("KDFC (no aug, Table 5 run)", RES / "Table5_frozen_bs64_w16/KDFC"),
                     ("KDFC + codec/RIR aug", RES / "Rebuttal_KDFC_aug_SSL/KDFC")):
        if not (run / "KDFC_both_scores.csv").exists():
            continue
        r, n = macro_scores(run, meta)
        out[tag] = dict(kdfc={c: dict(K=r[c][0], U=r[c][1]) for c in CONDS})
        rows.append([tag] + [f"{r[c][j]:.2f}" for c in CONDS for j in range(2)])
    tab = md_table(["Train"] + [f"{c} {g}" for c in CONDS for g in "KU"], rows)
    json.dump(out, open(OUT / "kdfc_aug_baseline.json", "w"), indent=1)
    (OUT / "kdfc_aug_baseline.md").write_text(
        "# KDFC-trained SSL-AASIST with standard channel augmentation (common cohort, attack-macro EER %)\n\n"
        "Frozen SSL-AASIST trained on KDFC with codec/RIR augmentation of both classes in training (Table 5 setup, 100 epochs, one seed).\n\n"
        + tab + "\n")
    print(tab)


if __name__ == "__main__":
    for task in sys.argv[1:] or ["speechfake", "seeds", "loudnorm", "utmos", "aug"]:
        globals()[task]()
