#!/usr/bin/env python3
"""Aggregate the experiments that need additional inference or training.

  speechfake : SpeechFake-KO cross-dataset evaluation; each class swapped in turn with KDFC data
  seeds      : equal-budget adaptation (paper Table 6) over training seeds 1234, 1235 and 1236
  loudnorm   : Table 4 models on loudness-normalized Clean evaluation audio vs. the original audio
  utmos      : UTMOSv2 predicted MOS per class and its rank correlation with per-generator EER
  aug        : KDFC-trained SSL-AASIST with channel augmentation vs. without (Table 5 KDFC run)
Run: python analysis/post_experiments.py [speechfake|seeds|loudnorm|utmos|aug ...]
Every task stops with a list of missing inputs instead of writing partial results;
pass --allow-partial to aggregate whatever is present.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import (CONDS, KDFC_AUG, KNOWN, LOUDNORM, MLAAD, OUT, SPEECHFAKE, TABLE4_MODELS, TABLE5, UNSEEN,
                    Cohort, check_cohort, eer, load_meta, md_table, nice, read_csv, read_txt, require,
                    score_paths, seed_run)

ALLOW_PARTIAL = "--allow-partial" in sys.argv
SEEDS = (1234, 1235, 1236)
BRANCHES = ("MplusM", "MplusK", "MplusM_aug", "MplusK_aug")
SF_MODELS = {  # name under exp_result/speechfake_ko -> KDFC Clean scores of the same checkpoint
    "T5_KDFC": TABLE5 / "KDFC/KDFC_clean_scores.csv",
    "T5_19LA": TABLE5 / "19LA/KDFC_clean_scores.csv",
    "T5_ASV5": TABLE5 / "ASV5/KDFC_clean_scores.csv",
    "M0": MLAAD / "MLAAD/KDFC_clean_scores.csv",
    **{b: seed_run(b, 1234) / "KDFC_clean_scores.csv" for b in BRANCHES},
}


def check_inputs(paths):
    """Return the paths that exist; without --allow-partial, any missing path is an error."""
    paths = list(paths)
    if not ALLOW_PARTIAL:
        require(paths)
    return [p for p in paths if Path(p).exists()]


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
    present = set(check_inputs([SPEECHFAKE / n / "scores.csv" for n in SF_MODELS] + list(SF_MODELS.values())))
    for name, kdfc_path in SF_MODELS.items():
        f = SPEECHFAKE / name / "scores.csv"
        if f not in present or kdfc_path not in present:
            continue
        sf = list(csv.DictReader(open(f)))
        cv = np.array([float(r["score"]) for r in sf if r["label"] == "bonafide"])
        sfs = np.array([float(r["score"]) for r in sf if r["label"] == "spoof"])
        kd = list(csv.DictReader(open(kdfc_path)))
        kb = np.array([float(r["score"]) for r in kd if r["label"] == "bonafide"])
        ks = np.array([float(r["score"]) for r in kd if r["label"] == "spoof"])
        native, _ = eer_thr(cv, sfs)
        kdfc, thr = eer_thr(kb, ks)
        spoof_side, _ = eer_thr(kb, sfs)   # KDFC bona fide vs. SpeechFake spoof
        bona_side, _ = eer_thr(cv, ks)     # Common Voice bona fide vs. KDFC spoof
        frr_cv = 100 * float(np.mean(cv < thr))  # CV bona fide speech rejected at the KDFC Clean EER threshold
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
        "# SpeechFake-KO cross-dataset evaluation with class substitution (pooled EER %)\n\n"
        "CV = Common Voice bona fide speech, SF = SpeechFake-KO spoofs. Each EER column pairs a different bona fide\n"
        "and spoof set. The last column is a rejection rate (FRR) at each model's KDFC Clean EER threshold, not an EER.\n\n"
        + tab + "\n")
    print(tab)


def macro_scores(run, meta):
    data = {c: read_csv(run / f"KDFC_{c.lower()}_scores.csv") for c in CONDS}
    ids = set.intersection(*(set(d) for d in data.values()))
    co = Cohort(meta, ids)
    check_cohort(co)
    res = {}
    for c in CONDS:
        s = co.scores(data[c])
        res[c] = (np.mean([eer(s[co.bona], s[co.algo == a]) for a in KNOWN]),
                  np.mean([eer(s[co.bona], s[co.algo == a]) for a in UNSEEN]))
    return res, len(ids)


def seeds():
    meta = load_meta()
    runs = {seed: {b: seed_run(b, seed) for b in BRANCHES} for seed in SEEDS}
    present = set(check_inputs(r / "KDFC_both_scores.csv" for br in runs.values() for r in br.values()))
    vals = {}
    for seed, br in runs.items():
        for b, run in br.items():
            if run / "KDFC_both_scores.csv" in present:
                vals.setdefault(b, {})[seed] = macro_scores(run, meta)[0]
    rows, out = [], {}
    for b in BRANCHES:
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
    """Same checkpoints, original vs. loudness-normalized Clean audio (needs results/cohort_scores.npz)."""
    meta = load_meta()
    base = np.load(OUT / "cohort_scores.npz")
    co = Cohort(meta, list(base["ids"]))
    paths = {m: score_paths(m, LOUDNORM)["Clean"] for m in TABLE4_MODELS}
    present = set(check_inputs(paths.values()))
    rows, out = [], {}
    for m, f in paths.items():
        if f not in present:
            continue
        s1 = base[f"{m}|Clean"]
        s2 = co.scores(read_txt(f))
        r = {}
        for tag, s in (("original", s1), ("loudnorm", s2)):
            r[tag] = dict(K=float(np.mean([eer(s[co.bona], s[co.algo == a]) for a in KNOWN])),
                          U=float(np.mean([eer(s[co.bona], s[co.algo == a]) for a in UNSEEN])),
                          per_attack={nice(a): eer(s[co.bona], s[co.algo == a]) for a in KNOWN + UNSEEN})
        out[m] = r
        rows.append([m, f"{r['original']['K']:.2f} / {r['original']['U']:.2f}",
                     f"{r['loudnorm']['K']:.2f} / {r['loudnorm']['U']:.2f}"])
    json.dump(out, open(OUT / "loudnorm_eval.json", "w"), indent=1)
    tab = md_table(["Model", "Clean K/U (original)", "Clean K/U (evaluation audio normalized to −26 LUFS)"], rows)
    (OUT / "loudnorm_eval.md").write_text("# Loudness-normalized evaluation (same checkpoints, inference only)\n\n"
                                          + tab + "\n")
    print(tab)


def utmos():
    """Per-class UTMOSv2 summary and Spearman correlation between generator MOS and Clean EER.

    Input: results/utmos_eval_sample.csv from analysis/utmos_eval.py (utterance-level, not released before
    the data release). The correlation uses the Clean EER of each generator averaged over the four
    Table 4 detectors (results/per_generator.json from breakdown.py).
    """
    import pandas as pd
    from scipy.stats import spearmanr

    sample = OUT / "utmos_eval_sample.csv"
    require([sample, OUT / "per_generator.json"])
    d = pd.read_csv(sample)
    d["algo"] = d.algo.map(lambda a: "bonafide" if a == "bonafide" else nice(a))
    by = d.groupby("algo").utmos.describe().round(3)
    by.to_csv(OUT / "utmos_by_class.csv")
    gens = [nice(a) for a in KNOWN + UNSEEN]
    assert set(by.index) == set(gens) | {"bonafide"}, sorted(by.index)
    pg = json.load(open(OUT / "per_generator.json"))
    clean = {}
    for r in pg:
        if r["condition"] == "Clean" and r["model"] in TABLE4_MODELS:
            clean.setdefault(r["attack"], []).append(r["eer"])
    assert all(len(clean[g]) == len(TABLE4_MODELS) for g in gens), "per_generator.json lacks Table 4 models"
    mos = np.array([by.loc[g, "mean"] for g in gens])
    mean_eer = np.array([np.mean(clean[g]) for g in gens])
    rho, p = spearmanr(mos, mean_eer)
    per_model = {m: float(spearmanr(mos, [next(r["eer"] for r in pg if r["model"] == m and r["condition"] == "Clean"
                                               and r["attack"] == g) for g in gens])[0]) for m in TABLE4_MODELS}
    bona = float(by.loc["bonafide", "mean"])
    corr = dict(n_generators=len(gens), spearman_rho=float(rho), p_value=float(p),
                eer="Clean EER per generator, mean over the four Table 4 detectors",
                per_model_rho=per_model, bona_fide_mean=bona,
                generators_within_0_32_of_bona_fide=int(np.sum(np.abs(mos - bona) <= 0.32)))
    json.dump(corr, open(OUT / "utmos_correlation.json", "w"), indent=1)
    rows = []
    for a in ["bonafide"] + gens:
        x = d[d.algo == a].utmos.values
        q1, m, q3 = np.percentile(x, [25, 50, 75])
        grp = "–" if a == "bonafide" else ("K" if a in gens[:len(KNOWN)] else "U")
        rows.append(["Bona fide" if a == "bonafide" else a, grp, len(x), f"{x.mean():.2f}",
                     f"{m:.2f} [{q1:.2f}, {q3:.2f}]"])
    tab = md_table(["Class", "Group", "n", "Mean UTMOS", "Median [IQR]"], rows)
    (OUT / "utmos_summary.md").write_text(
        "# UTMOSv2 on the KDFC Clean evaluation set (stratified sample)\n\nUTMOSv2 is trained on English/Japanese "
        "ratings; values on Korean speech are a relative measure only.\n\n" + tab +
        f"\n\nSpearman ρ between generator mean MOS and Clean EER averaged over the four Table 4 detectors: "
        f"{rho:.2f} (p = {p:.2f}, 15 generators).\n")
    print(tab)
    print(json.dumps(corr, indent=1))


def aug():
    meta = load_meta()
    runs = (("KDFC (no augmentation, Table 5 run)", TABLE5 / "KDFC"),
            ("KDFC + codec/RIR augmentation", KDFC_AUG / "KDFC"))
    present = set(check_inputs(r / "KDFC_both_scores.csv" for _, r in runs))
    rows, out = [], {}
    for tag, run in runs:
        if run / "KDFC_both_scores.csv" not in present:
            continue
        r, n = macro_scores(run, meta)
        out[tag] = dict(kdfc={c: dict(K=r[c][0], U=r[c][1]) for c in CONDS})
        rows.append([tag] + [f"{r[c][j]:.2f}" for c in CONDS for j in range(2)])
    tab = md_table(["Train"] + [f"{c} {g}" for c in CONDS for g in "KU"], rows)
    json.dump(out, open(OUT / "kdfc_aug_baseline.json", "w"), indent=1)
    (OUT / "kdfc_aug_baseline.md").write_text(
        "# KDFC-trained SSL-AASIST with channel augmentation (common trials, attack-macro EER %)\n\n"
        "Frozen SSL-AASIST trained on KDFC with codec/RIR augmentation of both classes (Table 5 setup, 100 epochs, "
        "one seed).\n\n" + tab + "\n")
    print(tab)


if __name__ == "__main__":
    tasks = [a for a in sys.argv[1:] if not a.startswith("--")]
    for task in tasks or ["speechfake", "seeds", "loudnorm", "utmos", "aug"]:
        globals()[task]()
