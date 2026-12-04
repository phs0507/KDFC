#!/usr/bin/env python3
"""Per-generator, attack x codec, attack x RIR, fixed-threshold and class-ratio analyses.

All numbers are re-aggregations of existing score files on the 101,897-trial common cohort.
Writes results/*.json, results/breakdown*.md and results/cohort_scores.npz (input of later scripts).
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import (ALL_MODELS, CODEC_NAMES, CODECS, CONDS, KNOWN, OUT, RIRS, TABLE4_MODELS, UNSEEN,
                    common_cohort, eer, fmt, load_meta, load_model, macro, md_table, nice, require, score_paths)

ATTACKS = KNOWN + UNSEEN


def per_generator(models, cohort):
    rows, recs = [], []
    for m, sc in models.items():
        for c in CONDS:
            s = sc[c]
            vals = [eer(s[cohort.bona], s[cohort.algo == a]) for a in ATTACKS]
            recs += [dict(model=m, condition=c, attack=nice(a), group="K" if a in KNOWN else "U", eer=v)
                     for a, v in zip(ATTACKS, vals)]
            rows.append([m, c] + [fmt(v) for v in vals] + [fmt(np.mean(vals[:6])), fmt(np.mean(vals[6:]))])
    header = ["Model", "Cond."] + [nice(a) for a in ATTACKS] + ["K", "U"]
    return recs, md_table(header, rows)


def factor(models, cohort, cond, field, levels):
    """Attack x factor EER: spoof of attack a with factor f vs bona fide with factor f."""
    recs, blocks = [], []
    fac = getattr(cohort, field)
    for m, sc in models.items():
        s = sc[cond]
        rows = []
        for a in ATTACKS + ("K-macro", "U-macro", "pooled"):
            row = [nice(a)]
            for f in levels:
                bmask = cohort.bona & (fac == f)
                if a == "K-macro":
                    v = macro(s, cohort, KNOWN, bmask, fac == f)
                elif a == "U-macro":
                    v = macro(s, cohort, UNSEEN, bmask, fac == f)
                elif a == "pooled":
                    v = eer(s[bmask], s[~cohort.bona & (fac == f)])
                else:
                    v = eer(s[bmask], s[(cohort.algo == a) & (fac == f)])
                recs.append(dict(model=m, condition=cond, attack=nice(a), factor=f, eer=v,
                                 n_bona=int(bmask.sum()), n_spoof=int(((cohort.algo == a) & (fac == f)).sum())))
                row.append(fmt(v, 1))
            rows.append(row)
        blocks.append(f"#### {m} ({cond} condition)\n\n" + md_table(["Attack"] + [CODEC_NAMES.get(l, l) for l in levels], rows))
    return recs, "\n\n".join(blocks)


# Development-set scores of the evaluated checkpoint (main.py / main_ssl_kdfc.py --eval on dev).
# A condition whose evaluation scores come from other weights provides its own development scores in
# eval_dev_<condition>/ (paper Table 4: AASIST Clean was scored with the SWA weights, swa.pth).
DEV = {m: score_paths(m, split="dev") for m in TABLE4_MODELS}


def dev_scores(m, c):
    own = DEV[m].parent.parent / f"eval_dev_{c.lower()}" / DEV[m].name
    return own if own.exists() else DEV[m]


def dev_threshold(path):
    lab, val = [], []
    for line in open(path):
        f = line.split()
        lab.append(f[2] == "bonafide")
        val.append(float(f[3]))
    lab, val = np.array(lab), np.array(val)
    bona, spoof = np.sort(val[lab]), np.sort(val[~lab])
    thr = np.sort(val)
    frr = np.searchsorted(bona, thr, side="left") / len(bona)
    far = (len(spoof) - np.searchsorted(spoof, thr, side="left")) / len(spoof)
    i = int(np.argmin(np.abs(frr - far)))
    return float(thr[i]), float(50 * (frr[i] + far[i]))


def fixed_threshold(models, cohort):
    require(DEV.values())
    recs, rows = [], []
    known = np.isin(cohort.algo, KNOWN)
    unseen = np.isin(cohort.algo, UNSEEN)
    for m in DEV:
        for c in CONDS:
            thr, dev_eer = dev_threshold(dev_scores(m, c))
            s = models[m][c]
            frr = 100 * np.mean(s[cohort.bona] < thr)
            far_k = 100 * np.mean(s[known] >= thr)
            far_u = 100 * np.mean(s[unseen] >= thr)
            far_k_macro = 100 * np.mean([np.mean(s[cohort.algo == a] >= thr) for a in KNOWN])
            far_u_macro = 100 * np.mean([np.mean(s[cohort.algo == a] >= thr) for a in UNSEEN])
            recs.append(dict(model=m, condition=c, dev_threshold=thr, dev_eer=dev_eer, frr=frr,
                             far_known=far_k, far_unseen=far_u, far_known_macro=far_k_macro,
                             far_unseen_macro=far_u_macro))
            rows.append([m, c, fmt(frr), fmt(far_k_macro), fmt(far_u_macro)])
    return recs, md_table(["Model", "Cond.", "FRR (bona fide)", "FAR K (macro)", "FAR U (macro)"], rows)


def imbalance(models, cohort, draws=200, seed=0):
    """Pooled EER under the natural 1:13 ratio vs spoof subsampled to the bona fide count."""
    rng = np.random.default_rng(seed)
    spoof_idx = np.where(~cohort.bona)[0]
    nb = int(cohort.bona.sum())
    recs, rows = [], []
    for m in TABLE4_MODELS:
        for c in CONDS:
            s = models[m][c]
            pooled = eer(s[cohort.bona], s[spoof_idx])
            bal = [eer(s[cohort.bona], s[rng.choice(spoof_idx, nb, replace=False)]) for _ in range(draws)]
            # attack-balanced pooled: weight every attack equally by subsampling to the smallest attack
            nmin = min(int((cohort.algo == a).sum()) for a in ATTACKS)
            attb = [eer(s[cohort.bona], s[np.concatenate([rng.choice(np.where(cohort.algo == a)[0], nmin, replace=False)
                                                           for a in ATTACKS])]) for _ in range(50)]
            mac = np.mean([eer(s[cohort.bona], s[cohort.algo == a]) for a in ATTACKS])
            recs.append(dict(model=m, condition=c, pooled=pooled, balanced_mean=float(np.mean(bal)),
                             balanced_sd=float(np.std(bal)), attack_balanced_pooled=float(np.mean(attb)),
                             attack_macro_all=float(mac)))
            rows.append([m, c, fmt(pooled), f"{np.mean(bal):.2f} ± {np.std(bal):.2f}",
                         fmt(np.mean(attb)), fmt(mac)])
    header = ["Model", "Cond.", "Pooled (1:13)", "Pooled, spoof subsampled 1:1 (mean ± sd)",
              "Pooled, attack-balanced", "Attack-macro (15)"]
    return recs, md_table(header, rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = load_meta()
    raw = {m: load_model(m) for m in ALL_MODELS}
    cohort = common_cohort(meta, raw)
    print("common cohort", len(cohort.ids), "bona", int(cohort.bona.sum()))
    models = {m: {c: cohort.scores(raw[m][c]) for c in CONDS} for m in ALL_MODELS}
    np.savez_compressed(OUT / "cohort_scores.npz", ids=cohort.ids,
                        **{f"{m}|{c}": models[m][c] for m in ALL_MODELS for c in CONDS})

    report = ["# KDFC detailed breakdown (common cohort, EER %)\n",
              f"Common cohort: {len(cohort.ids):,} trials ({int(cohort.bona.sum()):,} bona fide).\n"]
    recs, tab = per_generator(models, cohort)
    json.dump(recs, open(OUT / "per_generator.json", "w"), indent=1)
    report += ["## 1. Per-generator EER by condition\n", tab, ""]

    t4 = {m: models[m] for m in TABLE4_MODELS}
    recs, tab = factor(t4, cohort, "Codec", "codec", CODECS)
    json.dump(recs, open(OUT / "attack_x_codec.json", "w"), indent=1)
    report += ["## 2. Attack x codec (Codec condition)\n", tab, ""]
    recs, tab = factor(t4, cohort, "RIR", "rir", RIRS)
    json.dump(recs, open(OUT / "attack_x_rir.json", "w"), indent=1)
    report += ["## 3. Attack x RIR (RIR condition; meas-A/B/C = wet .15-.30/.30-.45/.45-.60)\n", tab, ""]
    recs, both_codec = factor(t4, cohort, "Both", "codec", CODECS)
    json.dump(recs, open(OUT / "attack_x_codec_both.json", "w"), indent=1)
    recs2, both_rir = factor(t4, cohort, "Both", "rir", RIRS)
    json.dump(recs2, open(OUT / "attack_x_rir_both.json", "w"), indent=1)

    recs, tab = fixed_threshold(models, cohort)
    json.dump(recs, open(OUT / "fixed_threshold.json", "w"), indent=1)
    report += ["## 4. Error rates at the development EER threshold\n", tab, ""]

    recs, tab = imbalance(models, cohort)
    json.dump(recs, open(OUT / "imbalance.json", "w"), indent=1)
    report += ["## 5. Class ratio vs pooled EER\n", tab, ""]
    (OUT / "breakdown.md").write_text("\n".join(report))
    (OUT / "breakdown_both_condition.md").write_text("# Both condition\n\n" + both_codec + "\n\n" + both_rir)
    print("done")


if __name__ == "__main__":
    main()
