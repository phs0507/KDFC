#!/usr/bin/env python3
"""Attack-macro K/U EER of silence-trimmed retrain+eval vs the original (untrimmed) Table 4 models."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from common import CONDS, KNOWN, OUT, RES, UNSEEN, Cohort, eer, load_meta, md_table, read_txt

TRIM = {"RawNet2": "RawNet2", "RawGAT-ST": "RawGATST", "AASIST": "AASIST", "SSL-AASIST": "SSL"}
SUF = {"Clean": "clean", "Codec": "codec", "RIR": "rir", "Both": "both"}

def main():
    meta = load_meta()
    base = np.load(OUT / "cohort_scores.npz")
    ids = list(base["ids"])
    trim = {m: {c: read_txt(RES / f"silence_trim_runs/{t}_after_silence_trim/eval_{SUF[c]}/eval_scores_using_best_dev_model.txt")
                for c in CONDS} for m, t in TRIM.items()}
    common = set(ids)
    for m in trim.values():
        for c in CONDS:
            common &= set(m[c])
    cohort = Cohort(meta, common)
    pos = {k: i for i, k in enumerate(ids)}
    sel = np.array([pos[k] for k in cohort.ids])
    rows, out = [], {}
    for m in TRIM:
        for tag, get in (("original", lambda c: base[f"{m}|{c}"][sel]),
                         ("silence-trimmed", lambda c: cohort.scores(trim[m][c]))):
            row = [m, tag]
            for c in CONDS:
                s = get(c)
                k = np.mean([eer(s[cohort.bona], s[cohort.algo == a]) for a in KNOWN])
                u = np.mean([eer(s[cohort.bona], s[cohort.algo == a]) for a in UNSEEN])
                out.setdefault(m, {}).setdefault(tag, {})[c] = dict(K=k, U=u)
                row += [f"{k:.2f}", f"{u:.2f}"]
            rows.append(row)
    hdr = ["Model", "Train/eval audio"] + [f"{c} {g}" for c in CONDS for g in "KU"]
    tab = md_table(hdr, rows)
    json.dump(out, open(OUT / "silence_trim_compare.json", "w"), indent=1)
    (OUT / "silence_trim_compare.md").write_text(f"# Silence-trimmed retraining ({len(cohort.ids):,} common trials)\n\n" + tab + "\n")
    print(len(cohort.ids)); print(tab)

main()
