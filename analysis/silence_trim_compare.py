#!/usr/bin/env python3
"""Attack-macro K/U EER of silence-trimmed retraining vs. the original (untrimmed) Table 4 models.

Both versions are scored on the trials common to the trimmed and untrimmed score files (101,876).
Needs results/cohort_scores.npz from breakdown.py.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import (CONDS, KNOWN, OUT, SILENCE_TRIM, TABLE4_MODELS, UNSEEN, Cohort, eer, load_meta, md_table,
                    read_txt, require, score_paths)

EXPECTED_TRIM_COHORT = 101876

def main():
    meta = load_meta()
    base = np.load(OUT / "cohort_scores.npz")
    ids = list(base["ids"])
    paths = {m: score_paths(m, SILENCE_TRIM) for m in TABLE4_MODELS}
    require(p for d in paths.values() for p in d.values())
    trim = {m: {c: read_txt(p) for c, p in d.items()} for m, d in paths.items()}
    common = set(ids)
    for m in trim.values():
        for c in CONDS:
            common &= set(m[c])
    cohort = Cohort(meta, common)
    print(f"{len(cohort.ids)} common trials (paper: {EXPECTED_TRIM_COHORT})")
    pos = {k: i for i, k in enumerate(ids)}
    sel = np.array([pos[k] for k in cohort.ids])
    rows, out = [], {}
    for m in TABLE4_MODELS:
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


if __name__ == "__main__":
    main()
