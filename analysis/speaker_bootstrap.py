#!/usr/bin/env python3
"""Speaker-cluster bootstrap CIs for KDFC attack-macro EERs and paired model differences.

The 28 evaluation speakers are resampled with replacement; every bona fide and spoof trial of a
drawn speaker (spoofs are indexed by their target speaker) enters the replicate. This captures
test-set uncertainty with within-speaker dependence; it does not capture training-seed variance.
"""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import ALL_MODELS, CONDS, KNOWN, OUT, UNSEEN, Cohort, eer, fmt, load_meta, md_table

B = int(os.environ.get("BOOT", 2000))
PAIRS = [("M+K", "M+M"), ("M+K aug", "M+M aug"), ("M+K aug", "M+K"), ("M+M aug", "M+M"),
         ("SSL-AASIST", "AASIST"), ("SSL-AASIST", "RawGAT-ST"), ("SSL-AASIST", "RawNet2")]

_S = {}


def init(path):
    data = np.load(path, allow_pickle=False)
    meta = load_meta()
    cohort = Cohort(meta, list(data["ids"]))
    _S["cohort"] = cohort
    _S["scores"] = {k: data[k] for k in data.files if "|" in k}
    _S["spk_rows"] = [np.where(cohort.spk_idx == i)[0] for i in range(len(cohort.spk_names))]


def macros(idx):
    c = _S["cohort"]
    algo, bona = c.algo[idx], c.bona[idx]
    masks = {a: algo == a for a in KNOWN + UNSEEN}
    out = {}
    for key, s in _S["scores"].items():
        s = s[idx]
        sb = s[bona]
        vals = {a: eer(sb, s[m]) for a, m in masks.items() if m.any()}
        out[key] = (np.mean([vals[a] for a in KNOWN if a in vals]),
                    np.mean([vals[a] for a in UNSEEN if a in vals]))
    return out


def replicate(seed):
    rng = np.random.default_rng(seed)
    n = len(_S["spk_rows"])
    draw = rng.integers(0, n, n)
    idx = np.concatenate([_S["spk_rows"][i] for i in draw])
    return macros(idx)


def main():
    path = OUT / "cohort_scores.npz"
    init(path)
    point = macros(np.arange(len(_S["cohort"].ids)))
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", 16)), initializer=init, initargs=(path,)) as ex:
        reps = list(ex.map(replicate, range(1, B + 1), chunksize=8))

    def ci(vals):
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return float(lo), float(hi)

    result = {"B": B, "n_speakers": int(len(_S["cohort"].spk_names)), "models": {}, "pairs": {}}
    rows = []
    for m in ALL_MODELS:
        row = [m]
        for c in CONDS:
            key = f"{m}|{c}"
            for g, j in (("K", 0), ("U", 1)):
                vals = [r[key][j] for r in reps]
                lo, hi = ci(vals)
                result["models"].setdefault(m, {}).setdefault(c, {})[g] = dict(
                    eer=point[key][j], ci95=[lo, hi], sd=float(np.std(vals)))
                row.append(f"{point[key][j]:.2f} [{lo:.1f}, {hi:.1f}]")
        rows.append(row)
    hdr = ["Model"] + [f"{c} {g}" for c in CONDS for g in "KU"]
    tab1 = md_table(hdr, rows)

    rows = []
    for a, b in PAIRS:
        row = [f"{a} − {b}"]
        for c in CONDS:
            for g, j in (("K", 0), ("U", 1)):
                d = np.array([r[f"{a}|{c}"][j] - r[f"{b}|{c}"][j] for r in reps])
                p0 = point[f"{a}|{c}"][j] - point[f"{b}|{c}"][j]
                lo, hi = ci(d)
                # two-sided bootstrap p-value for H0: diff = 0
                p = float(min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0))))
                result["pairs"].setdefault(f"{a} - {b}", {}).setdefault(c, {})[g] = dict(
                    diff=p0, ci95=[lo, hi], p_boot=p, excludes_zero=bool(lo > 0 or hi < 0))
                star = "*" if (lo > 0 or hi < 0) else ""
                row.append(f"{p0:+.2f} [{lo:+.1f}, {hi:+.1f}]{star}")
        rows.append(row)
    tab2 = md_table(["Difference (points)"] + hdr[1:], rows)
    json.dump(result, open(OUT / "speaker_bootstrap.json", "w"), indent=1)
    (OUT / "speaker_bootstrap.md").write_text(
        f"# Speaker-cluster bootstrap (B={B}, {result['n_speakers']} eval speakers)\n\n"
        "Attack-macro EER % with 95% percentile CI.\n\n" + tab1 +
        "\n\n## Paired differences (same resampled speakers; * = 95% CI excludes 0)\n\n" + tab2 + "\n")
    print(tab1)
    print(tab2)


if __name__ == "__main__":
    main()
