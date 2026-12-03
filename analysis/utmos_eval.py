#!/usr/bin/env python3
"""UTMOSv2 (sarulab-speech, VMC2024 T05) on a stratified sample of KDFC clean eval audio.

N utterances per class (bona fide + 15 generators), sampled with a fixed seed. UTMOSv2 is trained on
English/Japanese MOS data, so absolute values on Korean speech are a relative quality proxy only.
"""

import csv
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch.utils.data as tud
import utmosv2

_DL = tud.DataLoader


class _NoPinLoader(_DL):  # pinned host memory fails on this machine (CUDA invalid argument)
    def __init__(self, *a, **k):
        k["pin_memory"] = False
        super().__init__(*a, **k)


tud.DataLoader = _NoPinLoader

import os
REPO = Path(__file__).resolve().parents[1]
KDFC_DATA = Path(os.environ.get("KDFC_DATA", REPO / "data/KDFC"))
EXP_ROOT = Path(os.environ.get("KDFC_EXP_ROOT", REPO))
DATA = KDFC_DATA
OUT = REPO / "results"
N = int(os.environ.get("N_PER_CLASS", 300))


def main():
    rows = [r for r in csv.DictReader(open(OUT / "quality_features.csv")) if r["split"] == "eval"]
    rng = np.random.default_rng(20261203)
    by = {}
    for r in rows:
        by.setdefault(r["algo"], []).append(r)
    sample = []
    for algo in sorted(by):
        idx = rng.choice(len(by[algo]), min(N, len(by[algo])), replace=False)
        sample += [by[algo][i] for i in sorted(idx)]
    tmp = Path(tempfile.mkdtemp(prefix="utmos_", dir=os.environ.get("UTMOS_LINKDIR", "/tmp")))
    for r in sample:  # UTMOSv2 globs *.wav; soundfile reads FLAC content regardless of extension
        (tmp / f"{r['key']}.wav").symlink_to(DATA / "eval" / "flac" / f"{r['key']}.flac")
    model = utmosv2.create_model(pretrained=True, device="cuda:0")
    preds = model.predict(input_dir=str(tmp), device="cuda:0", num_workers=6, batch_size=32)
    mos = {Path(p["file_path"]).stem: p["predicted_mos"] for p in preds}
    with (OUT / "utmos_eval_sample.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["key", "algo", "speaker", "utmos"])
        for r in sample:
            w.writerow([r["key"], r["algo"], r["speaker"], mos[r["key"]]])
    print("scored", len(mos))


if __name__ == "__main__":
    sys.exit(main())
