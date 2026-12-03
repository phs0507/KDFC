#!/usr/bin/env python3
"""Loudness-normalize KDFC clean eval audio to a common integrated loudness (BS.1770).

Intervention test: if detectors exploit level cues, EER on level-matched audio should rise.
Output DB mirrors the KDFC data directory (train/dev/INFO symlinked) so the original eval
scripts run unchanged. Files whose normalized peak would exceed -1 dBFS are scaled to -1 dBFS
peak and counted in the report.
"""

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import soundfile as sf

import os
REPO = Path(__file__).resolve().parents[1]
KDFC_DATA = Path(os.environ.get("KDFC_DATA", REPO / "data/KDFC"))
EXP_ROOT = Path(os.environ.get("KDFC_EXP_ROOT", REPO))
SRC = KDFC_DATA
DST = Path(os.environ.get("KDFC_LOUDNORM_OUT", REPO / "data/KDFC_loudnorm_eval"))
TARGET = -26.0
PEAK = 10 ** (-1 / 20)


def norm(name):
    x, sr = sf.read(str(SRC / "eval/flac" / name), dtype="float64")
    lufs = pyln.Meter(sr).integrated_loudness(x)
    limited = False
    if np.isfinite(lufs):
        y = x * 10 ** ((TARGET - lufs) / 20)
        p = np.max(np.abs(y))
        if p > PEAK:
            y *= PEAK / p
            limited = True
    else:
        y = x
    sf.write(str(DST / "eval/flac" / name), y, sr, subtype="PCM_16")
    return limited, bool(np.isfinite(lufs))


def main():
    (DST / "eval/flac").mkdir(parents=True, exist_ok=True)
    for sub in ("train", "dev", "INFO"):
        if not (DST / sub).exists():
            (DST / sub).symlink_to(SRC / sub)
    names = sorted(os.listdir(SRC / "eval/flac"))
    with ProcessPoolExecutor(24) as ex:
        res = list(ex.map(norm, names, chunksize=128))
    rep = dict(target_lufs=TARGET, files=len(names), peak_limited=int(sum(r[0] for r in res)),
               unmeasurable=int(sum(not r[1] for r in res)))
    (DST / "loudnorm_report.json").write_text(json.dumps(rep, indent=1))
    print(rep)


if __name__ == "__main__":
    main()
