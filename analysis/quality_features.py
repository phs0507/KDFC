#!/usr/bin/env python3
"""Per-utterance signal statistics for KDFC train/eval clean audio.

duration, RMS (dBFS), active-speech RMS, integrated loudness (LUFS, ITU-R BS.1770 via pyloudnorm),
peak (dBFS), clipping ratio, effective bandwidth (Welch PSD within 50 dB of max), leading/trailing
silence (10-ms blocks below -45 dBFS, same thresholds as the silence audit).
"""

import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy.signal import welch

import os
REPO = Path(__file__).resolve().parents[1]
KDFC_DATA = Path(os.environ.get("KDFC_DATA", REPO / "data/KDFC"))
EXP_ROOT = Path(os.environ.get("KDFC_EXP_ROOT", REPO))
DATA = KDFC_DATA
OUT = REPO / "results"
ATTACK_NAME = {"A01": "GPT-SoVITS", "A02": "XTTS", "A03": "Zonos", "A04": "fish-speech", "A05": "RVC",
               "A06": "seed-vc", "A13": "OpenVoice", "A14": "chatterbox", "A15": "CosyVoice",
               "A16": "FreeVC", "A17": "Diff-HierVC", "A18": "taco2", "A19": "supertonic",
               "A20": "elevenlabs-python", "A21": "typecast-python", "-": "bonafide"}
FIELDS = ("split", "key", "speaker", "attack", "algo", "label", "duration", "rms_dbfs", "active_rms_dbfs",
          "lufs", "peak_dbfs", "clip_ratio", "bandwidth50_hz", "lead_sil", "trail_sil")


def silence_edges(x, sr, thr_db=-45.0, block_ms=10.0, min_active_ms=30.0):
    n = int(sr * block_ms / 1000)
    nb = len(x) // n
    if nb == 0:
        return 0.0, 0.0, np.zeros(0, bool)
    blocks = x[: nb * n].reshape(nb, n)
    db = 10 * np.log10(np.mean(blocks ** 2, axis=1) + 1e-12)
    active = db > thr_db
    k = max(1, int(min_active_ms / block_ms))
    run = np.convolve(active.astype(int), np.ones(k, int), "valid") >= k
    if not run.any():
        return len(x) / sr, 0.0, active
    first = int(np.argmax(run))
    last = len(run) - 1 - int(np.argmax(run[::-1])) + k - 1
    return first * block_ms / 1000, (nb - 1 - last) * block_ms / 1000, active


def features(item):
    split, key, speaker, attack, label = item
    path = DATA / split / "flac" / f"{key}.flac"
    x, sr = sf.read(str(path), dtype="float64", always_2d=False)
    if x.ndim > 1:
        x = x.mean(axis=1)
    dur = len(x) / sr
    rms = 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12)
    lead, trail, active = silence_edges(x, sr)
    n = int(sr * 0.01)
    if active.any():
        blocks = x[: len(active) * n].reshape(len(active), n)[active]
        arms = 20 * np.log10(np.sqrt(np.mean(blocks ** 2)) + 1e-12)
    else:
        arms = rms
    try:
        lufs = pyln.Meter(sr).integrated_loudness(x) if dur >= 0.4 else np.nan
    except Exception:
        lufs = np.nan
    peak = 20 * np.log10(np.max(np.abs(x)) + 1e-12)
    clip = float(np.mean(np.abs(x) >= 0.999))
    # effective bandwidth: highest frequency whose Welch PSD is within 50 dB of the PSD maximum
    f, psd = welch(x, sr, nperseg=1024)
    psd_db = 10 * np.log10(psd + 1e-20)
    above = np.where(psd_db > psd_db.max() - 50)[0]
    roll = float(f[above[-1]]) if len(above) else np.nan
    return dict(split=split, key=key, speaker=speaker, attack=attack, algo=ATTACK_NAME[attack], label=label,
                duration=dur, rms_dbfs=rms, active_rms_dbfs=arms, lufs=lufs, peak_dbfs=peak,
                clip_ratio=clip, bandwidth50_hz=roll, lead_sil=lead, trail_sil=trail)


def items():
    for split, info in (("train", "KDFC_train_info.txt"), ("eval", "KDFC_eval_info.txt")):
        for line in open(DATA / "INFO" / info):
            spk, key, _, attack, label = line.split()
            yield split, key, spk, attack, label


def main():
    todo = list(items())
    out = OUT / "quality_features.csv"
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", 24))) as ex, out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        for i, row in enumerate(ex.map(features, todo, chunksize=64)):
            w.writerow(row)
            if i % 20000 == 0:
                print(i, len(todo), flush=True)
    print("wrote", out)


if __name__ == "__main__":
    sys.exit(main())
