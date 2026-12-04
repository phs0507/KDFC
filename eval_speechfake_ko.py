#!/usr/bin/env python3
"""Score SpeechFake-KO with frozen SSL-AASIST checkpoints (Table 5 sources, M0 and equal-budget branches)."""

import argparse
import csv
import json
import os
from math import gcd
from pathlib import Path
import sys

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
from evaluation import compute_eer
from main_ssl_kdfc import make_model, pad_repeat
import run_table5_frozen_ssl as core


class Audio(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        audio, rate = sf.read(row["path"], dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)
        if rate != 16000:
            divisor = gcd(rate, 16000)
            audio = resample_poly(audio, 16000 // divisor, rate // divisor).astype("float32")
        return torch.from_numpy(pad_repeat(audio, 64600).copy())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--ssl", type=Path, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    rows = core.parse_dataset(args.name, {"audio_dir": "/", "protocol": str(args.manifest),
                                          "format": "manifest"})
    config = json.loads((HERE / "config/ssl_before_silence_trim.conf").read_text())
    config.update(batch_size=args.batch_size, use_amp="True")
    config["model_config"].update(ssl_checkpoint_path=str(args.ssl.resolve()), freeze_ssl="True")
    model = make_model(config, "cuda")
    state = torch.load(args.checkpoint, map_location="cpu")
    result = model.load_state_dict(state["backend"], strict=False)
    if result.unexpected_keys or any(not key.startswith("ssl_model.") for key in result.missing_keys):
        raise RuntimeError(result)
    loader = DataLoader(Audio(rows), batch_size=args.batch_size, num_workers=args.workers,
                        pin_memory=True, shuffle=False)
    scores = []
    model.eval()
    with torch.no_grad():
        for audio in loader:
            with torch.cuda.amp.autocast(enabled=True):
                scores.extend(model(audio.cuda(non_blocking=True))[:, 1].float().cpu().tolist())
    scores = np.asarray(scores)
    bona = np.asarray([row["label"] == "bonafide" for row in rows])
    pooled = float(100 * compute_eer(scores[bona], scores[~bona])[0])
    generators = sorted({row["attack"] for row in rows if row["label"] == "spoof"})
    per_generator = {}
    for generator in generators:
        spoof = np.asarray([row["label"] == "spoof" and row["attack"] == generator for row in rows])
        per_generator[generator] = float(100 * compute_eer(scores[bona], scores[spoof])[0])
    result = {
        "name": args.name, "checkpoint_sha256": core.digest(args.checkpoint), "n": len(rows),
        "pooled_eer": pooled, "macro_all": float(np.mean(list(per_generator.values()))),
        "macro_kdfc_train_unseen": float(np.mean([v for k, v in per_generator.items() if k != "SeedVC"])),
        "macro_name_disjoint": float(np.mean([per_generator[k] for k in ("EdgeTTS", "MeloTTS")])),
        "per_generator": per_generator,
    }
    run = args.out / args.name
    run.mkdir(parents=True, exist_ok=True)
    with (run / "scores.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, (*core.FIELDS, "score"))
        writer.writeheader()
        writer.writerows(dict(row, score=float(score)) for row, score in zip(rows, scores))
    core.dump(run / "results.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
