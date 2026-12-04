#!/usr/bin/env python3
"""Leading-silence-only FCNN detector following Müller et al. (ASVspoof 2021 Workshop).

Feature: leading-silence duration from librosa.effects.trim(top_db=40). Classifier: two 128-unit hidden
layers, 50 epochs, four seeds. Writes features/ and results.json under exp_result/silence_only_fcnn;
analysis/silence_gbdt.py reuses the cached features.
"""

import argparse
import csv
import json
import math
import os
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import librosa
import numpy as np
import soundfile as sf
import torch
from scipy.interpolate import interp1d
from scipy.optimize import brentq
from sklearn.metrics import accuracy_score, roc_curve
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


@dataclass(frozen=True)
class SplitSpec:
    name: str
    audio_dir: Path
    protocol: Path


REPO = Path(__file__).resolve().parents[1]
KDFC_DATA = Path(os.environ.get("KDFC_DATA", REPO / "data/KDFC"))
LA19 = Path(os.environ.get("LA19_DATA", REPO / "data/ASVspoof2019_LA"))
EXP_ROOT = Path(os.environ.get("KDFC_EXP_ROOT", REPO))
DATASETS = {
    "KDFC": {
        split: SplitSpec(split, KDFC_DATA / split / "flac", KDFC_DATA / "INFO" / f"KDFC_{split}_info.txt")
        for split in ("train", "dev", "eval")
    },
    "19LA": {
        "train": SplitSpec("train", LA19 / "ASVspoof2019_LA_train/flac",
                           LA19 / "ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt"),
        "dev": SplitSpec("dev", LA19 / "ASVspoof2019_LA_dev/flac",
                         LA19 / "ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.dev.trl.txt"),
        "eval": SplitSpec("eval", LA19 / "ASVspoof2019_LA_eval/flac",
                          LA19 / "ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.eval.trl.txt"),
    },
}


def parse_protocol(spec: SplitSpec) -> List[Tuple[str, int, str]]:
    rows = []
    with spec.protocol.open("r", encoding="utf-8") as handle:
        for line in handle:
            fields = line.strip().split()
            if not fields:
                continue
            key = fields[1]
            label = 1 if fields[-1] == "bonafide" else 0
            rows.append((key, label, str(spec.audio_dir / f"{key}.flac")))
    return rows


def leading_silence(task: Tuple[str, int, str]) -> Tuple[str, int, float, int]:
    key, label, path = task
    audio, sr = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)
    _, interval = librosa.effects.trim(audio, top_db=40)
    return key, label, float(interval[0] / sr), int(sr)


def extract_or_load(
    dataset: str, split: str, spec: SplitSpec, cache_dir: Path, workers: int
) -> Tuple[np.ndarray, np.ndarray]:
    cache_path = cache_dir / f"{dataset}_{split}_leading_silence.csv"
    if not cache_path.exists():
        rows = parse_protocol(spec)
        missing = [path for _, _, path in rows if not Path(path).is_file()]
        if missing:
            raise FileNotFoundError(f"{dataset}/{split}: {len(missing)} files missing; first={missing[0]}")
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            measured = list(pool.map(leading_silence, rows, chunksize=64))
        with cache_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["key", "label", "leading_silence_sec", "sample_rate"])
            writer.writerows(measured)

    features, labels = [], []
    with cache_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            features.append(float(row["leading_silence_sec"]))
            labels.append(int(row["label"]))
    return np.asarray(features, dtype=np.float32)[:, None], np.asarray(labels, dtype=np.float32)[:, None]


class SilenceFCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(1, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def eer(labels: np.ndarray, scores: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(labels.astype(int), scores)
    fnr = 1.0 - tpr
    try:
        value = brentq(lambda x: 1.0 - x - interp1d(fpr, tpr)(x), 0.0, 1.0)
    except ValueError:
        value = fpr[np.nanargmin(np.abs(fnr - fpr))]
    return float(100.0 * value)


@torch.no_grad()
def predict(model: nn.Module, features: np.ndarray, batch_size: int) -> np.ndarray:
    loader = DataLoader(TensorDataset(torch.from_numpy(features)), batch_size=batch_size)
    model.eval()
    return np.concatenate([model(batch[0]).cpu().numpy().ravel() for batch in loader])


def train_once(
    seed: int,
    train_x: np.ndarray,
    train_y: np.ndarray,
    dev_x: np.ndarray,
    dev_y: np.ndarray,
    eval_x: np.ndarray,
    eval_y: np.ndarray,
    batch_size: int,
) -> dict:
    set_seed(seed)
    model = SilenceFCNN()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y)),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-6)
    criterion = nn.BCELoss()
    model.train()
    for _ in range(50):
        for features, labels in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(features), labels)
            loss.backward()
            optimizer.step()

    dev_scores = predict(model, dev_x, batch_size)
    eval_scores = predict(model, eval_x, batch_size)
    return {
        "seed": seed,
        "dev_eer_percent": eer(dev_y.ravel(), dev_scores),
        "eval_eer_percent": eer(eval_y.ravel(), eval_scores),
        "dev_accuracy_percent": 100.0 * accuracy_score(dev_y.ravel(), dev_scores >= 0.5),
        "eval_accuracy_percent": 100.0 * accuracy_score(eval_y.ravel(), eval_scores >= 0.5),
    }


def summarize(values: Sequence[dict]) -> dict:
    result = {}
    for key in ("dev_eer_percent", "eval_eer_percent", "dev_accuracy_percent", "eval_accuracy_percent"):
        array = np.asarray([row[key] for row in values], dtype=float)
        result[key] = {"mean": float(array.mean()), "std": float(array.std(ddof=0))}
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", choices=sorted(DATASETS), default=["19LA", "KDFC"])
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1234, 2345, 3456, 4567])
    parser.add_argument("--out", type=Path, default=EXP_ROOT / "exp_result/silence_only_fcnn")
    args = parser.parse_args()

    # This scalar-input network is faster and more reproducible without BLAS
    # thread-pool overhead; feature extraction still uses --workers.
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    all_results = {}
    for dataset in args.datasets:
        arrays = {
            split: extract_or_load(dataset, split, spec, args.out / "features", args.workers)
            for split, spec in DATASETS[dataset].items()
        }
        train_x, train_y = arrays["train"]
        mean = float(train_x.mean())
        std = float(train_x.std())
        if not math.isfinite(std) or std == 0:
            raise ValueError(f"{dataset}: invalid training feature standard deviation {std}")
        normalized = {split: ((x - mean) / std, y) for split, (x, y) in arrays.items()}
        runs = [
            train_once(
                seed,
                *normalized["train"],
                *normalized["dev"],
                *normalized["eval"],
                args.batch_size,
            )
            for seed in args.seeds
        ]
        all_results[dataset] = {
            "counts": {split: int(len(x)) for split, (x, _) in arrays.items()},
            "train_feature_mean_sec": mean,
            "train_feature_std_sec": std,
            "runs": runs,
            "summary": summarize(runs),
        }
        print(dataset, json.dumps(all_results[dataset]["summary"], indent=2))

    output = {
        "paper_recipe": {
            "feature": "leading-silence duration from librosa.effects.trim(top_db=40)",
            "network": "1-128-128-1; ReLU; dropout=0.1; sigmoid",
            "normalization": "training-set mean/std",
            "optimizer": "Adam(lr=0.001, weight_decay=1e-6)",
            "loss": "binary cross entropy",
            "epochs": 50,
            "early_stopping": False,
            "runs": 4,
        },
        "implementation_choice_not_reported_by_paper": {"batch_size": args.batch_size},
        "datasets": all_results,
    }
    with (args.out / "results.json").open("w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2)


if __name__ == "__main__":
    main()
