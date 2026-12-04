#!/usr/bin/env python3
import argparse
import json
import os
import shutil
import sys
import warnings
from importlib import import_module
from pathlib import Path
from shutil import copy
from typing import Dict, Iterable, List, Tuple

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
from torch import Tensor
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from evaluation import calculate_tDCF_EER
from utils import create_optimizer, seed_worker, set_seed, str_to_bool


ROOT = Path(__file__).resolve().parents[1]
PKG_ROOT = Path(__file__).resolve().parent


def resolve_path(path: str, *, base: Path = ROOT) -> Path:
    p = Path(path).expanduser()
    if p.is_absolute():
        return p
    candidates = [Path.cwd() / p, PKG_ROOT / p, base / p]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return (Path.cwd() / p).resolve()


def load_config(path: str) -> Dict:
    config_path = resolve_path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        cfg = json.load(handle)
    cfg["_config_path"] = str(config_path)
    return cfg


def amp_enabled(config: Dict, device: str) -> bool:
    return device == "cuda" and str_to_bool(config.get("use_amp", "False"))


def parse_info(path: Path, *, with_labels: bool) -> Tuple[List[str], Dict[str, int]]:
    ids: List[str] = []
    labels: Dict[str, int] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            _, key, _, _, label = line.strip().split(" ")
            ids.append(key)
            if with_labels:
                labels[key] = 1 if label == "bonafide" else 0
    return ids, labels


def pad_repeat(x: np.ndarray, max_len: int) -> np.ndarray:
    if x.shape[0] >= max_len:
        return x[:max_len]
    repeats = int(max_len / max(1, x.shape[0])) + 1
    return np.tile(x, repeats)[:max_len]


def pad_random(x: np.ndarray, max_len: int) -> np.ndarray:
    if x.shape[0] >= max_len:
        start = np.random.randint(x.shape[0] - max_len + 1)
        return x[start:start + max_len]
    return pad_repeat(x, max_len)


class KdfcTrainDataset(Dataset):
    def __init__(self, ids: List[str], labels: Dict[str, int], audio_dir: Path, cut: int):
        self.ids = ids
        self.labels = labels
        self.audio_dir = audio_dir
        self.cut = cut

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int):
        key = self.ids[index]
        x, _ = sf.read(str(self.audio_dir / f"{key}.flac"), dtype="float32")
        if x.ndim > 1:
            x = np.mean(x, axis=1)
        return Tensor(pad_random(x, self.cut)), self.labels[key]


class KdfcEvalDataset(Dataset):
    def __init__(self, ids: List[str], audio_dir: Path, cut: int):
        self.ids = ids
        self.audio_dir = audio_dir
        self.cut = cut

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int):
        key = self.ids[index]
        x, _ = sf.read(str(self.audio_dir / f"{key}.flac"), dtype="float32")
        if x.ndim > 1:
            x = np.mean(x, axis=1)
        return Tensor(pad_repeat(x, self.cut)), key


def loader_kwargs(config: Dict) -> Dict:
    workers = int(config.get("num_workers", 4))
    kwargs = {
        "batch_size": int(config["batch_size"]),
        "num_workers": workers,
        "pin_memory": True,
    }
    if workers > 0:
        kwargs["persistent_workers"] = str_to_bool(config.get("persistent_workers", "True"))
        kwargs["prefetch_factor"] = int(config.get("prefetch_factor", 2))
    return kwargs


def make_model(config: Dict, device: str):
    model_config = dict(config["model_config"])
    arch = model_config["architecture"]
    module = import_module(f"models.{arch}")
    model = module.Model(model_config, device).to(device)
    n_total = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"model params: total={n_total} trainable={n_trainable}")
    return model


def normalize_state_dict(state):
    if isinstance(state, dict):
        for key in ("state_dict", "model", "model_state_dict"):
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break
    if isinstance(state, dict) and any(k.startswith("module.") for k in state):
        state = {k[len("module."):] if k.startswith("module.") else k: v for k, v in state.items()}
    return state


def load_weights(model, path: Path, device: str, strict: bool = True) -> None:
    state = normalize_state_dict(torch.load(path, map_location=device))
    try:
        model.load_state_dict(state, strict=strict)
    except RuntimeError as exc:
        if strict:
            raise
        print(f"Non-strict load warning: {exc}")
        incompatible = model.load_state_dict(state, strict=False)
        print(f"missing={len(incompatible.missing_keys)} unexpected={len(incompatible.unexpected_keys)}")
    print(f"Model loaded: {path}")


def read_trial_lines(trial_path: Path) -> List[str]:
    with trial_path.open("r", encoding="utf-8") as handle:
        return handle.readlines()


def produce_scores(loader, model, device: str, save_path: Path, trial_path: Path, config: Dict) -> None:
    model.eval()
    trial_lines = read_trial_lines(trial_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    ids: List[str] = []
    scores: List[float] = []
    with torch.no_grad():
        for batch_x, batch_ids in tqdm(loader, desc=f"eval:{save_path.parent.name}"):
            batch_x = batch_x.to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=amp_enabled(config, device)):
                out = model(batch_x)
                if isinstance(out, tuple):
                    out = out[-1]
            ids.extend(batch_ids)
            scores.extend(out[:, 1].detach().cpu().numpy().ravel().tolist())

    if len(trial_lines) != len(ids):
        raise RuntimeError(f"trial/score length mismatch: {len(trial_lines)} vs {len(ids)}")
    with save_path.open("w", encoding="utf-8") as handle:
        for utt_id, score, trial in zip(ids, scores, trial_lines):
            _, key, _, src, label = trial.strip().split(" ")
            if key != utt_id:
                raise RuntimeError(f"trial order mismatch: {key} != {utt_id}")
            handle.write(f"{utt_id} {src} {label} {score}\n")
    print(f"Scores saved: {save_path}")


def make_train_loaders(config: Dict, seed: int):
    data_root = resolve_path(config["database_path"])
    cut = int(config["model_config"].get("nb_samp", 64600))
    train_ids, train_labels = parse_info(data_root / "INFO/KDFC_train_info.txt", with_labels=True)
    dev_ids, _ = parse_info(data_root / "INFO/KDFC_dev_info.txt", with_labels=False)
    kwargs = loader_kwargs(config)
    gen = torch.Generator()
    gen.manual_seed(seed)
    train_loader = DataLoader(
        KdfcTrainDataset(train_ids, train_labels, data_root / "train/flac", cut),
        shuffle=True,
        drop_last=True,
        worker_init_fn=seed_worker,
        generator=gen,
        **kwargs,
    )
    dev_loader = DataLoader(
        KdfcEvalDataset(dev_ids, data_root / "dev/flac", cut),
        shuffle=False,
        drop_last=False,
        **kwargs,
    )
    return train_loader, dev_loader, data_root / "INFO/KDFC_dev_info.txt"


def eval_set_from_config(config: Dict, eval_name: str) -> Tuple[Path, Path]:
    eval_sets = config.get("eval_sets", {})
    if eval_name not in eval_sets:
        raise KeyError(f"Unknown eval_name={eval_name}; choices={sorted(eval_sets)}")
    item = eval_sets[eval_name]
    return resolve_path(item["audio_dir"]), resolve_path(item["trial_path"])


def make_eval_loader(config: Dict, audio_dir: Path, trial_path: Path):
    cut = int(config["model_config"].get("nb_samp", 64600))
    ids, _ = parse_info(trial_path, with_labels=False)
    return DataLoader(
        KdfcEvalDataset(ids, audio_dir, cut),
        shuffle=False,
        drop_last=False,
        **loader_kwargs(config),
    )


def train_epoch(loader, model, optimizer, scheduler, scaler, device: str, config: Dict) -> float:
    model.train()
    if hasattr(model, "ssl_model") and getattr(model.ssl_model, "freeze", False):
        model.ssl_model.eval()
    criterion = nn.CrossEntropyLoss(weight=torch.FloatTensor([0.1, 0.9]).to(device))
    running = 0.0
    count = 0
    for batch_x, batch_y in tqdm(loader, desc="train"):
        batch_x = batch_x.to(device, non_blocking=True)
        batch_y = batch_y.view(-1).long().to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=amp_enabled(config, device)):
            out = model(batch_x)
            if isinstance(out, tuple):
                out = out[-1]
            loss = criterion(out, batch_y)
        optimizer.zero_grad(set_to_none=True)
        prev_scale = scaler.get_scale()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if scheduler is not None and scaler.get_scale() >= prev_scale:
            scheduler.step()
        running += float(loss.item()) * batch_x.size(0)
        count += batch_x.size(0)
    return running / max(1, count)


def calculate_scores_eer(score_path: Path, trial_path: Path, output_path: Path) -> float:
    return calculate_tDCF_EER(
        cm_scores_file=score_path,
        asv_score_file=None,
        output_file=output_path,
    )[0]


def run_eval(args, config: Dict, model, device: str, model_tag: Path) -> None:
    audio_dir = resolve_path(args.eval_audio_dir) if args.eval_audio_dir else None
    trial_path = resolve_path(args.eval_trial_path) if args.eval_trial_path else None
    if audio_dir is None or trial_path is None:
        audio_dir, trial_path = eval_set_from_config(config, args.eval_name)
    eval_dir = model_tag / f"eval_{args.eval_name}"
    score_path = eval_dir / config.get("eval_output", "eval_scores_using_best_dev_model.txt")
    loader = make_eval_loader(config, audio_dir, trial_path)
    produce_scores(loader, model, device, score_path, trial_path, config)
    calculate_scores_eer(score_path, trial_path, eval_dir / "loaded_model_t-DCF_EER.txt")


def main() -> None:
    parser = argparse.ArgumentParser(description="KDFC SSL-AASIST train/eval pipeline")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output_dir", default="exp_result")
    parser.add_argument("--experiment_name", default=None)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--eval_name", default="clean")
    parser.add_argument("--eval_audio_dir", default=None)
    parser.add_argument("--eval_trial_path", default=None)
    parser.add_argument("--model_path", default=None)
    parser.add_argument("--strict_load", action="store_true")
    parser.add_argument("--allow_cpu", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(args.seed, config)
    if args.model_path:
        config["model_path"] = str(resolve_path(args.model_path))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and not args.allow_cpu:
        raise RuntimeError("GPU not detected. Use --allow_cpu only for smoke tests.")
    print(f"Device: {device}")

    exp_name = args.experiment_name or config.get("experiment_name") or Path(config["_config_path"]).stem
    model_tag = resolve_path(args.output_dir) / exp_name
    model_tag.mkdir(parents=True, exist_ok=True)
    config_copy = model_tag / "config.conf"
    if not args.eval:
        copy(config["_config_path"], config_copy)

    model = make_model(config, device)

    if args.eval:
        if "model_path" not in config:
            raise ValueError("--model_path or config['model_path'] is required for --eval")
        load_weights(model, resolve_path(config["model_path"]), device, strict=args.strict_load)
        run_eval(args, config, model, device, model_tag)
        return

    train_loader, dev_loader, dev_trial_path = make_train_loaders(config, args.seed)
    optim_config = dict(config["optim_config"])
    optim_config["epochs"] = int(config["num_epochs"])
    optim_config["steps_per_epoch"] = len(train_loader)
    optimizer, scheduler = create_optimizer((p for p in model.parameters() if p.requires_grad), optim_config)
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled(config, device))

    weights_dir = model_tag / "weights"
    metrics_dir = model_tag / "metrics"
    weights_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(model_tag)
    best_dev = float("inf")
    try:
        for epoch in range(int(config["num_epochs"])):
            print(f"Start epoch {epoch:03d}")
            loss = train_epoch(train_loader, model, optimizer, scheduler, scaler, device, config)
            dev_score = metrics_dir / "dev_score.txt"
            produce_scores(dev_loader, model, device, dev_score, dev_trial_path, config)
            dev_eer = calculate_scores_eer(dev_score, dev_trial_path, metrics_dir / f"dev_t-DCF_EER_{epoch:03d}epo.txt")
            if dev_eer <= best_dev:
                best_dev = dev_eer
                torch.save(model.state_dict(), weights_dir / "best.pth")
                # dev_score.txt is overwritten every epoch; keep the scores of the selected checkpoint.
                shutil.copyfile(dev_score, metrics_dir / "best_dev_score.txt")
            writer.add_scalar("loss", loss, epoch)
            writer.add_scalar("dev_eer", dev_eer, epoch)
            writer.add_scalar("best_dev_eer", best_dev, epoch)
            writer.flush()
            print(f"epoch={epoch:03d} loss={loss:.6f} dev_eer={dev_eer:.4f}")
    finally:
        writer.close()

    print(f"Training complete. best_dev_eer={best_dev:.4f}")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=FutureWarning)
    main()
