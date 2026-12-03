#!/usr/bin/env python3
"""Fixed-update M+M versus M+K adaptation from the same frozen-SSL M0."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import run_table5_frozen_ssl as core

HERE = Path(__file__).resolve().parent
BRANCHES = ("MplusM", "MplusK")
FIELDS = core.FIELDS
TARGETS = core.TARGETS


def combined_digest(*paths):
    digest = hashlib.sha256()
    for path in paths:
        digest.update(Path(path).read_bytes())
    return digest.hexdigest()


def prepare(args):
    args.out.mkdir(parents=True, exist_ok=True)
    manifests = args.out / "manifests"
    manifests.mkdir(exist_ok=True)
    source_files = {}
    for branch in args.branches:
        source_files[f"{branch}_train"] = args.protocols / f"{branch}_train.csv"
    for target in args.targets:
        source_files[target] = args.target_manifests / f"{target}.csv"
    hashes, counts = {}, {}
    for name, source in source_files.items():
        if not source.is_file():
            raise FileNotFoundError(source)
        rows = core.parse_dataset(name, {"audio_dir": "/", "protocol": str(source), "format": "manifest"})
        missing = [row["path"] for row in rows if not Path(row["path"]).is_file()]
        if missing:
            raise RuntimeError(f"{name}: {len(missing)} missing audio files")
        destination = manifests / f"{name}.csv"
        shutil.copyfile(source, destination)
        hashes[name] = core.digest(destination)
        counts[name] = len(rows)
    train_counts = {branch: counts[f"{branch}_train"] for branch in args.branches}
    if len(set(train_counts.values())) != 1:
        raise RuntimeError(f"unequal adaptation budgets: {train_counts}")
    init = __import__("torch").load(args.init, map_location="cpu")
    if "backend" not in init:
        raise ValueError("initial checkpoint has no backend state")
    core.dump(args.out / "prepared.json", {
        "manifest_hashes": hashes,
        "counts": counts,
        "init_sha256": core.digest(args.init),
        "ssl_sha256": core.digest(args.ssl),
        "selection": "fixed final epoch; no target-dev checkpoint selection",
    })


def worker(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    import random
    import numpy as np
    import soundfile as sf
    import torch
    from math import gcd
    from scipy.signal import resample_poly
    from torch.utils.data import DataLoader, Dataset

    from evaluation import compute_eer
    from main_ssl_kdfc import make_model, pad_random, pad_repeat, train_epoch
    from utils import create_optimizer, seed_worker

    prepared = json.loads((args.out / "prepared.json").read_text())
    for name, expected in prepared["manifest_hashes"].items():
        if core.digest(args.out / "manifests" / f"{name}.csv") != expected:
            raise RuntimeError(f"manifest changed after preflight: {name}")
    if core.digest(args.init) != prepared["init_sha256"] or core.digest(args.ssl) != prepared["ssl_sha256"]:
        raise RuntimeError("initial or SSL checkpoint changed after preflight")

    torch.set_num_threads(2)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.cuda.manual_seed_all(args.seed)
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    config = json.loads((HERE / "config/ssl_before_silence_trim.conf").read_text())
    config.update(batch_size=args.batch_size, num_epochs=args.epochs, use_amp="True")
    config["model_config"].update(ssl_checkpoint_path=str(args.ssl), freeze_ssl="True")
    model = make_model(config, "cuda")
    if any(parameter.requires_grad for parameter in model.ssl_model.parameters()):
        raise RuntimeError("SSL encoder was not frozen")

    def restore(backend):
        result = model.load_state_dict(backend, strict=False)
        if result.unexpected_keys or any(not key.startswith("ssl_model.") for key in result.missing_keys):
            raise RuntimeError(f"invalid backend state: {result}")

    initial = torch.load(args.init, map_location="cpu")
    restore(initial["backend"])
    run = args.out / args.branch
    run.mkdir(exist_ok=True)

    class Audio(Dataset):
        def __init__(self, rows, training=False):
            self.rows, self.training = rows, training

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, index):
            row = self.rows[index]
            audio, rate = sf.read(row["path"], dtype="float32", always_2d=True)
            audio = audio.mean(axis=1)
            if rate != 16000:
                divisor = gcd(rate, 16000)
                audio = resample_poly(audio, 16000 // divisor, rate // divisor).astype("float32")
            if len(audio) == 0 or not np.isfinite(audio).all():
                raise ValueError(f"empty/nonfinite audio: {row['path']}")
            crop = pad_random if self.training else pad_repeat
            return torch.from_numpy(crop(audio, 64600).copy()), int(row["label"] == "bonafide")

    generator = torch.Generator().manual_seed(args.seed)

    def loader(rows, training=False):
        return DataLoader(Audio(rows, training), batch_size=args.batch_size,
                          shuffle=training, drop_last=training, num_workers=args.workers,
                          pin_memory=True, worker_init_fn=seed_worker,
                          generator=generator if training else None)

    def rows(name):
        return core.read_rows(args.out, name)

    def score(items):
        model.eval()
        values = []
        with torch.no_grad():
            for audio, _ in loader(items):
                with torch.cuda.amp.autocast(enabled=True):
                    logits = model(audio.cuda(non_blocking=True))
                batch = logits[:, 1].float().cpu().numpy()
                if not np.isfinite(batch).all():
                    raise RuntimeError("nonfinite scores")
                values.extend(batch.tolist())
        return np.asarray(values)

    def eer(items, values):
        labels = np.asarray([item["label"] == "bonafide" for item in items])
        return float(100 * compute_eer(values[labels], values[~labels])[0])

    def backend():
        return {key: value.detach().cpu() for key, value in model.state_dict().items()
                if not key.startswith("ssl_model.")}

    def save(path, state):
        temporary = path.with_suffix(".tmp")
        torch.save(state, temporary)
        temporary.replace(path)

    train_rows = rows(f"{args.branch}_train")
    train_loader = loader(train_rows, True)
    optimization = dict(config["optim_config"], epochs=args.epochs, steps_per_epoch=len(train_loader))
    optimizer, scheduler = create_optimizer((p for p in model.parameters() if p.requires_grad), optimization)
    scaler = torch.cuda.amp.GradScaler(enabled=True)
    last = run / "last.pt"
    start_epoch = 0
    if last.exists():
        state = torch.load(last, map_location="cpu")
        restore(state["backend"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_epoch = state["epoch"] + 1
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        generator.set_state(state["loader_rng"])
    for epoch in range(start_epoch, args.epochs):
        started = time.time()
        loss = train_epoch(train_loader, model, optimizer, scheduler, scaler, "cuda", config)
        if not np.isfinite(loss):
            raise RuntimeError("nonfinite adaptation loss")
        state = {
            "backend": backend(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch,
            "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
            "loader_rng": generator.get_state(),
        }
        save(last, state)
        metric = {"epoch": epoch, "loss": float(loss), "seconds": time.time() - started}
        with (run / "epochs.jsonl").open("a") as handle:
            handle.write(json.dumps(metric) + "\n")
        core.dump(run / "status.json", {"stage": "adapt", **metric})
        print(metric, flush=True)

    state = torch.load(last, map_location="cpu")
    restore(state["backend"])
    final = run / "final.pt"
    save(final, {"backend": state["backend"], "epoch": state["epoch"],
                 "init_sha256": prepared["init_sha256"]})
    checkpoint_hash = core.digest(final)
    results = {}
    for target in args.targets:
        core.dump(run / "status.json", {"stage": "eval", "target": target})
        items = rows(target)
        values = score(items)
        score_path = run / f"{target}_scores.csv"
        with score_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, (*FIELDS, "score"))
            writer.writeheader()
            writer.writerows(dict(item, score=float(value)) for item, value in zip(items, values))
        result = {"pooled_eer": eer(items, values), "n": len(items)}
        if target.startswith("KDFC_"):
            bona = np.asarray([item["label"] == "bonafide" for item in items])
            attacks = sorted({item["attack"] for item in items if item["label"] == "spoof"})
            per_attack = {}
            for attack in attacks:
                spoof = np.asarray([item["attack"] == attack and item["label"] == "spoof" for item in items])
                per_attack[attack] = float(100 * compute_eer(values[bona], values[spoof])[0])
            known = [per_attack[f"A{index:02d}"] for index in range(1, 7)]
            unseen = [per_attack[f"A{index:02d}"] for index in range(13, 22)]
            result.update(K=float(np.mean(known)), U=float(np.mean(unseen)), per_attack=per_attack)
        results[target] = result
        core.dump(run / "results.json", {"checkpoint_sha256": checkpoint_hash,
                  "init_sha256": prepared["init_sha256"], "fixed_epoch": state["epoch"],
                  "targets": results})
    core.dump(run / "status.json", {"stage": "complete", "checkpoint_sha256": checkpoint_hash})


def aggregate(out, branches, targets):
    if tuple(targets) == tuple(TARGETS):
        columns = ("Train", "KC", "KV", "UC", "UV", "19LA", "ASV5", "21DF", "ITW")
        table = []
        for branch in branches:
            result = json.loads((out / branch / "results.json").read_text())["targets"]
            table.append({"Train": branch, "KC": result["KDFC_clean"]["K"],
                          "KV": result["KDFC_both"]["K"], "UC": result["KDFC_clean"]["U"],
                          "UV": result["KDFC_both"]["U"],
                          **{name: result[f"{name}_eval"]["pooled_eer"]
                             for name in ("19LA", "ASV5", "21DF", "ITW")}})
        stem = "equal_budget"
    else:
        columns = ("Train", "Clean-K", "Clean-U", "Codec-K", "Codec-U",
                   "RIR-K", "RIR-U", "Both-K", "Both-U")
        table = []
        for branch in branches:
            result = json.loads((out / branch / "results.json").read_text())["targets"]
            row = {"Train": branch}
            for target, label in (("KDFC_clean", "Clean"), ("KDFC_codec", "Codec"),
                                  ("KDFC_rir", "RIR"), ("KDFC_both", "Both")):
                if target in result:
                    row[f"{label}-K"], row[f"{label}-U"] = result[target]["K"], result[target]["U"]
            table.append(row)
        stem = "channel_aug"
    with (out / f"{stem}_table.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, columns)
        writer.writeheader()
        writer.writerows(table)
    (out / f"{stem}_rows.tex").write_text("\n".join(
        " & ".join([row["Train"]] + [f"{row[column]:.2f}" for column in columns[1:] if column in row]) + r" \\" 
        for row in table) + "\n")


def manager(args):
    import fcntl
    lock = (args.out / "run.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for branch in args.branches:
        status = args.out / branch / "status.json"
        if status.exists() and json.loads(status.read_text()).get("stage") == "complete":
            continue
        command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--branch", branch,
                   "--out", str(args.out), "--init", str(args.init), "--ssl", str(args.ssl),
                   "--gpu", str(args.gpu), "--epochs", str(args.epochs),
                   "--batch-size", str(args.batch_size), "--workers", str(args.workers),
                   "--seed", str(args.seed), "--memory-fraction", str(args.memory_fraction),
                   "--targets", *args.targets, "--branches", *args.branches]
        with (args.out / f"{branch}.log").open("a") as log:
            result = subprocess.run(command, cwd=HERE, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            core.dump(args.out / "manager_status.json", {"stage": "failed", "branch": branch,
                      "returncode": result.returncode})
            raise SystemExit(result.returncode)
    aggregate(args.out, args.branches, args.targets)
    core.dump(args.out / "manager_status.json", {"stage": "complete"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocols", type=Path)
    parser.add_argument("--target-manifests", type=Path)
    parser.add_argument("--out", type=Path, default=HERE / "exp_result/Equal_budget_MLAAD_KDFC")
    parser.add_argument("--init", type=Path, default=HERE / "exp_result/Table5_MLAAD_frozen_bs64_w16/MLAAD/best.pt")
    parser.add_argument("--ssl", type=Path, default=HERE / "pretrained/xlsr2_300m.pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--gpu", default="1")
    parser.add_argument("--memory-fraction", type=float, default=0.96)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--launch", action="store_true")
    parser.add_argument("--manager", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--branch")
    parser.add_argument("--branches", nargs="+", default=list(BRANCHES))
    parser.add_argument("--targets", nargs="+", default=list(TARGETS))
    args = parser.parse_args()
    args.out, args.init, args.ssl = args.out.resolve(), args.init.resolve(), args.ssl.resolve()
    if args.worker:
        worker(args)
        return
    if args.manager:
        manager(args)
        return
    if not args.protocols or not args.target_manifests:
        parser.error("--protocols and --target-manifests are required")
    args.protocols, args.target_manifests = args.protocols.resolve(), args.target_manifests.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    settings = {
        "epochs": args.epochs, "batch_size": args.batch_size, "workers": args.workers,
        "seed": args.seed, "gpu": str(args.gpu), "init": str(args.init), "ssl": str(args.ssl),
        "protocol_audit_sha256": core.digest(args.protocols / "audit.json"),
        "branches": args.branches, "targets": args.targets,
        "runner_sha256": combined_digest(__file__, core.__file__),
    }
    settings_path = args.out / "settings.json"
    if settings_path.exists() and json.loads(settings_path.read_text()) != settings:
        raise ValueError("settings changed; use a new output directory")
    if not settings_path.exists():
        prepare(args)
        core.dump(settings_path, settings)
    if args.prepare:
        return
    command = [sys.executable, str(Path(__file__).resolve()), "--manager",
               "--out", str(args.out), "--init", str(args.init), "--ssl", str(args.ssl),
               "--gpu", str(args.gpu), "--epochs", str(args.epochs),
               "--batch-size", str(args.batch_size), "--workers", str(args.workers),
               "--seed", str(args.seed), "--memory-fraction", str(args.memory_fraction),
               "--targets", *args.targets, "--branches", *args.branches]
    if args.launch:
        with (args.out / "manager.log").open("a") as log:
            child = subprocess.Popen(command, cwd=HERE, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        core.dump(args.out / "pids.json", {"manager": child.pid})
        print(f"Launched equal-budget manager pid={child.pid}; logs={args.out}")
    else:
        os.execv(command[0], command)


if __name__ == "__main__":
    main()
