#!/usr/bin/env python3
"""Train one frozen XLS-R/AASIST model on MLAAD and run Table 5 targets."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import run_table5_frozen_ssl as core

HERE = Path(__file__).resolve().parent
SOURCE = "MLAAD"
DEFAULT_OUT = HERE / "exp_result/Table5_MLAAD_frozen"


def combined_digest(*paths):
    h = hashlib.sha256()
    for path in paths:
        h.update(Path(path).read_bytes())
    return h.hexdigest()


def prepare(args):
    spec = json.loads(args.datasets.read_text())
    names = (SOURCE + "_train", SOURCE + "_dev") + core.TARGETS
    data, audit, errors = {}, {}, []
    for name in names:
        try:
            rows = core.parse_dataset(name, spec[name])
            missing = [row for row in rows if not Path(row["path"]).is_file()]
            audit[name] = {
                "protocol_count": len(rows),
                "missing_count": len(missing),
                "missing": missing,
                "protocol_sha256": core.digest(spec[name]["protocol"]),
            }
            if missing and name not in core.TARGETS[:4]:
                raise ValueError(f"{name}: {len(missing)} missing files")
            data[name] = [row for row in rows if Path(row["path"]).is_file()]
            print(f"{name}: {len(data[name])} available / {len(rows)}", flush=True)
        except (KeyError, ValueError, FileNotFoundError) as error:
            errors.append(str(error))
    core.dump(args.out / "preflight.json", {"datasets": audit, "errors": errors})
    if errors:
        raise RuntimeError("Preflight failed:\n" + "\n".join(errors))

    maps = [{core.base_key(row["key"]): row for row in data[name]}
            for name in core.TARGETS[:4]]
    if any(len(mapping) != len(data[name])
           for mapping, name in zip(maps, core.TARGETS[:4])):
        raise ValueError("Ambiguous KDFC base IDs")
    common = set.intersection(*(set(mapping) for mapping in maps))
    for key in common:
        if len({(mapping[key]["speaker"], mapping[key]["label"]) for mapping in maps}) != 1:
            raise ValueError(f"Paired speaker/label mismatch: {key}")
    clean = maps[0]
    for name, mapping in zip(core.TARGETS[:4], maps):
        data[name] = [dict(mapping[key], attack=clean[key]["attack"]) for key in sorted(common)]

    train_paths = {row["path"] for row in data[SOURCE + "_train"]}
    dev_paths = {row["path"] for row in data[SOURCE + "_dev"]}
    if train_paths & dev_paths:
        raise ValueError("MLAAD train/dev file overlap")
    hashes = {}
    for name, rows in data.items():
        path = args.out / "manifests" / (name + ".csv")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, core.FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        hashes[name] = core.digest(path)
    core.dump(args.out / "prepared.json", {
        "manifest_hashes": hashes,
        "paired_count": len(common),
        "ssl_sha256": core.digest(args.ssl),
        "source_config": spec,
    })


def aggregate(out):
    result = json.loads((out / SOURCE / "results.json").read_text())["targets"]
    row = {
        "Train": SOURCE,
        "KC": result["KDFC_clean"]["K"],
        "KV": result["KDFC_both"]["K"],
        "UC": result["KDFC_clean"]["U"],
        "UV": result["KDFC_both"]["U"],
        **{name: result[name + "_eval"]["pooled_eer"]
           for name in ("19LA", "ASV5", "21DF", "ITW")},
    }
    columns = ("Train", "KC", "KV", "UC", "UV", "19LA", "ASV5", "21DF", "ITW")
    with (out / "table5_mlaad.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, columns)
        writer.writeheader()
        writer.writerow(row)
    values = " & ".join([SOURCE] + [f"{row[c]:.2f}" for c in columns[1:]])
    (out / "table5_mlaad_row.tex").write_text(values + r" \\" + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", type=Path, required=False)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--ssl", type=Path, default=HERE / "pretrained/xlsr2_300m.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--gpu", default="1")
    parser.add_argument("--memory-fraction", type=float, default=0.96)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--launch", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.out, args.ssl = args.out.resolve(), args.ssl.resolve()
    args.source = SOURCE
    args.worker_smoke = False

    core.SOURCES = (SOURCE,)
    if args.status:
        status = args.out / SOURCE / "status.json"
        print(status.read_text() if status.exists() else "not started")
        return
    if args.worker:
        core.worker(args)
        aggregate(args.out)
        return
    if not args.datasets or args.epochs < 1 or args.batch_size < 2:
        parser.error("--datasets, epochs >= 1, and batch-size >= 2 are required")
    args.datasets = args.datasets.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    settings = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "workers": args.workers,
        "seed": args.seed,
        "ssl": str(args.ssl),
        "datasets_sha256": core.digest(args.datasets),
        "runner_sha256": combined_digest(__file__, core.__file__),
    }
    settings_file = args.out / "settings.json"
    if settings_file.exists() and json.loads(settings_file.read_text()) != settings:
        raise ValueError("Settings changed: use a new --out directory to avoid mixing runs")
    if not settings_file.exists():
        prepare(args)
        core.dump(settings_file, settings)
    if args.prepare:
        return

    command = [
        sys.executable, str(Path(__file__).resolve()), "--worker",
        "--out", str(args.out), "--ssl", str(args.ssl), "--gpu", str(args.gpu),
        "--epochs", str(args.epochs), "--batch-size", str(args.batch_size),
        "--workers", str(args.workers), "--seed", str(args.seed),
        "--memory-fraction", str(args.memory_fraction),
    ]
    log = args.out / "MLAAD.log"
    if args.launch:
        with log.open("a") as handle:
            child = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, cwd=HERE, start_new_session=True)
        core.dump(args.out / "pids.json", {"worker": child.pid})
        print(f"Launched MLAAD worker pid={child.pid}; log={log}")
    else:
        os.execv(command[0], command)


if __name__ == "__main__":
    main()
