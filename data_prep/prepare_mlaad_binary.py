#!/usr/bin/env python3
"""Build leak-free MLAAD + M-AILABS binary train/dev manifests.

MLAAD provides spoof files and identifies the corresponding M-AILABS file in
``original_file``. All spoof variants and the bona fide recording associated
with one original file are assigned to the same split. The natural number of
spoof variants is retained; no class rebalancing or resampling is performed.
"""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

FIELDS = ("key", "path", "label", "speaker", "attack")
DEFAULT_LANGUAGES = ("de", "en", "es", "fr", "it", "pl", "ru", "uk")
V3_ARCHITECTURES = {"xtts_v1.1", "xtts_v2", "griffin_lim", "vits"}
V3_UKRAINIAN = {"facebook/mms-tts-ukr", "glow-tts", "griffin_lim", "vits"}


def stable_hex(*values):
    return hashlib.sha256("\0".join(map(str, values)).encode()).hexdigest()


def resolve_fake(dataset_root, meta_path, value):
    value = value.strip()
    relative = value[2:] if value.startswith("./") else value
    candidates = (dataset_root / relative, meta_path.parent / Path(relative).name)
    return next((p.resolve() for p in candidates if p.is_file()), candidates[0].resolve())


def speaker_from_original(value):
    parts = Path(value).parts
    try:
        by_book = parts.index("by_book")
        return "/".join(parts[by_book + 1:by_book + 3]) or "-"
    except ValueError:
        return "-"


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def stats(rows):
    labels = Counter(r["label"] for r in rows)
    languages = Counter(r["key"].split(":", 2)[1] for r in rows)
    attacks = Counter(r["attack"] for r in rows if r["label"] == "spoof")
    return {
        "total": len(rows),
        "labels": dict(sorted(labels.items())),
        "languages": dict(sorted(languages.items())),
        "spoof_attacks": dict(sorted(attacks.items())),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mlaad-root", type=Path, required=True)
    parser.add_argument("--mailabs-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--languages", default=",".join(DEFAULT_LANGUAGES))
    parser.add_argument("--dev-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--max-missing-fraction", type=float, default=0.01)
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--architecture-profile", choices=("all", "v3"), default="all")
    args = parser.parse_args()

    languages = tuple(x.strip() for x in args.languages.split(",") if x.strip())
    if not languages or not 0 < args.dev_fraction < 1:
        parser.error("languages must be nonempty and dev-fraction must be in (0, 1)")
    mlaad_root = args.mlaad_root.resolve()
    mailabs_root = args.mailabs_root.resolve()
    meta_paths = sorted((mlaad_root / "fake").glob("*/*/meta.csv"))
    if not meta_paths:
        raise FileNotFoundError(f"No fake/<language>/<model>/meta.csv under {mlaad_root}")

    groups = defaultdict(lambda: {"real": None, "speaker": "-", "fakes": []})
    audit = Counter()
    seen_fake = set()
    meta_hasher = hashlib.sha256()
    for meta in meta_paths:
        meta_hasher.update(str(meta.relative_to(mlaad_root)).encode() + b"\0")
        meta_hasher.update(meta.read_bytes())
        with meta.open(newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f, delimiter="|")
            required = {"path", "original_file", "language"}
            if not required.issubset(reader.fieldnames or ()):
                raise ValueError(f"Missing columns in {meta}: {reader.fieldnames}")
            for row in reader:
                audit["metadata_rows"] += 1
                language = row["language"].strip().split("_")[0]
                if language not in languages:
                    audit["excluded_language"] += 1
                    continue
                architecture = row.get("architecture", "").strip()
                if args.architecture_profile == "v3":
                    allowed = V3_UKRAINIAN if language == "uk" else V3_ARCHITECTURES
                    if architecture not in allowed:
                        audit["excluded_architecture"] += 1
                        continue
                audit["selected_rows"] += 1
                original = row["original_file"].strip().lstrip("/")
                if not original:
                    audit["missing_original_id"] += 1
                    continue
                fake = resolve_fake(mlaad_root, meta, row["path"])
                real = (mailabs_root / original).resolve()
                if not fake.is_file():
                    audit["missing_fake"] += 1
                    continue
                if not real.is_file():
                    audit["missing_real"] += 1
                    continue
                if str(fake) in seen_fake:
                    audit["duplicate_fake"] += 1
                    continue
                seen_fake.add(str(fake))
                group_key = f"{language}:{original}"
                group = groups[group_key]
                if group["real"] not in (None, real):
                    raise ValueError(f"Conflicting real paths for {group_key}")
                group["real"] = real
                group["speaker"] = speaker_from_original(original)
                attack = (row.get("model_name") or row.get("architecture") or meta.parent.name).strip()
                group["fakes"].append((fake, attack or meta.parent.name))

    considered = audit["selected_rows"]
    missing = audit["missing_fake"] + audit["missing_real"]
    missing_fraction = missing / max(1, considered)
    if not args.allow_incomplete and missing_fraction > args.max_missing_fraction:
        raise RuntimeError(
            f"Missing {missing}/{considered} selected rows ({missing_fraction:.2%}); "
            "download/extract MLAAD and M-AILABS completely or use --allow-incomplete only for audit"
        )
    if not groups:
        raise RuntimeError("No complete MLAAD/M-AILABS pairs found")

    split_rows = {"train": [], "dev": []}
    split_groups = Counter()
    for group_key in sorted(groups):
        language = group_key.split(":", 1)[0]
        group = groups[group_key]
        fraction = int(stable_hex(args.seed, group_key)[:16], 16) / float(16 ** 16)
        split = "dev" if fraction < args.dev_fraction else "train"
        group_id = stable_hex(group_key)[:20]
        split_groups[f"{split}:{language}"] += 1
        split_rows[split].append({
            "key": f"bona:{language}:{group_id}",
            "path": str(group["real"]),
            "label": "bonafide",
            "speaker": group["speaker"],
            "attack": "-",
        })
        for index, (fake, attack) in enumerate(sorted(group["fakes"], key=lambda x: str(x[0]))):
            split_rows[split].append({
                "key": f"spoof:{language}:{group_id}:{index:03d}",
                "path": str(fake),
                "label": "spoof",
                "speaker": group["speaker"],
                "attack": attack,
            })

    for split in ("train", "dev"):
        split_rows[split].sort(key=lambda r: r["key"])
        if {r["label"] for r in split_rows[split]} != {"bonafide", "spoof"}:
            raise RuntimeError(f"{split} does not contain both classes")
        write_csv(args.out / f"MLAAD_{split}.csv", split_rows[split])

    report = {
        "mlaad_root": str(mlaad_root),
        "mailabs_root": str(mailabs_root),
        "languages": languages,
        "seed": args.seed,
        "dev_fraction": args.dev_fraction,
        "class_policy": "natural: all available spoof variants plus one unique bona fide original per original_file",
        "architecture_profile": args.architecture_profile,
        "split_unit": "language + original_file",
        "metadata_sha256": meta_hasher.hexdigest(),
        "audit": dict(sorted(audit.items())),
        "missing_fraction": missing_fraction,
        "group_counts": dict(sorted(split_groups.items())),
        "train": stats(split_rows["train"]),
        "dev": stats(split_rows["dev"]),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"train": report["train"], "dev": report["dev"],
                      "missing_fraction": missing_fraction}, indent=2))


if __name__ == "__main__":
    main()
