#!/usr/bin/env python3
"""Build leakage-controlled equal-budget MLAAD and KDFC adaptation manifests."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

FIELDS = ("key", "path", "label", "speaker", "attack")
LANGUAGES = ("de", "en", "es", "fr", "it", "pl", "ru", "uk")
BASE_ARCH = {"xtts_v1.1", "xtts_v2", "griffin_lim", "vits"}
BASE_UK_ARCH = {"facebook/mms-tts-ukr", "glow-tts", "griffin_lim", "vits"}
RESERVE_FOLDERS = ("Edge-TTS", "Higgs-Audio-V3", "OmniVoice", "OuteTTS")


def stable(*values):
    return hashlib.sha256("\0".join(map(str, values)).encode()).hexdigest()


def read_manifest(path):
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_manifest(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def language(row):
    return row["key"].split(":", 2)[1]


def choose(rows, count, seed, tag):
    if len(rows) < count:
        raise RuntimeError(f"{tag}: need {count}, found {len(rows)}")
    return sorted(rows, key=lambda row: stable(seed, tag, row["key"]))[:count]


def speaker_from_original(value):
    parts = Path(value).parts
    try:
        index = parts.index("by_book")
        return "/".join(parts[index + 1:index + 3]) or "-"
    except ValueError:
        return "-"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mlaad-root", type=Path, required=True)
    parser.add_argument("--mailabs-root", type=Path, required=True)
    parser.add_argument("--m0-train", type=Path, required=True)
    parser.add_argument("--m0-dev", type=Path, required=True)
    parser.add_argument("--kdfc-train", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--per-language", type=int, default=375)
    parser.add_argument("--require-reserve-audio", action="store_true")
    args = parser.parse_args()

    roots = {"mlaad": args.mlaad_root.resolve(), "mailabs": args.mailabs_root.resolve()}
    m0_train, m0_dev = read_manifest(args.m0_train), read_manifest(args.m0_dev)
    used_originals = set()
    for row in m0_train + m0_dev:
        if row["label"] == "bonafide":
            used_originals.add(str(Path(row["path"]).resolve().relative_to(roots["mailabs"])))

    candidates = defaultdict(dict)
    metadata_counts = Counter()
    meta_paths = [roots["mlaad"] / "fake" / lang / folder / "meta.csv"
                  for lang in LANGUAGES for folder in RESERVE_FOLDERS]
    for meta in meta_paths:
        if not meta.is_file():
            raise FileNotFoundError(meta)
        with meta.open(newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle, delimiter="|"):
                lang = row["language"].strip().split("_")[0]
                if lang not in LANGUAGES:
                    continue
                architecture = row.get("architecture", "").strip()
                base = BASE_UK_ARCH if lang == "uk" else BASE_ARCH
                if architecture in base:
                    metadata_counts["excluded_base_architecture"] += 1
                    continue
                original = row["original_file"].strip().lstrip("/")
                if not original or original in used_originals:
                    metadata_counts["excluded_seen_original"] += 1
                    continue
                real = roots["mailabs"] / original
                remote = row["path"].strip()
                remote = remote[2:] if remote.startswith("./") else remote
                fake = roots["mlaad"] / remote
                item = {
                    "language": lang,
                    "original": original,
                    "real": str(real.resolve()),
                    "fake": str(fake.resolve()),
                    "remote": remote,
                    "speaker": speaker_from_original(original),
                    "attack": (row.get("model_name") or architecture or meta.parent.name).strip(),
                    "architecture": architecture,
                }
                current = candidates[lang].get(original)
                if current is None or stable(args.seed, "fake", remote) < stable(args.seed, "fake", current["remote"]):
                    candidates[lang][original] = item

    reserve, selected_architectures = [], Counter()
    for lang in LANGUAGES:
        pool = list(candidates[lang].values())
        picked = []
        for item in sorted(pool, key=lambda value: stable(args.seed, "reserve", lang, value["original"])):
            if not Path(item["real"]).is_file():
                metadata_counts["missing_real"] += 1
                continue
            picked.append(item)
            if len(picked) == args.per_language:
                break
        if len(picked) != args.per_language:
            raise RuntimeError(f"{lang}: only {len(picked)} unseen-original reserve candidates")
        for item in picked:
            selected_architectures[f"{lang}:{item['architecture']}"] += 1
            group = stable(lang, item["original"])[:20]
            reserve.extend((
                {"key": f"reserve-bona:{lang}:{group}", "path": item["real"],
                 "label": "bonafide", "speaker": item["speaker"], "attack": "-"},
                {"key": f"reserve-spoof:{lang}:{group}", "path": item["fake"],
                 "label": "spoof", "speaker": item["speaker"], "attack": item["attack"]},
            ))

    replay = []
    for lang in LANGUAGES:
        for label in ("bonafide", "spoof"):
            pool = [row for row in m0_train if language(row) == lang and row["label"] == label]
            replay.extend(choose(pool, args.per_language, args.seed, f"replay:{lang}:{label}"))

    kdfc = read_manifest(args.kdfc_train)
    kdfc_add = choose([row for row in kdfc if row["label"] == "bonafide"], 3000,
                      args.seed, "kdfc:bonafide")
    for index in range(1, 7):
        attack = f"A{index:02d}"
        kdfc_add.extend(choose([row for row in kdfc if row["label"] == "spoof" and row["attack"] == attack],
                               500, args.seed, f"kdfc:{attack}"))

    missing = [row["path"] for row in reserve if row["label"] == "spoof" and not Path(row["path"]).is_file()]
    if args.require_reserve_audio and missing:
        raise RuntimeError(f"{len(missing)} selected reserve spoof files are missing")

    args.out.mkdir(parents=True, exist_ok=True)
    write_manifest(args.out / "MLAAD_replay.csv", sorted(replay, key=lambda row: row["key"]))
    write_manifest(args.out / "MLAAD_reserve_add.csv", sorted(reserve, key=lambda row: row["key"]))
    write_manifest(args.out / "KDFC_add.csv", sorted(kdfc_add, key=lambda row: row["key"]))
    write_manifest(args.out / "MplusM_train.csv", sorted(replay + reserve, key=lambda row: row["key"]))
    write_manifest(args.out / "MplusK_train.csv", sorted(replay + kdfc_add, key=lambda row: row["key"]))
    root_prefix = str(roots["mlaad"]) + "/"
    (args.out / "reserve_remote_paths.txt").write_text("\n".join(sorted(
        row["path"][len(root_prefix):] if row["path"].startswith(root_prefix) else row["path"]
        for row in reserve if row["label"] == "spoof")) + "\n")

    def summary(rows):
        return {"total": len(rows), "labels": dict(Counter(row["label"] for row in rows)),
                "languages": dict(Counter(language(row) for row in rows if ":" in row["key"])),
                "attacks": dict(Counter(row["attack"] for row in rows if row["label"] == "spoof"))}

    report = {
        "seed": args.seed,
        "selection_policy": "fixed 8-language and 4-generator-family budget; reserve original_file disjoint from all M0 train/dev",
        "reserve_model_folders": RESERVE_FOLDERS,
        "used_m0_originals": len(used_originals),
        "reserve_candidate_groups": {lang: len(candidates[lang]) for lang in LANGUAGES},
        "selected_architectures": dict(sorted(selected_architectures.items())),
        "missing_reserve_audio": len(missing),
        "replay": summary(replay),
        "mlaad_reserve_add": summary(reserve),
        "kdfc_add": summary(kdfc_add),
        "MplusM": summary(replay + reserve),
        "MplusK": summary(replay + kdfc_add),
    }
    (args.out / "audit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
