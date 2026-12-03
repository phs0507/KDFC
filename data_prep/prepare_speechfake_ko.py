#!/usr/bin/env python3
"""Build a deterministic zero-shot SpeechFake-MD Korean evaluation manifest."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

FIELDS = ("key", "path", "label", "speaker", "attack")
GENERATORS = ("CosyVoice", "EdgeTTS", "MeloTTS", "OpenVoice", "SeedVC")


def stable(seed, value):
    return hashlib.sha256(f"{seed}\0{value}".encode()).hexdigest()


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--per-generator", type=int, default=2500)
    args = parser.parse_args()
    meta = args.repo / "metadata/unpacked_v1/metadata"
    real = [row for row in read_csv(meta / "Real/CommonVoice.csv") if row["language"] == "ko"]
    fake_files = {
        "CosyVoice": meta / "MD/TTS_CosyVoice_ko.csv",
        "EdgeTTS": meta / "MD/TTS_EdgeTTS_ko.csv",
        "MeloTTS": meta / "MD/TTS_MeloTTS_ko.csv",
        "OpenVoice": meta / "MD/VC_OpenVoice_ko.csv",
        "SeedVC": meta / "MD/VC_SeedVC_ko.csv",
    }
    selected = []
    for row in real:
        selected.append({"key": "real:" + row["file"],
                         "path": str((args.audio_root / row["file"]).resolve()),
                         "label": "bonafide", "speaker": row.get("speaker", "-"), "attack": "-"})
    available = {}
    for generator, path in fake_files.items():
        rows = read_csv(path)
        available[generator] = len(rows)
        if len(rows) < args.per_generator:
            raise RuntimeError(f"{generator}: need {args.per_generator}, found {len(rows)}")
        rows = sorted(rows, key=lambda row: stable(args.seed, row["file"]))[:args.per_generator]
        for row in rows:
            selected.append({"key": f"fake:{generator}:{row['file']}",
                             "path": str((args.audio_root / row["file"]).resolve()),
                             "label": "spoof", "speaker": row.get("speaker", "-"),
                             "attack": generator})
    missing = [row["path"] for row in selected if not Path(row["path"]).is_file()]
    if missing:
        raise RuntimeError(f"{len(missing)} selected audio files missing; first={missing[0]}")
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out / "SpeechFake_KO_eval.csv"
    with manifest.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, FIELDS)
        writer.writeheader()
        writer.writerows(selected)
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    audit = {
        "speechfake_commit": "e315a544246df765336bab9595ed552520444c4a",
        "seed": args.seed, "selection": "all released Korean bona fide; fixed equal fake count per generator",
        "real_source": "Common Voice Korean", "n_real": len(real),
        "per_generator": args.per_generator, "available_fake": available,
        "selected_labels": dict(Counter(row["label"] for row in selected)),
        "manifest_sha256": digest,
        "kdfc_train_name_overlap": ["SeedVC"],
        "kdfc_eval_name_overlap": ["CosyVoice", "OpenVoice", "SeedVC"],
        "fully_name_disjoint": ["EdgeTTS", "MeloTTS"],
        "protocol_note": "Derived fixed public-release protocol; the released metadata does not expose the paper's item-level split.",
    }
    (args.out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
