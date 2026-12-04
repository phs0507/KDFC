#!/usr/bin/env python3
"""Create fixed-budget Clean/Codec/RIR/Both manifests for the channel-augmented equal-budget adaptation."""

import argparse
import csv
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_eval as audio_ops

FIELDS = ("key", "path", "label", "speaker", "attack")
CONDITIONS = ("clean", "codec", "rir", "both")
CODECS = (
    ("aac", ["-c:a", "aac", "-b:a", "{value}k"], (32, 40, 56)),
    ("opus", ["-c:a", "libopus", "-b:a", "{value}k"], (12, 20, 24)),
    ("mp3", ["-c:a", "libmp3lame", "-b:a", "{value}k"], (32, 40, 56)),
    ("vorbis", ["-c:a", "libvorbis", "-q:a", "{value}"], (0, 2, 4)),
    ("amrwb", ["-c:a", "libvo_amrwbenc", "-b:a", "{value}k"], (8.85, 15.85, 23.05)),
    ("speex", ["-c:a", "libspeex", "-b:a", "{value}k"], (8, 16, 24)),
)

_RIRS = None
_RIR_PARAMS = None


def stable(*values):
    return hashlib.sha256("\0".join(map(str, values)).encode()).hexdigest()


def read_manifest(path):
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_manifest(path, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def init_worker(cache):
    global _RIRS, _RIR_PARAMS
    audio_ops.configure_runtime_threads()
    _RIRS, _RIR_PARAMS = audio_ops.load_sim_cache(Path(cache))


def generate_rir(index_seed):
    index, seed = index_seed
    rng = random.Random(seed)
    impulse, params = audio_ops.generate_rir(audio_ops.SIM_CACHE_FS, rng)
    pre_delay_ms = rng.uniform(*audio_ops.RIR_PREDELAY_MS_RANGE)
    pre_delay = int(audio_ops.SIM_CACHE_FS * pre_delay_ms / 1000.0)
    if pre_delay:
        impulse = np.pad(impulse, (pre_delay, 0))
    params["alpha"] = rng.uniform(*audio_ops.RIR_ALPHA_RANGE)
    params["pre_delay_ms"] = pre_delay_ms
    return index, impulse.astype(np.float32), params


def build_rir_cache(path, seed, workers):
    total = 432
    tasks = [(index, int(stable(seed, "rir-cache", index)[:15], 16))
             for index in range(total)]
    entries = [None] * total
    with ProcessPoolExecutor(max_workers=workers) as executor:
        for done, result in enumerate(executor.map(generate_rir, tasks), 1):
            index, impulse, params = result
            entries[index] = (impulse, params)
            if done % 24 == 0 or done == total:
                print(f"Simulated RIR cache: {done}/{total}", flush=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary,
                        h_list=np.array([entry[0] for entry in entries], dtype=object),
                        params_list=np.array([entry[1] for entry in entries], dtype=object),
                        fs=np.array([audio_ops.SIM_CACHE_FS]))
    temporary.replace(path)


def process(job):
    source, output = Path(job["source"]), Path(job["output"])
    if output.is_file():
        return job
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.stem + ".partial.flac")
    temporary.unlink(missing_ok=True)
    rng = random.Random(job["sample_seed"])
    condition = job["condition"]
    codec_name = codec_note = None
    rir_params = None
    codec_source = source
    encoded = None
    try:
        if condition in ("codec", "both"):
            codec_index = int(stable(job["sample_seed"], "codec"), 16) % len(CODECS)
            codec_name, template, values = CODECS[codec_index]
            value = values[int(stable(job["sample_seed"], "rate"), 16) % len(values)]
            codec_args = [part.format(value=value) for part in template]
            codec_note = f"{codec_name}@{value}"
            if condition == "codec":
                audio_ops.apply_codec_ffmpeg(source, temporary, codec_args, output.parent)
            else:
                encoded = output.with_name(output.stem + ".codec.flac")
                encoded.unlink(missing_ok=True)
                audio_ops.apply_codec_ffmpeg(source, encoded, codec_args, output.parent)
                codec_source = encoded
        if condition in ("rir", "both"):
            rir_params = audio_ops.apply_rir_sim_cached(
                codec_source, temporary, rng, _RIRS, _RIR_PARAMS)
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
        if encoded is not None:
            encoded.unlink(missing_ok=True)
    return {**job, "codec": codec_note, "rir": rir_params}


def assign(rows, replay_keys, seed):
    grouped = defaultdict(list)
    for row in rows:
        origin = "replay" if row["key"] in replay_keys else "add"
        grouped[(origin, row["label"])].append(row)
    assigned = []
    for (origin, label), group in sorted(grouped.items()):
        ordered = sorted(group, key=lambda row: stable(seed, "condition", row["key"], row["path"]))
        for index, row in enumerate(ordered):
            assigned.append((row, CONDITIONS[index % len(CONDITIONS)], origin))
    return assigned


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocols", type=Path, required=True)
    parser.add_argument("--audio-out", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20270920)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    args.protocols, args.audio_out, args.out = (p.resolve() for p in
                                                (args.protocols, args.audio_out, args.out))
    args.audio_out.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)
    cache = args.out / f"sim_rir_train_seed{args.seed}.npz"
    if not cache.is_file():
        build_rir_cache(cache, args.seed, args.workers)

    replay = read_manifest(args.protocols / "MLAAD_replay.csv")
    replay_keys = {row["key"] for row in replay}
    branches = ("MplusM", "MplusK")
    branch_assignments = {}
    unique_jobs = {}
    for branch in branches:
        rows = read_manifest(args.protocols / f"{branch}_train.csv")
        branch_assignments[branch] = assign(rows, replay_keys, args.seed)
        for row, condition, origin in branch_assignments[branch]:
            if condition == "clean":
                continue
            identity = stable(args.seed, row["path"], condition)[:24]
            output = args.audio_out / condition / f"{identity}.flac"
            unique_jobs[str(output)] = {
                "source": row["path"], "output": str(output), "condition": condition,
                "sample_seed": int(stable(args.seed, row["key"], row["path"], condition)[:15], 16),
                "key": row["key"], "origin": origin, "label": row["label"],
            }

    jobs = list(unique_jobs.values())
    pending_jobs = [job for job in jobs if not Path(job["output"]).is_file()]
    print(f"Channel augmentation: {len(jobs)} unique augmented, {len(pending_jobs)} pending", flush=True)
    records = []
    failures = []
    if pending_jobs:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker,
                                 initargs=(str(cache),)) as executor:
            pending, cursor, done = set(), 0, 0
            limit = max(64, args.workers * 4)
            while cursor < len(pending_jobs) or pending:
                while cursor < len(pending_jobs) and len(pending) < limit:
                    pending.add(executor.submit(process, pending_jobs[cursor]))
                    cursor += 1
                completed, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in completed:
                    done += 1
                    try:
                        records.append(future.result())
                    except Exception as error:
                        failures.append(str(error))
                        if len(failures) <= 10:
                            print(f"[failure] {error}", flush=True)
                    if done % 250 == 0 or done == len(pending_jobs):
                        print(f"Channel augmentation progress: {done}/{len(pending_jobs)}, failures={len(failures)}",
                              flush=True)
    if failures:
        (args.out / "failures.json").write_text(json.dumps(failures, indent=2) + "\n")
        raise RuntimeError(f"{len(failures)} augmentations failed")

    audit = {"seed": args.seed, "rir": "training-only simulated cache", "cache": str(cache),
             "codecs": [entry[0] for entry in CODECS], "branches": {}}
    for branch in branches:
        output_rows, counts = [], Counter()
        for row, condition, origin in branch_assignments[branch]:
            item = dict(row)
            if condition != "clean":
                identity = stable(args.seed, row["path"], condition)[:24]
                item["path"] = str(args.audio_out / condition / f"{identity}.flac")
                if not Path(item["path"]).is_file():
                    raise FileNotFoundError(item["path"])
            item["key"] = f"e3-{condition}:{row['key']}"  # key prefix kept as in the paper runs
            output_rows.append(item)
            counts[f"{origin}:{row['label']}:{condition}"] += 1
        write_manifest(args.out / f"{branch}_aug_train.csv", output_rows)
        audit["branches"][f"{branch}_aug"] = {"total": len(output_rows), "counts": dict(counts)}
    (args.out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
