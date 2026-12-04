#!/usr/bin/env python3
"""Channel-augmented KDFC training manifest for SSL-AASIST (class- and generator-stratified).

Every KDFC training utterance is assigned to exactly one of Clean/Codec/RIR/Both (25% each, stratified
by label x attack) with the augmentation code of the equal-budget adaptation (prepare_channel_aug_adaptation.py):
six conventional codecs and a training-only simulated RIR cache (no measured RIRs, no EnCodec/DAC, i.e. no
evaluation-only processing). Writes a run_table5_frozen_ssl.py output directory whose KDFC_train manifest
points to the augmented audio; all other manifests (dev, KDFC evaluation conditions, external evaluation)
are copied unchanged. Already generated audio files are reused.
"""

import argparse
import json
import shutil
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import prepare_channel_aug_adaptation as aug  # noqa: E402
from run_table5_frozen_ssl import digest, dump  # noqa: E402

SEED = 20261203


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=ROOT / "exp_result/table5_frozen_ssl",
                        help="run_table5_frozen_ssl.py output directory (manifests/, prepared.json)")
    parser.add_argument("--out", type=Path, default=ROOT / "exp_result/kdfc_channel_aug")
    parser.add_argument("--audio-out", type=Path, default=ROOT / "data/KDFC_channel_aug_train")
    parser.add_argument("--rir-cache", type=Path, required=True,
                        help="sim_rir_train_seed20270920.npz written by prepare_channel_aug_adaptation.py")
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()
    BASE, OUT, AUDIO, CACHE = args.base, args.out, args.audio_out, args.rir_cache
    if not CACHE.is_file():
        raise FileNotFoundError(CACHE)
    rows = aug.read_manifest(BASE / "manifests/KDFC_train.csv")
    groups = defaultdict(list)
    for r in rows:
        groups[(r["label"], r["attack"])].append(r)
    assigned = []
    for key in sorted(groups):
        ordered = sorted(groups[key], key=lambda r: aug.stable(SEED, "condition", r["key"]))
        assigned += [(r, aug.CONDITIONS[i % 4]) for i, r in enumerate(ordered)]
    jobs, out_rows, counts = [], [], Counter()
    for r, cond in assigned:
        counts[f"{r['label']}:{cond}"] += 1
        item = dict(r)
        if cond != "clean":
            out = AUDIO / cond / f"{r['key']}.flac"
            jobs.append({"source": r["path"], "output": str(out), "condition": cond, "key": r["key"],
                         "label": r["label"],
                         "sample_seed": int(aug.stable(SEED, r["key"], cond)[:15], 16)})
            item["path"] = str(out)
        out_rows.append(item)
    pending = [j for j in jobs if not Path(j["output"]).is_file()]
    print(f"{len(jobs)} augmented, {len(pending)} pending", flush=True)
    records, failures = [], []
    with ProcessPoolExecutor(args.workers, initializer=aug.init_worker, initargs=(str(CACHE),)) as ex:
        for i, fut in enumerate([ex.submit(aug.process, j) for j in pending], 1):
            try:
                records.append(fut.result())
            except Exception as err:  # noqa: BLE001
                failures.append(str(err))
            if i % 5000 == 0:
                print(f"{i}/{len(pending)} failures={len(failures)}", flush=True)
    if failures:
        raise RuntimeError(f"{len(failures)} failures, first: {failures[0]}")

    (OUT / "manifests").mkdir(parents=True, exist_ok=True)
    prepared = json.loads((BASE / "prepared.json").read_text())
    for name in prepared["manifest_hashes"]:
        if name != "KDFC_train":
            shutil.copy2(BASE / "manifests" / f"{name}.csv", OUT / "manifests" / f"{name}.csv")
    aug.write_manifest(OUT / "manifests/KDFC_train.csv", out_rows)
    prepared["manifest_hashes"] = {n: digest(OUT / "manifests" / f"{n}.csv") for n in prepared["manifest_hashes"]}
    prepared["augmentation"] = dict(seed=SEED, rir_cache=str(CACHE), codecs=[c[0] for c in aug.CODECS],
                                    counts=dict(counts), records=len(records))
    dump(OUT / "prepared.json", prepared)
    print(json.dumps(dict(counts), indent=1))


if __name__ == "__main__":
    main()
