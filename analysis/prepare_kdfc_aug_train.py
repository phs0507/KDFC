#!/usr/bin/env python3
"""KDFC-trained SSL-AASIST with standard channel augmentation (reviewer 537F).

Every KDFC training utterance is assigned to exactly one of Clean/Codec/RIR/Both (25% each, stratified
by label x attack), reusing the E3 augmentation code: six conventional codecs and a training-only
simulated RIR cache (no measured RIRs, no Encodec/DAC, i.e. no evaluation-only processing).
Writes a Table 5 runner directory whose KDFC_train manifest points to the augmented audio; all
other manifests (dev, KDFC eval conditions, external eval) are copied unchanged.
"""

import json
import shutil
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import prepare_channel_aug_adaptation as e3  # noqa: E402
from run_table5_frozen_ssl import digest, dump  # noqa: E402

SEED = 20261203
BASE = ROOT / "exp_result/Table5_frozen_bs64_w16"
OUT = ROOT / "exp_result/Rebuttal_KDFC_aug_SSL"
AUDIO = ROOT / "data/KDFC_aug_train"
CACHE = ROOT / "protocols/E3_channel_aug_seed20270920/sim_rir_train_seed20270920.npz"


def main():
    rows = e3.read_manifest(BASE / "manifests/KDFC_train.csv")
    groups = defaultdict(list)
    for r in rows:
        groups[(r["label"], r["attack"])].append(r)
    assigned = []
    for key in sorted(groups):
        ordered = sorted(groups[key], key=lambda r: e3.stable(SEED, "condition", r["key"]))
        assigned += [(r, e3.CONDITIONS[i % 4]) for i, r in enumerate(ordered)]
    jobs, out_rows, counts = [], [], Counter()
    for r, cond in assigned:
        counts[f"{r['label']}:{cond}"] += 1
        item = dict(r)
        if cond != "clean":
            out = AUDIO / cond / f"{r['key']}.flac"
            jobs.append({"source": r["path"], "output": str(out), "condition": cond, "key": r["key"],
                         "label": r["label"],
                         "sample_seed": int(e3.stable(SEED, r["key"], cond)[:15], 16)})
            item["path"] = str(out)
        out_rows.append(item)
    pending = [j for j in jobs if not Path(j["output"]).is_file()]
    print(f"{len(jobs)} augmented, {len(pending)} pending", flush=True)
    records, failures = [], []
    with ProcessPoolExecutor(24, initializer=e3.init_worker, initargs=(str(CACHE),)) as ex:
        for i, fut in enumerate([ex.submit(e3.process, j) for j in pending], 1):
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
    e3.write_manifest(OUT / "manifests/KDFC_train.csv", out_rows)
    prepared["manifest_hashes"] = {n: digest(OUT / "manifests" / f"{n}.csv") for n in prepared["manifest_hashes"]}
    prepared["augmentation"] = dict(seed=SEED, rir_cache=str(CACHE), codecs=[c[0] for c in e3.CODECS],
                                    counts=dict(counts), records=len(records))
    dump(OUT / "prepared.json", prepared)
    print(json.dumps(dict(counts), indent=1))


if __name__ == "__main__":
    main()
