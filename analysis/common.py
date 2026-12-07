"""Shared paths, loaders and metrics for the score-level analyses in analysis/.

Every script here re-aggregates existing score files; none of them runs a model.
"""

import csv
import json
import os
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
KDFC_DATA = Path(os.environ.get("KDFC_DATA", REPO / "data/KDFC"))
EXP_ROOT = Path(os.environ.get("KDFC_EXP_ROOT", REPO))
RES = EXP_ROOT / "exp_result"
META = KDFC_DATA / "INFO/eval_processing_plan.jsonl"
OUT = REPO / "results"
CONDS = ("Clean", "Codec", "RIR", "Both")

# Experiment layout (directories under exp_result/, as written by the commands in docs/reproduce.md)
TABLE4 = RES / "table4"                    # <model>/eval_<cond>/ and eval_dev/ (main.py / main_ssl_kdfc.py --eval)
SILENCE_TRIM = RES / "silence_trim"        # same layout, models retrained on silence-trimmed audio
TABLE5 = RES / "table5_frozen_ssl"         # KDFC/, 19LA/, ASV5/ (run_table5_frozen_ssl.py)
MLAAD = RES / "mlaad_frozen_ssl"           # MLAAD/ = M0 (run_mlaad_frozen_ssl.py)
EQUAL_BUDGET = RES / "equal_budget"        # MplusM/, MplusK/ (run_equal_budget_adaptation.py)
EQUAL_BUDGET_AUG = RES / "equal_budget_aug"  # MplusM_aug/, MplusK_aug/
KDFC_AUG = RES / "kdfc_channel_aug"        # KDFC/ = KDFC-trained SSL-AASIST with channel augmentation
LOUDNORM = RES / "loudnorm_eval"           # <model>/eval_clean/ on loudness-normalized audio
SPEECHFAKE = RES / "speechfake_ko"         # <name>/scores.csv (eval_speechfake_ko.py)
SILENCE_ONLY = RES / "silence_only_fcnn"   # features/ (analysis/silence_only_fcnn.py)
SCORE_FILE = "eval_scores_using_best_dev_model.txt"
TABLE4_MODELS = ("RawNet2", "RawGAT-ST", "AASIST", "SSL-AASIST")

# The paper's evaluation cohort. Set KDFC_EXPECT_COHORT=0 for other subsets (e.g. a rebuilt set with fewer generators).
EXPECTED_COHORT = (101897, 7284)
CHECK_COHORT = os.environ.get("KDFC_EXPECT_COHORT", "1") != "0"


def seed_run(branch, seed):
    """Run directory of an equal-budget branch; seed 1234 is the paper run."""
    base = EQUAL_BUDGET_AUG if branch.endswith("_aug") else EQUAL_BUDGET
    if seed != 1234:
        base = base.with_name(f"{base.name}_seed{seed}")
    return base / branch


KNOWN = ("GPT-SoVITS", "XTTS", "Zonos", "fish-speech", "RVC", "seed-vc")
UNSEEN = ("OpenVoice", "chatterbox", "CosyVoice", "FreeVC", "Diff-HierVC", "taco2",
          "supertonic", "elevenlabs-python", "typecast-python")
NICE = {"fish-speech": "Fish-Speech", "seed-vc": "SeedVC", "taco2": "Tacotron2",
        "chatterbox": "Chatterbox", "supertonic": "SuperTonic",
        "elevenlabs-python": "ElevenLabs", "typecast-python": "Typecast"}
CODECS = ("aac", "mp3", "opus", "vorbis", "amrwb", "speex", "encodec", "dac")
CODEC_NAMES = {"aac": "AAC", "mp3": "MP3", "opus": "Opus", "vorbis": "Vorbis", "amrwb": "AMR-WB",
               "speex": "Speex", "encodec": "EnCodec", "dac": "DAC"}
RIRS = ("sim", "meas-A", "meas-B", "meas-C")  # measured buckets mild/mid/strong = wet ranges A/B/C

CSV_RUNS = {
    "SSL-AASIST (Table 5 run)": TABLE5 / "KDFC",
    "M0": MLAAD / "MLAAD",
    "M+M": seed_run("MplusM", 1234),
    "M+K": seed_run("MplusK", 1234),
    "M+M aug": seed_run("MplusM_aug", 1234),
    "M+K aug": seed_run("MplusK_aug", 1234),
}


def nice(algo):
    return NICE.get(algo, algo)


def strip(key):
    for suffix in ("_CR", "_C", "_R"):
        if key.endswith(suffix):
            return key[: -len(suffix)]
    return key


def load_meta():
    meta = {}
    with META.open() as handle:
        for line in handle:
            if line.startswith("{"):
                row = json.loads(line)
                bucket = row["rir_bucket"]
                row["rir"] = "sim" if row["rir_src"] == "sim" else \
                    {"mild": "meas-A", "mid": "meas-B", "strong": "meas-C"}[bucket]
                meta[row["src_fname"]] = row
    return meta


def read_txt(path):
    out = {}
    with open(path) as handle:
        for line in handle:
            f = line.split()
            if f:
                out[strip(f[0])] = float(f[3])
    return out


def read_csv(path):
    out = {}
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            out[strip(row["key"])] = float(row["score"])
    return out


def score_paths(model, root=TABLE4, split="eval"):
    """Score files of a main.py / main_ssl_kdfc.py model directory (one per condition)."""
    if split == "dev":
        return root / model / "eval_dev" / SCORE_FILE
    return {c: root / model / f"eval_{c.lower()}" / SCORE_FILE for c in CONDS}


def require(paths):
    """Fail with the full list of missing inputs instead of silently skipping them."""
    missing = [str(p) for p in paths if not Path(p).exists()]
    if missing:
        raise FileNotFoundError("missing inputs:\n  " + "\n  ".join(missing))


def load_model(model):
    if model in CSV_RUNS:
        paths = {c: CSV_RUNS[model] / f"KDFC_{c.lower()}_scores.csv" for c in CONDS}
        require(paths.values())
        return {c: read_csv(p) for c, p in paths.items()}
    paths = score_paths(model)
    require(paths.values())
    return {c: read_txt(p) for c, p in paths.items()}


ALL_MODELS = (*TABLE4_MODELS, *CSV_RUNS)


class Cohort:
    """Common-cohort arrays: one row per source ID present in all four conditions."""

    def __init__(self, meta, ids):
        self.ids = np.array(sorted(ids))
        rows = [meta[k] for k in self.ids]
        self.algo = np.array([r["algo"] for r in rows])
        self.bona = self.algo == "bonafide"
        self.speaker = np.array([r["speaker"] for r in rows])
        self.codec = np.array([r["codec_name"] for r in rows])
        self.rir = np.array([r["rir"] for r in rows])
        self.spk_names, self.spk_idx = np.unique(self.speaker, return_inverse=True)

    def scores(self, cond_scores):
        return np.array([cond_scores[k] for k in self.ids])


def eer(bona, spoof):
    """EER (%) with higher score = bona fide, by a threshold sweep over all observed scores.

    A trial whose score equals the threshold counts as accepted. evaluation.compute_eer (ASVspoof
    DET convention, used for the paper tables) counts it as rejected, so the two can differ by one
    trial at the crossing point (at most 0.01 percentage points on the KDFC cohort).
    """
    bona = np.sort(bona)
    spoof = np.sort(spoof)
    thr = np.concatenate((bona, spoof))
    thr.sort()
    frr = np.searchsorted(bona, thr, side="left") / len(bona)
    far = (len(spoof) - np.searchsorted(spoof, thr, side="left")) / len(spoof)
    i = int(np.argmin(np.abs(frr - far)))
    return float(50.0 * (frr[i] + far[i]))


def macro(scores, cohort, attacks, bona_mask=None, mask=None):
    bmask = cohort.bona if bona_mask is None else bona_mask
    vals = []
    for a in attacks:
        sel = cohort.algo == a
        if mask is not None:
            sel = sel & mask
        if sel.any():
            vals.append(eer(scores[bmask], scores[sel]))
    return float(np.mean(vals))


def common_cohort(meta, models):
    ids = None
    for m in models.values():
        for c in CONDS:
            s = set(m[c])
            ids = s if ids is None else ids & s
    cohort = Cohort(meta, ids)
    check_cohort(cohort)
    return cohort


def check_cohort(cohort, expected=EXPECTED_COHORT):
    found = (len(cohort.ids), int(cohort.bona.sum()))
    if CHECK_COHORT and found != expected:
        raise ValueError(f"cohort has {found[0]} trials ({found[1]} bona fide); expected {expected[0]} "
                         f"({expected[1]}). Some score files are incomplete; set KDFC_EXPECT_COHORT=0 "
                         "to analyse a different subset on purpose.")


def fmt(x, nd=2):
    return f"{x:.{nd}f}"


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|"]
    out += ["| " + " | ".join(str(v) for v in r) + " |" for r in rows]
    return "\n".join(out)
