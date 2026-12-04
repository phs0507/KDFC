"""Shared loaders and metrics for the KDFC rebuttal analyses (score re-aggregation only)."""

import csv
import json
from pathlib import Path

import numpy as np

import os
REPO = Path(__file__).resolve().parents[1]
KDFC_DATA = Path(os.environ.get("KDFC_DATA", REPO / "data/KDFC"))
EXP_ROOT = Path(os.environ.get("KDFC_EXP_ROOT", REPO))
ROOT = EXP_ROOT
RES = ROOT / "exp_result"
META = KDFC_DATA / "INFO/eval_processing_plan.jsonl"
OUT = REPO / "results"
CONDS = ("Clean", "Codec", "RIR", "Both")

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

T4 = {
    "RawNet2": ("Dev_variants_train/LA_RawNet2_baseline_ep100_bs32", "LA_RawNet2_db_{}_only_ep100_bs32"),
    "RawGAT-ST": ("Dev_variants_train/LA_RawGATST_baseline_ep100_bs24", "LA_RawGATST_db_{}_only_ep100_bs24"),
    "AASIST": ("Dev_variants_train/LA_AASIST_ep100_bs24", "LA_AASIST_db_{}_only_ep100_bs24"),
}
CSV_RUNS = {
    "SSL-AASIST (Table 5 run)": RES / "Table5_frozen_bs64_w16/KDFC",
    "M0": RES / "Table5_MLAAD_frozen_bs64_w16/MLAAD",
    "M+M": RES / "Equal_budget_MLAAD_KDFC_bs64/MplusM",
    "M+K": RES / "Equal_budget_MLAAD_KDFC_bs64/MplusK",
    "M+M aug": RES / "E3_channel_aug_bs64/MplusM_aug",
    "M+K aug": RES / "E3_channel_aug_bs64/MplusK_aug",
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


def t4_paths(model):
    if model == "SSL-AASIST":
        base = RES / "SSL_before_silence_trim"
        return {c: base / f"eval_{c.lower()}/eval_scores_using_best_dev_model.txt" for c in CONDS}
    run, tmpl = T4[model]
    name = run.split("/")[-1]
    return {
        "Clean": RES / run / "eval_scores_using_best_dev_model.txt",
        "Codec": RES / "Dev_variants_train/Codec_only" / tmpl.format("codec") / "eval_scores_using_best_dev_model.txt",
        "RIR": RES / "Dev_variants_train/RIR_only" / tmpl.format("rir") / "eval_scores_using_best_dev_model.txt",
        "Both": RES / run / "eval_variants" / name / "eval_scores_using_best_dev_model.txt",
    }


def load_model(model):
    if model in CSV_RUNS:
        run = CSV_RUNS[model]
        return {c: read_csv(run / f"KDFC_{c.lower()}_scores.csv") for c in CONDS}
    return {c: read_txt(p) for c, p in t4_paths(model).items()}


ALL_MODELS = ("RawNet2", "RawGAT-ST", "AASIST", "SSL-AASIST", *CSV_RUNS)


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
    """EER (%) with higher score = bona fide; same rule as recompute_table4_common.py."""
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
    return Cohort(meta, ids)


def fmt(x, nd=2):
    return f"{x:.{nd}f}"


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|"]
    out += ["| " + " | ".join(str(v) for v in r) + " |" for r in rows]
    return "\n".join(out)
