#!/usr/bin/env python3
"""Render the figures in docs/analyses.md from the aggregated JSON results in results/.

Static PNGs (light surface). Palette: validated reference categorical slots (blue, orange,
aqua; max 3 series per chart) and a single-hue blue ramp for magnitudes.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "assets"
S1, S2, S3 = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = LinearSegmentedColormap.from_list(
    "kdfc_blues", ["#f5f9ff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
MODELS = ("RawNet2", "RawGAT-ST", "AASIST", "SSL-AASIST")
KNOWN = ("GPT-SoVITS", "XTTS", "Zonos", "Fish-Speech", "RVC", "SeedVC")
UNSEEN = ("OpenVoice", "Chatterbox", "CosyVoice", "FreeVC", "Diff-HierVC", "Tacotron2", "SuperTonic",
          "ElevenLabs", "Typecast")
ATTACKS = KNOWN + UNSEEN

plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "text.color": TEXT, "axes.titleweight": "bold",
                     "axes.titlesize": 10, "figure.dpi": 150, "savefig.bbox": "tight"})


VMAX = 80  # shared colour scale for all heat maps (largest cell: 75.5%); heat() fails if a value exceeds it


def luminance(rgba):
    r, g, b = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgba[:3]]
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def heat(ax, m, rows, cols, title, fontsize=7, show_rows=True):
    assert m.max() <= VMAX, f"EER {m.max():.1f} exceeds the colour scale"
    im = ax.imshow(m, cmap=BLUES, vmin=0, vmax=VMAX, aspect="auto")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            v = m[i, j]
            ax.text(j, i, f"{v:.0f}" if v >= 10 else f"{v:.1f}", ha="center", va="center", fontsize=fontsize,
                    color="white" if luminance(BLUES(v / VMAX)) < 0.3 else TEXT)
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(rows)), rows if show_rows else [""] * len(rows))
    ax.axhline(len(KNOWN) - 0.5, color=TEXT2, lw=1.2)
    ax.set_title(title)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    return im


def group_labels(ax):
    """Known/unseen labels left of the generator names."""
    for y, lab in ((len(KNOWN) / 2 - 0.5, "known"), (len(KNOWN) + len(UNSEEN) / 2 - 0.5, "unseen")):
        ax.annotate(lab, xy=(0, y), xycoords=("axes fraction", "data"), xytext=(-78, 0),
                    textcoords="offset points", rotation=90, ha="center", va="center", color=TEXT2)


def colorbar(fig, im, axes):
    cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01)
    cb.set_label("EER (%)")
    cb.outline.set_visible(False)


def fig_per_generator():
    d = json.load(open(RES / "per_generator.json"))
    conds = ("Clean", "Codec", "RIR", "Both")
    fig, axes = plt.subplots(1, 4, figsize=(12, 4.8), sharey=True)
    for k, (ax, model) in enumerate(zip(axes, MODELS)):
        m = np.array([[next(x["eer"] for x in d if x["model"] == model and x["condition"] == c and x["attack"] == a)
                       for c in conds] for a in ATTACKS])
        im = heat(ax, m, ATTACKS, conds, model, fontsize=8)
    group_labels(axes[0])
    colorbar(fig, im, axes)
    fig.suptitle("Per-generator EER (%) by processing condition (101,897 common trials; 0.0 = below 0.05)",
                 x=0.02, ha="left", fontweight="bold")
    fig.savefig(OUT / "per_generator_eer.png")


def fig_factor(fname, field, levels, labels, cond, title):
    d = json.load(open(RES / fname))
    wide = len(levels) > 4
    fig, axes = plt.subplots(2, 2, figsize=(12, 9.6) if wide else (9, 9.6), gridspec_kw=dict(wspace=0.42, hspace=0.22))
    for ax, model in zip(axes.flat, MODELS):
        m = np.array([[next(x["eer"] for x in d if x["model"] == model and x["attack"] == a and x["factor"] == f)
                       for f in levels] for a in ATTACKS])
        im = heat(ax, m, ATTACKS, labels, model, fontsize=8)
        ax.xaxis.tick_top()
    for ax in axes[:, 0]:
        group_labels(ax)
    colorbar(fig, im, axes)
    fig.suptitle(title, x=0.02, ha="left", fontweight="bold")
    fig.savefig(OUT / f"attack_x_{field}.png")


def fig_fixed_threshold():
    d = json.load(open(RES / "fixed_threshold.json"))
    conds = ("Clean", "Codec", "RIR", "Both")
    fig, axes = plt.subplots(1, 4, figsize=(11, 2.9), sharey=True)
    w = 0.26
    for ax, model in zip(axes, MODELS):
        rows = [next(x for x in d if x["model"] == model and x["condition"] == c) for c in conds]
        x = np.arange(len(conds))
        for k, (key, col, lab) in enumerate((("frr", S1, "FRR (bona fide rejected)"),
                                             ("far_known_macro", S2, "FAR, known attacks (macro)"),
                                             ("far_unseen_macro", S3, "FAR, unseen attacks (macro)"))):
            ax.bar(x + (k - 1) * w, [r[key] for r in rows], w - 0.03, color=col, label=lab, zorder=3)
        ax.set_xticks(x, conds)
        ax.set_title(model)
        ax.grid(axis="y", color=GRID, zorder=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("Error rate (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0.02, 1.07), fontsize=8)
    fig.suptitle("Error rates at the development-set EER threshold", x=0.02, y=1.14, ha="left", fontweight="bold")
    fig.savefig(OUT / "fixed_threshold_errors.png")


def fig_bootstrap():
    d = json.load(open(RES / "speaker_bootstrap.json"))["pairs"]
    conds = ("Clean", "Codec", "RIR", "Both")
    labels = [f"{c}-{g}" for c in conds for g in "KU"]
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    y = np.arange(len(labels))
    for k, (pair, col, mk, lab) in enumerate((("M+K - M+M", S1, "o", "no augmentation"),
                                              ("M+K aug - M+M aug", S2, "s", "matched channel augmentation"))):
        vals = [d[pair][c][g] for c in conds for g in "KU"]
        mid = [v["diff"] for v in vals]
        lo = [v["diff"] - v["ci95"][0] for v in vals]
        hi = [v["ci95"][1] - v["diff"] for v in vals]
        ax.errorbar(mid, y + (k - 0.5) * 0.28, xerr=[lo, hi], fmt=mk, ms=5, color=col, ecolor=col,
                    elinewidth=2, capsize=0, label=lab)
    ax.axvline(0, color=TEXT, lw=1.4)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("EER difference, M+K − M+M (percentage points; negative = KDFC data helps)")
    ax.grid(axis="x", color=GRID)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left", bbox_to_anchor=(0, 1.13))
    ax.set_title("M+K − M+M with speaker-cluster bootstrap 95% CIs (28 speakers, B = 2,000)", loc="left",
                 pad=24)
    fig.savefig(OUT / "adaptation_bootstrap_ci.png")


def fig_speechfake():
    d = json.load(open(RES / "speechfake_decomposition.json"))
    names = [("T5_KDFC", "KDFC"), ("T5_ASV5", "ASV5"), ("M0", "MLAAD (M0)"), ("T5_19LA", "19LA"),
             ("MplusM", "M+M"), ("MplusK", "M+K"), ("MplusM_aug", "M+M aug"), ("MplusK_aug", "M+K aug")]
    names = [(k, v) for k, v in names if k in d]
    fig, ax = plt.subplots(figsize=(9, 3.2))
    x = np.arange(len(names))
    w = 0.26
    for k, (key, col, lab) in enumerate((("speechfake", S1, "SpeechFake-KO (CV bona fide vs. SF spoof)"),
                                         ("kdfc_bona_vs_sf_spoof", S2, "KDFC bona fide vs. SF spoof"),
                                         ("cv_bona_vs_kdfc_spoof", S3, "CV bona fide vs. KDFC spoof"))):
        vals = [d[n][key] for n, _ in names]
        bars = ax.bar(x + (k - 1) * w, vals, w - 0.03, color=col, label=lab, zorder=3)
        for b, v in zip(bars, vals):
            if v < 5:  # label bars too short to read against the axis
                ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7,
                        color=TEXT)
    ax.set_xticks(x, [v for _, v in names])
    ax.axvline(3.5, color=TEXT2, lw=1, ls=":")
    ax.text(1.5, -0.2, "single-source training", transform=ax.get_xaxis_transform(), ha="center", color=TEXT2)
    ax.text(5.5, -0.2, "equal-budget adaptation from M0", transform=ax.get_xaxis_transform(), ha="center", color=TEXT2)
    ax.set_ylabel("Pooled EER (%)")
    ax.grid(axis="y", color=GRID, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    ax.set_title("SpeechFake-KO and cross-corpus class substitutions (CV = Common Voice, SF = SpeechFake-KO)",
                 loc="left", pad=34)
    fig.savefig(OUT / "speechfake_decomposition.png")


def main():
    OUT.mkdir(exist_ok=True)
    fig_per_generator()
    fig_factor("attack_x_codec.json", "codec", ("aac", "mp3", "opus", "vorbis", "amrwb", "speex", "encodec", "dac"),
               ("AAC", "MP3", "Opus", "Vorbis", "AMR-WB", "Speex", "EnCodec", "DAC"), "Codec",
               "Attack × codec EER (%) under the Codec condition")
    fig_factor("attack_x_rir.json", "rir", ("sim", "meas-A", "meas-B", "meas-C"),
               ("Sim.", "Meas. A", "Meas. B", "Meas. C"), "RIR",
               "Attack × RIR EER (%) under the RIR condition")
    fig_fixed_threshold()
    fig_bootstrap()
    fig_speechfake()
    print(sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
