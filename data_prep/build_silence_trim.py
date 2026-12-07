#!/usr/bin/env python3
"""Build the silence-trimmed KDFC variant (docs/analyses.md, Silence).

A 10-ms block is active when its RMS exceeds --threshold-dbfs (default -45 dBFS); leading and trailing
silence outside the first/last active region (min. 30 ms) is removed, keeping a 20-ms margin.

  python data_prep/build_silence_trim.py analyze   # silence statistics and plots
  python data_prep/build_silence_trim.py trim      # writes data/KDFC_silence_trim
"""
import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import resample_poly
import soundfile as sf


@dataclass(frozen=True)
class SplitSpec:
    name: str
    dataset_alias: str
    audio_dir: Path
    info_path: Path
    info_out_name: str
    source_suffix_if_missing: str = ""
    target_samplerate: Optional[int] = None


ROOT = Path(__file__).resolve().parents[1]  # repository root
KDFC_DIR = ROOT / "data" / "KDFC"


def _spec(name, info, target_sr=None, suffix=""):
    return SplitSpec(name=name, dataset_alias=name, audio_dir=KDFC_DIR / name / "flac",
                     info_path=KDFC_DIR / "INFO" / info, info_out_name=info,
                     source_suffix_if_missing=suffix, target_samplerate=target_sr)


# Output mirrors data/KDFC, so main.py runs unchanged with database_path = data/KDFC_silence_trim.
SPLIT_SPECS: Sequence[SplitSpec] = (
    _spec("train", "KDFC_train_info.txt"),
    _spec("dev", "KDFC_dev_info.txt"),
    _spec("eval", "KDFC_eval_info.txt"),
    _spec("eval_codec", "KDFC_eval_codec_info.txt", target_sr=16000),
    _spec("eval_rir", "KDFC_eval_rir_info.txt"),
    _spec("eval_both", "KDFC_eval_both_info.txt", target_sr=16000, suffix="_CR"),
)

SPEC_MAP: Dict[str, SplitSpec] = {spec.name: spec for spec in SPLIT_SPECS}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze and trim leading/trailing silence for KDFC splits.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    analyze = subparsers.add_parser("analyze", help="Measure silence stats and draw plots.")
    analyze.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results" / "silence_analysis",
    )
    analyze.add_argument("--workers", type=int, default=max(1, min(16, os.cpu_count() or 1)))
    analyze.add_argument("--block-ms", type=float, default=10.0)
    analyze.add_argument("--min-active-ms", type=float, default=30.0)
    analyze.add_argument("--margin-ms", type=float, default=20.0)
    analyze.add_argument("--threshold-dbfs", type=float, default=-45.0)
    analyze.add_argument("--limit-per-split", type=int, default=0)
    analyze.add_argument("--splits", nargs="*", default=None, help="Optional subset of split names to process.")

    trim = subparsers.add_parser("trim", help="Write trimmed datasets and trim manifests.")
    trim.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "data" / "KDFC_silence_trim",
    )
    trim.add_argument("--workers", type=int, default=max(1, min(12, os.cpu_count() or 1)))
    trim.add_argument("--block-ms", type=float, default=10.0)
    trim.add_argument("--min-active-ms", type=float, default=30.0)
    trim.add_argument("--margin-ms", type=float, default=20.0)
    trim.add_argument("--threshold-dbfs", type=float, default=-45.0)
    trim.add_argument("--limit-per-split", type=int, default=0)
    trim.add_argument("--splits", nargs="*", default=None, help="Optional subset of split names to process.")
    trim.add_argument(
        "--overwrite",
        action="store_true",
        help="Rewrite output audio even when the target file already exists.",
    )
    return parser.parse_args()


def select_specs(selected_names: Optional[Sequence[str]]) -> List[SplitSpec]:
    if not selected_names:
        return list(SPLIT_SPECS)
    unknown = [name for name in selected_names if name not in SPEC_MAP]
    if unknown:
        raise ValueError(f"Unknown split(s): {', '.join(unknown)}")
    return [SPEC_MAP[name] for name in selected_names]


def parse_info_line(line: str) -> Dict[str, str]:
    speaker, key, attack, src, label = line.strip().split(" ")
    return {
        "speaker": speaker,
        "key": key,
        "attack_id": attack,
        "src": src,
        "label": label,
        "raw_line": line.rstrip("\n"),
    }


def load_rows(spec: SplitSpec, limit_per_split: int = 0) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with spec.info_path.open("r", encoding="utf-8") as handle:
        for idx, line in enumerate(handle):
            if limit_per_split and idx >= limit_per_split:
                break
            item = parse_info_line(line)
            item["split"] = spec.name
            item["dataset_alias"] = spec.dataset_alias
            item["audio_path"] = str(resolve_audio_path(spec, item["key"]))
            rows.append(item)
    return rows


def resolve_audio_path(spec: SplitSpec, key: str) -> Path:
    direct = spec.audio_dir / f"{key}.flac"
    if direct.is_file() or not spec.source_suffix_if_missing:
        return direct
    fallback = spec.audio_dir / f"{key}{spec.source_suffix_if_missing}.flac"
    if fallback.is_file():
        return fallback
    return direct


def rms_dbfs_threshold(threshold_dbfs: float) -> float:
    return float(10 ** (threshold_dbfs / 20.0))


def compute_block_rms(block: np.ndarray) -> float:
    if block.size == 0:
        return 0.0
    if block.ndim > 1:
        block = np.mean(block, axis=1)
    return float(np.sqrt(np.mean(np.square(block, dtype=np.float64))))


def detect_edge_silence(
    path: str,
    threshold_dbfs: float,
    block_ms: float,
    min_active_ms: float,
    margin_ms: float,
) -> Dict[str, object]:
    audio_path = Path(path)
    if not audio_path.is_file():
        return {"status": "missing", "audio_path": path}

    threshold = rms_dbfs_threshold(threshold_dbfs)
    with sf.SoundFile(str(audio_path)) as snd:
        sr = int(snd.samplerate)
        total_frames = int(snd.frames)
        channels = int(snd.channels)
        block_len = max(1, int(round(sr * block_ms / 1000.0)))
        min_active_blocks = max(1, int(math.ceil(min_active_ms / block_ms)))
        margin_blocks = max(0, int(math.ceil(margin_ms / block_ms)))
        num_blocks = max(1, int(math.ceil(total_frames / block_len))) if total_frames > 0 else 1

        leading_start_frame: Optional[int] = None
        active_run = 0
        active_run_start_block = 0
        for block_idx, block in enumerate(snd.blocks(blocksize=block_len, dtype="float32", always_2d=True)):
            rms = compute_block_rms(block)
            if rms >= threshold:
                if active_run == 0:
                    active_run_start_block = block_idx
                active_run += 1
                if active_run >= min_active_blocks:
                    leading_start_frame = max(
                        0, (active_run_start_block - margin_blocks) * block_len
                    )
                    break
            else:
                active_run = 0
        if leading_start_frame is None:
            return {
                "status": "ok",
                "audio_path": path,
                "samplerate": sr,
                "channels": channels,
                "duration_sec": total_frames / sr if sr else 0.0,
                "total_frames": total_frames,
                "block_len": block_len,
                "threshold_dbfs": threshold_dbfs,
                "leading_silence_frames": total_frames,
                "trailing_silence_frames": 0,
                "trim_start_frame": 0,
                "trim_end_frame": total_frames,
                "kept_frames": total_frames,
                "edge_silence_frames": total_frames,
                "edge_silence_ratio": 1.0 if total_frames else 0.0,
                "all_silence_detected": True,
                "trim_applied": False,
            }

        trailing_end_frame: Optional[int] = None
        active_run = 0
        active_run_end_block = 0
        for rev_idx in range(num_blocks):
            block_idx = num_blocks - 1 - rev_idx
            frame_start = block_idx * block_len
            snd.seek(frame_start)
            frame_count = min(block_len, total_frames - frame_start)
            block = snd.read(frame_count, dtype="float32", always_2d=True)
            rms = compute_block_rms(block)
            if rms >= threshold:
                if active_run == 0:
                    active_run_end_block = block_idx + 1
                active_run += 1
                if active_run >= min_active_blocks:
                    trailing_end_frame = min(
                        total_frames, active_run_end_block * block_len + margin_blocks * block_len
                    )
                    break
            else:
                active_run = 0
        if trailing_end_frame is None:
            trailing_end_frame = total_frames

        if trailing_end_frame <= leading_start_frame:
            leading_start_frame = 0
            trailing_end_frame = total_frames
            trim_applied = False
        else:
            trim_applied = leading_start_frame > 0 or trailing_end_frame < total_frames

        leading = leading_start_frame
        trailing = max(0, total_frames - trailing_end_frame)
        kept = max(0, trailing_end_frame - leading_start_frame)

        return {
            "status": "ok",
            "audio_path": path,
            "samplerate": sr,
            "channels": channels,
            "duration_sec": total_frames / sr if sr else 0.0,
            "total_frames": total_frames,
            "block_len": block_len,
            "threshold_dbfs": threshold_dbfs,
            "leading_silence_frames": leading,
            "trailing_silence_frames": trailing,
            "trim_start_frame": leading_start_frame,
            "trim_end_frame": trailing_end_frame,
            "kept_frames": kept,
            "edge_silence_frames": leading + trailing,
            "edge_silence_ratio": ((leading + trailing) / total_frames) if total_frames else 0.0,
            "all_silence_detected": False,
            "trim_applied": trim_applied,
        }


def measure_row(task: Tuple[Dict[str, str], float, float, float, float]) -> Dict[str, object]:
    row, threshold_dbfs, block_ms, min_active_ms, margin_ms = task
    try:
        result = detect_edge_silence(
            path=row["audio_path"],
            threshold_dbfs=threshold_dbfs,
            block_ms=block_ms,
            min_active_ms=min_active_ms,
            margin_ms=margin_ms,
        )
    except Exception as exc:
        result = {"status": "error", "audio_path": row["audio_path"], "error": repr(exc)}

    merged = dict(row)
    merged.update(result)
    if merged.get("status") == "ok":
        sr = int(merged["samplerate"]) or 1
        merged["leading_silence_sec"] = merged["leading_silence_frames"] / sr
        merged["trailing_silence_sec"] = merged["trailing_silence_frames"] / sr
        merged["edge_silence_sec"] = merged["edge_silence_frames"] / sr
        merged["kept_duration_sec"] = merged["kept_frames"] / sr
    return merged


def run_measurements(
    rows: Sequence[Dict[str, str]],
    threshold_dbfs: float,
    block_ms: float,
    min_active_ms: float,
    margin_ms: float,
    workers: int,
) -> List[Dict[str, object]]:
    tasks = [(row, threshold_dbfs, block_ms, min_active_ms, margin_ms) for row in rows]
    if workers <= 1:
        return [measure_row(task) for task in tasks]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(measure_row, tasks, chunksize=64))


def build_summary_frame(df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for (split, label), group in df.groupby(["split", "label"], sort=False):
        rows.append(
            {
                "split": split,
                "label": label,
                "count": int(len(group)),
                "mean_duration_sec": group["duration_sec"].mean(),
                "mean_leading_silence_sec": group["leading_silence_sec"].mean(),
                "median_leading_silence_sec": group["leading_silence_sec"].median(),
                "mean_trailing_silence_sec": group["trailing_silence_sec"].mean(),
                "median_trailing_silence_sec": group["trailing_silence_sec"].median(),
                "mean_edge_silence_ratio": group["edge_silence_ratio"].mean(),
                "median_edge_silence_ratio": group["edge_silence_ratio"].median(),
                "p95_edge_silence_ratio": group["edge_silence_ratio"].quantile(0.95),
                "trim_applied_ratio": group["trim_applied"].astype(float).mean(),
                "all_silence_count": int(group["all_silence_detected"].sum()),
            }
        )
    return pd.DataFrame(rows)


def build_gap_frame(summary_df: pd.DataFrame) -> pd.DataFrame:
    wide = summary_df.pivot(index="split", columns="label")
    if "bonafide" not in wide.columns.get_level_values(1) or "spoof" not in wide.columns.get_level_values(1):
        return pd.DataFrame()
    rows: List[Dict[str, object]] = []
    metrics = [
        "mean_leading_silence_sec",
        "median_leading_silence_sec",
        "mean_trailing_silence_sec",
        "median_trailing_silence_sec",
        "mean_edge_silence_ratio",
        "median_edge_silence_ratio",
        "trim_applied_ratio",
    ]
    for split in wide.index:
        row = {"split": split}
        for metric in metrics:
            row[f"{metric}_bonafide_minus_spoof"] = (
                wide[(metric, "bonafide")][split] - wide[(metric, "spoof")][split]
            )
        rows.append(row)
    return pd.DataFrame(rows)


def draw_boxplot(df: pd.DataFrame, metric: str, ylabel: str, output_path: Path) -> None:
    split_order = [spec.name for spec in SPLIT_SPECS]
    labels = []
    values = []
    positions = []
    pos = 1
    for split in split_order:
        for label, color in (("bonafide", "#1f77b4"), ("spoof", "#d62728")):
            subset = df[(df["split"] == split) & (df["label"] == label)][metric].to_numpy()
            if subset.size == 0:
                continue
            labels.append(f"{split}\n{label}")
            values.append(subset)
            positions.append(pos)
            pos += 1
        pos += 1

    fig, ax = plt.subplots(figsize=(18, 7))
    box = ax.boxplot(values, positions=positions, patch_artist=True, showfliers=False)
    palette = ["#1f77b4" if "bonafide" in label else "#d62728" for label in labels]
    for patch, color in zip(box["boxes"], palette):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{ylabel} by split and label")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def draw_hist_grid(df: pd.DataFrame, metric: str, xlabel: str, output_path: Path) -> None:
    split_order = [spec.name for spec in SPLIT_SPECS]
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), sharex=True, sharey=True)
    axes = axes.flatten()
    bins = np.linspace(0.0, float(df[metric].quantile(0.995)), 60)
    if not np.all(np.isfinite(bins)) or bins[-1] <= 0:
        bins = np.linspace(0.0, 1.0, 60)

    for ax, split in zip(axes, split_order):
        for label, color in (("bonafide", "#1f77b4"), ("spoof", "#d62728")):
            subset = df[(df["split"] == split) & (df["label"] == label)][metric].to_numpy()
            if subset.size:
                ax.hist(subset, bins=bins, density=True, alpha=0.45, label=label, color=color)
        ax.set_title(split)
        ax.grid(alpha=0.2)
    axes[0].legend()
    fig.supxlabel(xlabel)
    fig.supylabel("density")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def write_report(
    output_dir: Path,
    summary_df: pd.DataFrame,
    gap_df: pd.DataFrame,
    params: Dict[str, object],
) -> None:
    summary_table = summary_df.to_string(index=False) if not summary_df.empty else "No summary rows."
    gap_table = gap_df.to_string(index=False) if not gap_df.empty else "No gap rows."
    lines = [
        "# Silence Analysis",
        "",
        "## Parameters",
        "",
        f"- threshold_dbfs: {params['threshold_dbfs']}",
        f"- block_ms: {params['block_ms']}",
        f"- min_active_ms: {params['min_active_ms']}",
        f"- margin_ms: {params['margin_ms']}",
        f"- workers: {params['workers']}",
        "",
        "## Split Summary",
        "",
        "```text",
        summary_table,
        "```",
        "",
    ]
    if not gap_df.empty:
        lines.extend(["## Bonafide Minus Spoof", "", "```text", gap_table, "```", ""])
    (output_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def analyze_command(args: argparse.Namespace) -> None:
    rows: List[Dict[str, str]] = []
    for spec in select_specs(args.splits):
        rows.extend(load_rows(spec, limit_per_split=args.limit_per_split))

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    results = run_measurements(
        rows=rows,
        threshold_dbfs=args.threshold_dbfs,
        block_ms=args.block_ms,
        min_active_ms=args.min_active_ms,
        margin_ms=args.margin_ms,
        workers=args.workers,
    )

    ok_rows = [row for row in results if row["status"] == "ok"]
    missing_rows = [row for row in results if row["status"] == "missing"]
    error_rows = [row for row in results if row["status"] == "error"]

    df = pd.DataFrame(ok_rows)
    df.to_csv(output_dir / "silence_metrics.csv", index=False)
    pd.DataFrame(missing_rows).to_csv(output_dir / "missing_files.csv", index=False)
    pd.DataFrame(error_rows).to_csv(output_dir / "processing_errors.csv", index=False)

    summary_df = build_summary_frame(df)
    summary_df.to_csv(output_dir / "summary_by_split_label.csv", index=False)
    gap_df = build_gap_frame(summary_df)
    gap_df.to_csv(output_dir / "bonafide_minus_spoof_gaps.csv", index=False)

    draw_boxplot(df, "edge_silence_ratio", "edge silence ratio", output_dir / "edge_silence_ratio_boxplot.png")
    draw_boxplot(df, "leading_silence_sec", "leading silence (sec)", output_dir / "leading_silence_boxplot.png")
    draw_boxplot(df, "trailing_silence_sec", "trailing silence (sec)", output_dir / "trailing_silence_boxplot.png")
    draw_hist_grid(df, "edge_silence_ratio", "edge silence ratio", output_dir / "edge_silence_ratio_hist_grid.png")

    params = {
        "threshold_dbfs": args.threshold_dbfs,
        "block_ms": args.block_ms,
        "min_active_ms": args.min_active_ms,
        "margin_ms": args.margin_ms,
        "workers": args.workers,
        "limit_per_split": args.limit_per_split,
        "ok_count": len(ok_rows),
        "missing_count": len(missing_rows),
        "error_count": len(error_rows),
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(params, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_report(output_dir, summary_df, gap_df, params)
    print(json.dumps(params, ensure_ascii=False, indent=2))


def trim_audio(
    src_path: str,
    dst_path: str,
    trim_start_frame: int,
    trim_end_frame: int,
    overwrite: bool,
    target_samplerate: Optional[int] = None,
) -> Dict[str, object]:
    src = Path(src_path)
    dst = Path(dst_path)
    if dst.exists() and not overwrite:
        info = sf.info(str(dst))
        return {
            "output_samplerate": int(info.samplerate),
            "output_frames": int(info.frames),
            "output_duration_sec": float(info.duration),
        }
    ensure_parent(dst)
    with sf.SoundFile(str(src)) as in_f:
        samplerate = in_f.samplerate
        subtype = in_f.subtype
        channels = in_f.channels
        total_frames = in_f.frames
        start = max(0, min(trim_start_frame, total_frames))
        end = max(start, min(trim_end_frame, total_frames))
        if end <= start:
            start = 0
            end = total_frames
        in_f.seek(start)
        audio = in_f.read(end - start, dtype="float32", always_2d=(channels > 1))
        if audio.shape[0] == 0:
            in_f.seek(0)
            audio = in_f.read(total_frames, dtype="float32", always_2d=(channels > 1))
        output_samplerate = int(samplerate)
        if target_samplerate and output_samplerate != int(target_samplerate):
            gcd = math.gcd(output_samplerate, int(target_samplerate))
            audio = resample_poly(
                audio,
                up=int(target_samplerate) // gcd,
                down=output_samplerate // gcd,
                axis=0,
            )
            output_samplerate = int(target_samplerate)
        with sf.SoundFile(
            str(dst),
            mode="w",
            samplerate=output_samplerate,
            channels=channels,
            format="FLAC",
            subtype=subtype,
        ) as out_f:
            out_f.write(audio)
    return {
        "output_samplerate": output_samplerate,
        "output_frames": int(audio.shape[0]),
        "output_duration_sec": float(audio.shape[0] / output_samplerate) if output_samplerate else 0.0,
    }


def trim_row(
    task: Tuple[Dict[str, str], float, float, float, float, str, bool, Optional[int]]
) -> Dict[str, object]:
    (
        row,
        threshold_dbfs,
        block_ms,
        min_active_ms,
        margin_ms,
        output_root,
        overwrite,
        target_samplerate,
    ) = task
    measured = measure_row((row, threshold_dbfs, block_ms, min_active_ms, margin_ms))
    if measured.get("status") != "ok":
        return measured

    split = measured["split"]
    dst_path = Path(output_root) / split / "flac" / f"{measured['key']}.flac"
    try:
        output_meta = trim_audio(
            src_path=measured["audio_path"],
            dst_path=str(dst_path),
            trim_start_frame=int(measured["trim_start_frame"]),
            trim_end_frame=int(measured["trim_end_frame"]),
            overwrite=overwrite,
            target_samplerate=target_samplerate,
        )
        measured["trimmed_audio_path"] = str(dst_path)
        measured.update(output_meta)
    except Exception as exc:
        measured["status"] = "error"
        measured["error"] = repr(exc)
    return measured


def write_trim_info_files(
    output_root: Path,
    processed_rows: Sequence[Dict[str, object]],
    limit_per_split: int,
) -> None:
    info_dir = output_root / "INFO"
    info_dir.mkdir(parents=True, exist_ok=True)
    by_split: Dict[str, List[Dict[str, object]]] = {}
    for row in processed_rows:
        by_split.setdefault(str(row["split"]), []).append(row)

    spec_map = {spec.name: spec for spec in SPLIT_SPECS}
    for split, rows in by_split.items():
        spec = spec_map[split]
        info_lines = [str(row["raw_line"]) for row in rows]
        (info_dir / spec.info_out_name).write_text("\n".join(info_lines) + ("\n" if info_lines else ""), encoding="utf-8")

        df = pd.DataFrame(rows)
        df.to_csv(info_dir / f"{split}_trim_manifest.csv", index=False)
        summary = {
            "split": split,
            "processed_count": int(len(df)),
            "trim_applied_count": int(df["trim_applied"].sum()),
            "all_silence_count": int(df["all_silence_detected"].sum()),
            "mean_leading_silence_sec": float(df["leading_silence_sec"].mean()),
            "mean_trailing_silence_sec": float(df["trailing_silence_sec"].mean()),
            "mean_edge_silence_ratio": float(df["edge_silence_ratio"].mean()),
            "mean_duration_sec_before": float(df["duration_sec"].mean()),
            "mean_duration_sec_after": float(df["kept_duration_sec"].mean()),
            "limit_per_split": limit_per_split,
        }
        (info_dir / f"{split}_trim_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def trim_command(args: argparse.Namespace) -> None:
    rows: List[Dict[str, str]] = []
    selected_specs = select_specs(args.splits)
    for spec in selected_specs:
        rows.extend(load_rows(spec, limit_per_split=args.limit_per_split))

    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)
    for spec in selected_specs:
        (output_root / spec.name / "flac").mkdir(parents=True, exist_ok=True)
    (output_root / "INFO").mkdir(parents=True, exist_ok=True)

    spec_map = {spec.name: spec for spec in selected_specs}
    tasks = [
        (
            row,
            args.threshold_dbfs,
            args.block_ms,
            args.min_active_ms,
            args.margin_ms,
            str(output_root),
            args.overwrite,
            spec_map[row["split"]].target_samplerate,
        )
        for row in rows
    ]
    if args.workers <= 1:
        results = [trim_row(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(trim_row, tasks, chunksize=32))

    ok_rows = [row for row in results if row["status"] == "ok"]
    missing_rows = [row for row in results if row["status"] == "missing"]
    error_rows = [row for row in results if row["status"] == "error"]

    write_trim_info_files(output_root, ok_rows, args.limit_per_split)
    pd.DataFrame(missing_rows).to_csv(output_root / "INFO/missing_files.csv", index=False)
    pd.DataFrame(error_rows).to_csv(output_root / "INFO/processing_errors.csv", index=False)
    run_cfg = {
        "threshold_dbfs": args.threshold_dbfs,
        "block_ms": args.block_ms,
        "min_active_ms": args.min_active_ms,
        "margin_ms": args.margin_ms,
        "workers": args.workers,
        "limit_per_split": args.limit_per_split,
        "overwrite": args.overwrite,
        "ok_count": len(ok_rows),
        "missing_count": len(missing_rows),
        "error_count": len(error_rows),
    }
    (output_root / "INFO/run_config.json").write_text(
        json.dumps(run_cfg, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(run_cfg, ensure_ascii=False, indent=2))


def main() -> None:
    args = parse_args()
    if args.command == "analyze":
        analyze_command(args)
    elif args.command == "trim":
        trim_command(args)
    else:
        raise ValueError(args.command)


if __name__ == "__main__":
    main()
