#!/usr/bin/env python3
import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path

import build_eval as be

ROOT = Path(__file__).resolve().parents[1]  # repository root
KDFC_DIR = ROOT / 'data' / 'KDFC'
INFO_DIR = KDFC_DIR / 'INFO'
EVAL_FLAC_DIR = KDFC_DIR / 'eval' / 'flac'
VARIANT_ROOT = KDFC_DIR / 'eval_codec'
OUT_DIR = VARIANT_ROOT / 'flac'
OUT_INFO_DIR = INFO_DIR
PLAN_FILE = INFO_DIR / 'eval_processing_plan.jsonl'
PROTO_FILE = INFO_DIR / 'KDFC_eval_codec_info.txt'
FAILED_FILE = OUT_INFO_DIR / 'eval_variants_codec_only_failed.jsonl'
TMP_DIR = VARIANT_ROOT / '_tmp_codec_only'


def to_codec_only_name(out_fname: str) -> str:
    if out_fname.endswith('_CR'):
        return out_fname[:-3] + '_C'
    return out_fname + '_C'


def _process_trad_codec_job(job):
    src = Path(job['src'])
    out = Path(job['out'])
    tmp_dir = Path(job['tmp_dir'])
    be.apply_codec_ffmpeg(src, out, job['codec_args'], tmp_dir)
    return {
        'speaker': job['speaker'],
        'out_stem': out.stem,
        'attack_id': job['attack_id'],
        'label': job['label'],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plan-file', type=str, default=str(PLAN_FILE))
    ap.add_argument('--workers', type=int, default=be.recommend_workers())
    ap.add_argument('--max-pending', type=int, default=0,
                    help='CPU future queue size; 0 means auto based on workers')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    be.configure_runtime_threads()

    plan_file = Path(args.plan_file)
    if not plan_file.exists():
        raise RuntimeError(f'Plan file not found: {plan_file}')
    plan_rows = be.read_plan(plan_file)
    print(f'[plan] loaded: {plan_file} ({len(plan_rows)} entries)')

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    OUT_INFO_DIR.mkdir(parents=True, exist_ok=True)

    if PROTO_FILE.exists():
        existing_proto = set(PROTO_FILE.read_text(encoding='utf-8').splitlines())
    else:
        existing_proto = set()

    cpu_jobs = []
    gpu_jobs = []

    for row in plan_rows:
        src = EVAL_FLAC_DIR / f"{row['src_fname']}.flac"
        out_stem = to_codec_only_name(row['out_fname'])
        out = OUT_DIR / f'{out_stem}.flac'
        if out.exists():
            continue
        if not src.exists():
            continue

        base = {
            'speaker': row['speaker'],
            'attack_id': row['attack_id'],
            'label': row['label'],
            'src': str(src),
            'out': str(out),
            'seed': int(row.get('seed', 0)),
        }

        if row['codec_kind'] == 'trad':
            job = dict(base)
            job.update({
                'codec_args': row['codec_args'],
                'tmp_dir': str(TMP_DIR),
            })
            cpu_jobs.append(job)
        else:
            job = dict(base)
            job.update({
                'codec_name': row['codec_name'],
                'neural_params': row.get('neural_params', {}),
            })
            gpu_jobs.append(job)

    print(f'[stage] codec-only jobs: cpu={len(cpu_jobs)}, gpu={len(gpu_jobs)}')

    if args.dry_run:
        print('DONE (dry-run)')
        return

    failed_records = []
    appended = 0

    with PROTO_FILE.open('a', encoding='utf-8') as pf:
        # Traditional codecs (parallel CPU)
        if cpu_jobs:
            print(f'[stage] CPU jobs: {len(cpu_jobs)}')
            if args.max_pending > 0:
                max_pending = args.max_pending
            else:
                max_pending = min(max(args.workers * 12, 256), 4096)
            done_n = 0
            failed_n = 0

            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                pending = set()
                submit_idx = 0
                while submit_idx < len(cpu_jobs) or pending:
                    while submit_idx < len(cpu_jobs) and len(pending) < max_pending:
                        pending.add(ex.submit(_process_trad_codec_job, cpu_jobs[submit_idx]))
                        submit_idx += 1
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for fut in done:
                        try:
                            rec = fut.result()
                            eval_label = 'spoof' if rec['label'] == 'spoof' else 'bonafide'
                            eval_line = f"{rec['speaker']} {rec['out_stem']} - {rec['attack_id']} {eval_label}"
                            if eval_line not in existing_proto:
                                pf.write(eval_line + '\n')
                                pf.flush()
                                existing_proto.add(eval_line)
                                appended += 1
                        except Exception as e:
                            failed_n += 1
                            failed_records.append({'stage': 'cpu', 'error': str(e)})
                            if failed_n <= 10:
                                print(f'[warn][cpu] job failed: {e}')
                        finally:
                            done_n += 1
                            if done_n % 500 == 0 or done_n == len(cpu_jobs):
                                print(
                                    f'[progress][cpu] {done_n}/{len(cpu_jobs)} '
                                    f'({done_n / len(cpu_jobs) * 100:.2f}%), failed={failed_n}'
                                )

        # Neural codecs (worker-based sequential GPU path)
        if gpu_jobs:
            print(f'[stage] GPU jobs: {len(gpu_jobs)}')
            if not be.ENCODEC_WORKER.exists() or not be.DAC_WORKER.exists():
                raise RuntimeError(
                    'Codec worker script missing. Expected: '
                    f'{be.ENCODEC_WORKER} and {be.DAC_WORKER}'
                )
            codec_python = be.CODEC_PY
            if not codec_python.exists():
                raise RuntimeError(
                    f'codec python not found: {codec_python}. '
                    'Run this script from an environment with encodec/dac installed.'
                )

            encodec_w = be.CodecWorker(codec_python, be.ENCODEC_WORKER)
            dac_w = be.CodecWorker(codec_python, be.DAC_WORKER)
            failed_n = 0
            try:
                for idx, job in enumerate(gpu_jobs, 1):
                    out = Path(job['out'])
                    src = Path(job['src'])
                    name = job['codec_name']
                    try:
                        if name == 'encodec':
                            bw = job['neural_params'].get('bw', 6)
                            try:
                                encodec_w.run({'in': str(src), 'out': str(out), 'bw': bw})
                            except Exception as e:
                                if 'stream ended sooner than expected' in str(e).lower():
                                    print(f'[warn][gpu] encodec worker failed, fallback cli ({out.stem})')
                                    be.apply_encodec(src, out, TMP_DIR, bw)
                                else:
                                    raise
                        elif name == 'dac':
                            model_bitrate = job['neural_params'].get('model_bitrate', '8kbps')
                            try:
                                dac_w.run({'in': str(src), 'out': str(out), 'model_bitrate': model_bitrate})
                            except Exception as e:
                                print(f'[warn][gpu] dac worker failed, fallback cli ({out.stem}): {e}')
                                be.apply_dac(src, out, TMP_DIR, model_bitrate)
                        else:
                            raise RuntimeError(f'Unknown neural codec: {name}')

                        eval_label = 'spoof' if job['label'] == 'spoof' else 'bonafide'
                        eval_line = f"{job['speaker']} {out.stem} - {job['attack_id']} {eval_label}"
                        if eval_line not in existing_proto:
                            pf.write(eval_line + '\n')
                            pf.flush()
                            existing_proto.add(eval_line)
                            appended += 1
                    except Exception as e:
                        failed_n += 1
                        failed_records.append({
                            'stage': 'gpu',
                            'speaker': job['speaker'],
                            'src': job['src'],
                            'out': job['out'],
                            'codec': name,
                            'error': str(e),
                        })
                        if failed_n <= 10:
                            print(f'[warn][gpu] job failed ({out.stem}): {e}')
                    finally:
                        if idx % 200 == 0 or idx == len(gpu_jobs):
                            print(
                                f'[progress][gpu] {idx}/{len(gpu_jobs)} '
                                f'({idx / len(gpu_jobs) * 100:.2f}%), failed={failed_n}'
                            )
            finally:
                encodec_w.close()
                dac_w.close()

    if failed_records:
        with FAILED_FILE.open('w', encoding='utf-8') as f:
            for rec in failed_records:
                f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        print(f'[warn] wrote failed records: {FAILED_FILE} ({len(failed_records)})')

    shutil.rmtree(TMP_DIR, ignore_errors=True)
    print(f'DONE: appended {appended} lines to {PROTO_FILE}')


if __name__ == '__main__':
    main()
