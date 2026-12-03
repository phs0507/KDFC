#!/usr/bin/env python3
import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
import random

import build_eval as be

ROOT = Path(__file__).resolve().parents[1]  # repository root
KDFC_DIR = ROOT / 'data' / 'KDFC'
INFO_DIR = KDFC_DIR / 'INFO'
EVAL_FLAC_DIR = KDFC_DIR / 'eval' / 'flac'
VARIANT_ROOT = KDFC_DIR / 'eval_rir'
OUT_DIR = VARIANT_ROOT / 'flac'
OUT_INFO_DIR = INFO_DIR
PLAN_FILE = INFO_DIR / 'eval_processing_plan.jsonl'
PROTO_FILE = INFO_DIR / 'KDFC_eval_rir_info.txt'
FAILED_FILE = OUT_INFO_DIR / 'eval_variants_RIR_only_failed.jsonl'
TMP_DIR = VARIANT_ROOT / '_tmp_rir_only'
SIM_CACHE_FILE = ROOT / 'data' / 'RIR' / 'cache' / 'sim_rir_cache.npz'


def to_rir_only_name(out_fname: str) -> str:
    if out_fname.endswith('_CR'):
        return out_fname[:-3] + '_R'
    return out_fname + '_R'


def _init_worker(sim_cache_path: str):
    be._init_worker(sim_cache_path)


def _process_rir_only_job(job):
    src = Path(job['src'])
    out = Path(job['out'])
    rng = random.Random(job['seed'])

    if job['rir_src'] == 'measured':
        params = be.apply_rir_measured_cached(src, out, rng, Path(job['rir_path']), job['rir_bucket'])
    else:
        params = be.apply_rir_sim_cached(src, out, rng, be._SIM_CACHE, be._SIM_PARAMS)

    return {
        'speaker': job['speaker'],
        'out_stem': out.stem,
        'attack_id': job['attack_id'],
        'label': job['label'],
        'rir_src': job['rir_src'],
        'params': params,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plan-file', type=str, default=str(PLAN_FILE))
    ap.add_argument('--sim-cache', type=str, default=str(SIM_CACHE_FILE))
    ap.add_argument('--workers', type=int, default=be.recommend_workers())
    ap.add_argument('--max-pending', type=int, default=0,
                    help='CPU future queue size; 0 means auto based on workers')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    be.configure_runtime_threads()

    if not be.HAVE_RIR:
        raise RuntimeError('Missing RIR deps. Install: pip install rir-generator soundfile scipy')

    plan_file = Path(args.plan_file)
    if not plan_file.exists():
        raise RuntimeError(f'Plan file not found: {plan_file}')

    sim_cache = Path(args.sim_cache)
    if not sim_cache.exists():
        raise RuntimeError(f'Sim RIR cache not found: {sim_cache}')

    plan_rows = be.read_plan(plan_file)
    print(f'[plan] loaded: {plan_file} ({len(plan_rows)} entries)')
    print(f'[cache] using sim RIR cache: {sim_cache}')

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    OUT_INFO_DIR.mkdir(parents=True, exist_ok=True)

    if PROTO_FILE.exists():
        existing_proto = set(PROTO_FILE.read_text(encoding='utf-8').splitlines())
    else:
        existing_proto = set()

    jobs = []
    for row in plan_rows:
        src = EVAL_FLAC_DIR / f"{row['src_fname']}.flac"
        out_stem = to_rir_only_name(row['out_fname'])
        out = OUT_DIR / f'{out_stem}.flac'
        if out.exists():
            continue
        if not src.exists():
            continue

        jobs.append({
            'speaker': row['speaker'],
            'attack_id': row['attack_id'],
            'label': row['label'],
            'seed': int(row.get('seed', 0)),
            'src': str(src),
            'out': str(out),
            'rir_src': row['rir_src'],
            'rir_path': row['rir_path'],
            'rir_bucket': row['rir_bucket'],
        })

    print(f'[stage] RIR-only jobs: {len(jobs)}')

    if args.dry_run:
        print('DONE (dry-run)')
        return

    failed_records = []
    appended = 0

    with PROTO_FILE.open('a', encoding='utf-8') as pf:
        if args.max_pending > 0:
            max_pending = args.max_pending
        else:
            max_pending = min(max(args.workers * 12, 256), 4096)

        done_n = 0
        failed_n = 0

        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(str(sim_cache),)) as ex:
            pending = set()
            submit_idx = 0
            while submit_idx < len(jobs) or pending:
                while submit_idx < len(jobs) and len(pending) < max_pending:
                    pending.add(ex.submit(_process_rir_only_job, jobs[submit_idx]))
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
                        failed_records.append({'stage': 'rir', 'error': str(e)})
                        if failed_n <= 10:
                            print(f'[warn][rir] job failed: {e}')
                    finally:
                        done_n += 1
                        if done_n % 500 == 0 or done_n == len(jobs):
                            print(
                                f'[progress][rir] {done_n}/{len(jobs)} '
                                f'({done_n / len(jobs) * 100:.2f}%), failed={failed_n}'
                            )

    if failed_records:
        with FAILED_FILE.open('w', encoding='utf-8') as f:
            for rec in failed_records:
                f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        print(f'[warn] wrote failed records: {FAILED_FILE} ({len(failed_records)})')

    shutil.rmtree(TMP_DIR, ignore_errors=True)
    print(f'DONE: appended {appended} lines to {PROTO_FILE}')


if __name__ == '__main__':
    main()
