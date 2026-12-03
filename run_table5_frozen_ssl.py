#!/usr/bin/env python3
"""Table 5: three source-only frozen XLS-R/AASIST runs and cross-domain scoring.

Usage:
  ./run_table5_frozen_ssl.py --write-config datasets.json
  ./run_table5_frozen_ssl.py --datasets datasets.json --prepare
  ./run_table5_frozen_ssl.py --datasets datasets.json --smoke
  ./run_table5_frozen_ssl.py --datasets datasets.json --launch
  ./run_table5_frozen_ssl.py --status

Each external dataset entry needs audio_dir and protocol. Formats are 'asv'
(speaker, utterance, ... attack, ... bonafide/spoof), 'df2021' (official keys,
eval phase only), 'itw' (official meta.csv), or 'manifest' (CSV columns
key,path,label,speaker,attack; paths relative to audio_dir or absolute).
All inputs must be accessible before launching any training. Missing KDFC
evaluation audio is reported and excluded using one common four-way cohort.
Other missing audio is fatal. Existing runs resume from last.pt, including
optimizer/scheduler/scaler/RNG state, without overwriting completed results.
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DEFAULT_OUT = HERE / 'exp_result/Table5_frozen_SSL'
SOURCES = ('KDFC', '19LA', 'ASV5')
TARGETS = ('KDFC_clean', 'KDFC_codec', 'KDFC_rir', 'KDFC_both',
           '19LA_eval', '21DF_eval', 'ASV5_eval', 'ITW_eval')
FIELDS = ('key', 'path', 'label', 'speaker', 'attack')


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def template():
    cfg = json.loads((HERE / 'config/ssl_before_silence_trim.conf').read_text())
    base = Path(cfg['database_path'])
    data = {}
    for split in ('train', 'dev'):
        data['KDFC_' + split] = dict(audio_dir=str(base / split / 'flac'),
            protocol=str(base / 'INFO' / f'KDFC_{split}_info.txt'), format='asv')
    for name, spec in cfg['eval_sets'].items():
        data['KDFC_' + name] = dict(audio_dir=spec['audio_dir'],
            protocol=spec['trial_path'], format='asv')
    for domain in ('19LA', 'ASV5'):
        for split in ('train', 'dev', 'eval'):
            data[domain + '_' + split] = dict(audio_dir='', protocol='', format='asv')
    data['21DF_eval'] = dict(audio_dir='', protocol='', format='df2021')
    la = HERE / 'LA'
    for split in ('train', 'dev', 'eval'):
        suffix = 'trn' if split == 'train' else 'trl'
        data['19LA_' + split].update(
            audio_dir=str(la / f'ASVspoof2019_LA_{split}' / 'flac'),
            protocol=str(la / 'ASVspoof2019_LA_cm_protocols' /
                         f'ASVspoof2019.LA.cm.{split}.{suffix}.txt'))
    asv5 = ROOT / 'data/ASV5/ASV5'
    data['ASV5_train'].update(audio_dir=str(asv5 / 'train/flac'),
        protocol=str(asv5 / 'INFO/ASVspoof5.train.tsv'), format='asv5')
    data['ASV5_dev'].update(audio_dir=str(asv5 / 'dev/flac'),
        protocol=str(asv5 / 'INFO/ASVspoof5.dev.track_1.tsv'), format='asv5')
    data['ASV5_eval'].update(audio_dir=str(asv5 / 'eval/flac'),
        protocol=str(asv5 / 'INFO/KDFC_eval_info.txt'))
    df21 = ROOT / 'data/21DF/21DF'
    data['21DF_eval'].update(audio_dir=str(df21 / 'eval/flac'),
        protocol=str(df21 / 'INFO/KDFC_eval_info.txt'), format='asv')
    itw = ROOT / 'data/ITW/release_in_the_wild'
    data['ITW_eval'] = dict(audio_dir=str(itw), protocol=str(itw / 'meta.csv'), format='itw')
    return data


def parse_dataset(name, spec):
    if not spec.get('audio_dir') or not spec.get('protocol'):
        raise ValueError(f'{name}: configure audio_dir and protocol in --datasets JSON')
    root, protocol = Path(spec['audio_dir']).resolve(), Path(spec['protocol']).resolve()
    if not root.is_dir() or not protocol.is_file():
        raise FileNotFoundError(f'{name}: {root}, {protocol}')
    rows = []
    fmt = spec.get('format', 'asv')
    if fmt in ('manifest', 'itw'):
        with protocol.open(newline='') as f:
            for r in csv.DictReader(f):
                key = r.get('key', r.get('file', ''))
                rows.append(dict(key=key, path=str(root / r.get('path', key)),
                    label=r['label'], speaker=r.get('speaker', '-'), attack=r.get('attack', '-')))
    elif fmt in ('asv', 'asv5', 'df2021'):
        for line in protocol.read_text().splitlines():
            p = line.split()
            if not p or p[0].startswith('#') or p[0].lower() in ('speaker_id', 'speaker'):
                continue
            if fmt == 'asv5':
                if len(p) != 10 or p[8].lower() not in ('bonafide', 'spoof'):
                    raise ValueError(f'{name}: expected official 10-column ASVspoof5 row: {line}')
                label = p[8].lower()
                attacks = [p[7]] if p[7].startswith('A') and p[7][1:].isdigit() else []
            else:
                labels = [v for v in p if v.lower() in ('bonafide', 'spoof')]
                if len(p) < 3 or len(labels) != 1:
                    raise ValueError(f'{name}: ambiguous protocol row: {line}')
                label = labels[0]
                attacks = [v for v in p[2:] if v.startswith('A') and v[1:].isdigit()]
            if fmt == 'df2021':
                if len(p) < 8 or p[7] not in ('eval', 'progress', 'hidden'):
                    raise ValueError(f'{name}: expected official DF2021 phase at column 8')
                if p[7] != 'eval':
                    continue
            key = p[1]
            filename = key if Path(key).suffix else key + '.flac'
            rows.append(dict(key=key, path=str(root / filename), label=label,
                speaker=p[0], attack=attacks[-1] if attacks else '-'))
    else:
        raise ValueError(f'Unknown format {fmt}')
    seen = set()
    for r in rows:
        r['label'] = r['label'].lower().replace(' ', '').replace('-', '')
        if not r['key'] or r['key'] in seen or r['label'] not in ('bonafide', 'spoof'):
            raise ValueError(f'{name}: duplicate key or invalid label: {r}')
        seen.add(r['key'])
    if {r['label'] for r in rows} != {'bonafide', 'spoof'}:
        raise ValueError(f'{name}: both classes required')
    return rows


def base_key(key):
    key = Path(key).stem
    for suffix in ('_CR', '_C', '_R'):
        if key.endswith(suffix):
            return key[:-len(suffix)]
    return key


def prepare(args):
    spec = json.loads(args.datasets.read_text())
    names = tuple(f'{s}_{p}' for s in SOURCES for p in ('train', 'dev')) + TARGETS
    data, audit, errors = {}, {}, []
    for name in names:
        try:
            rows = parse_dataset(name, spec[name])
            missing = [r for r in rows if not Path(r['path']).is_file()]
            audit[name] = dict(protocol_count=len(rows), missing_count=len(missing), missing=missing,
                               protocol_sha256=digest(spec[name]['protocol']))
            if missing and name not in TARGETS[:4]:
                raise ValueError(f'{name}: {len(missing)} missing files')
            data[name] = [r for r in rows if Path(r['path']).is_file()]
            print(f'{name}: {len(data[name])} available / {len(rows)}', flush=True)
        except (KeyError, ValueError, FileNotFoundError) as e:
            errors.append(str(e))
    dump(args.out / 'preflight.json', dict(datasets=audit, errors=errors))
    if errors:
        raise RuntimeError('Preflight failed:\n' + '\n'.join(errors))
    maps = [{base_key(r['key']): r for r in data[n]} for n in TARGETS[:4]]
    if any(len(m) != len(data[n]) for m, n in zip(maps, TARGETS[:4])):
        raise ValueError('Ambiguous KDFC base IDs')
    common = set.intersection(*(set(m) for m in maps))
    for key in common:
        if len({(m[key]['speaker'], m[key]['label']) for m in maps}) != 1:
            raise ValueError(f'Paired speaker/label mismatch: {key}')
    clean = maps[0]
    for name, m in zip(TARGETS[:4], maps):
        data[name] = [dict(m[k], attack=clean[k]['attack']) for k in sorted(common)]
        if {r['label'] for r in data[name]} != {'bonafide', 'spoof'}:
            raise ValueError('Empty or single-class paired cohort')
    # File identity disjointness is checked for each source; cross-domain
    # speaker identifiers are not assumed to be globally comparable.
    for source in SOURCES:
        tr = {r['path'] for r in data[source + '_train']}
        dv = {r['path'] for r in data[source + '_dev']}
        ev = {r['path'] for r in data['KDFC_clean' if source == 'KDFC' else source + '_eval']}
        if tr & dv or tr & ev or dv & ev:
            raise ValueError(f'{source}: train/dev/eval file overlap')
    hashes = {}
    for name, rows in data.items():
        path = args.out / 'manifests' / (name + '.csv')
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w', newline='') as f:
            w = csv.DictWriter(f, FIELDS)
            w.writeheader()
            w.writerows(rows)
        hashes[name] = digest(path)
    dump(args.out / 'prepared.json', dict(manifest_hashes=hashes, paired_count=len(common),
        ssl_sha256=digest(args.ssl), source_config=spec))


def read_rows(out, name):
    with (out / 'manifests' / (name + '.csv')).open(newline='') as f:
        return list(csv.DictReader(f))


def worker(args):
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    os.environ.setdefault('OMP_NUM_THREADS', '2')
    import random
    import numpy as np
    import soundfile as sf
    import torch
    from scipy.signal import resample_poly
    from math import gcd
    from torch.utils.data import DataLoader, Dataset
    from main_ssl_kdfc import make_model, pad_random, pad_repeat, train_epoch
    from utils import create_optimizer, seed_worker
    from evaluation import compute_eer
    if not args.worker_smoke:
        prepared = json.loads((args.out / 'prepared.json').read_text())
        for name, expected in prepared['manifest_hashes'].items():
            if digest(args.out / 'manifests' / (name + '.csv')) != expected:
                raise RuntimeError(f'Manifest changed since preflight: {name}')
        if digest(args.ssl) != prepared['ssl_sha256']:
            raise RuntimeError('Pretrained SSL checkpoint changed since preflight')
    torch.set_num_threads(2)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; refusing CPU training')
    torch.cuda.manual_seed_all(args.seed)
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    config = json.loads((HERE / 'config/ssl_before_silence_trim.conf').read_text())
    config.update(batch_size=args.batch_size, num_epochs=args.epochs, use_amp='True')
    config['model_config'].update(ssl_checkpoint_path=str(args.ssl), freeze_ssl='True')
    model = make_model(config, 'cuda')
    if any(p.requires_grad for p in model.ssl_model.parameters()):
        raise RuntimeError('SSL encoder was not frozen')
    run = args.out / args.source
    run.mkdir(exist_ok=True)

    class Audio(Dataset):
        def __init__(self, rows, training=False):
            self.rows, self.training = rows, training

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, i):
            row = self.rows[i]
            x, sr = sf.read(row['path'], dtype='float32', always_2d=True)
            x = x.mean(axis=1)
            if sr != 16000:
                g = gcd(sr, 16000)
                x = resample_poly(x, 16000 // g, sr // g).astype('float32')
            if len(x) == 0 or not np.isfinite(x).all():
                raise ValueError(f'Empty/nonfinite audio: {row["path"]}')
            crop = pad_random if self.training else pad_repeat
            return torch.from_numpy(crop(x, 64600).copy()), int(row['label'] == 'bonafide')

    gen = torch.Generator().manual_seed(args.seed)

    def loader(rows, training=False):
        return DataLoader(Audio(rows, training), batch_size=args.batch_size,
            shuffle=training, drop_last=training, num_workers=args.workers,
            pin_memory=True, worker_init_fn=seed_worker, generator=gen if training else None)

    def score(rows):
        model.eval()
        values = []
        with torch.no_grad():
            for x, _ in loader(rows):
                with torch.cuda.amp.autocast(enabled=True):
                    logits = model(x.cuda(non_blocking=True))
                v = logits[:, 1].float().cpu().numpy()
                if not np.isfinite(v).all():
                    raise RuntimeError('Nonfinite scores')
                values.extend(v.tolist())
        return np.asarray(values)

    def eer(rows, values):
        labels = np.array([r['label'] == 'bonafide' for r in rows])
        return float(100 * compute_eer(values[labels], values[~labels])[0])

    def backend():
        return {k: v.detach().cpu() for k, v in model.state_dict().items()
                if not k.startswith('ssl_model.')}

    def restore(state):
        result = model.load_state_dict(state, strict=False)
        if result.unexpected_keys or any(not k.startswith('ssl_model.') for k in result.missing_keys):
            raise RuntimeError(f'Invalid backend checkpoint: {result}')

    def save(path, state):
        tmp = path.with_suffix('.tmp')
        torch.save(state, tmp)
        tmp.replace(path)

    if args.worker_smoke:
        # Exercise identical model memory on available real audio before the
        # external source paths have been supplied. These are never saved as runs.
        cfg = template()
        train_rows = parse_dataset('smoke_train', cfg['KDFC_train'])[:args.batch_size * 2]
        dev_rows = parse_dataset('smoke_dev', cfg['KDFC_dev'])[:args.batch_size]
    else:
        train_rows, dev_rows = read_rows(args.out, args.source + '_train'), read_rows(args.out, args.source + '_dev')
    train = loader(train_rows, True)
    opt = dict(config['optim_config'], epochs=args.epochs, steps_per_epoch=len(train))
    optimizer, scheduler = create_optimizer((p for p in model.parameters() if p.requires_grad), opt)
    scaler = torch.cuda.amp.GradScaler(enabled=True)
    if args.worker_smoke:
        start = time.time()
        loss = train_epoch(train, model, optimizer, scheduler, scaler, 'cuda', config)
        values = score(dev_rows[:args.batch_size])
        if not np.isfinite(loss) or not np.isfinite(values).all():
            raise RuntimeError('Smoke test produced nonfinite outputs')
        dump(run / 'smoke.json', dict(loss=loss, seconds=time.time()-start,
            peak_memory_mb=torch.cuda.max_memory_allocated()/2**20, gpu=args.gpu))
        return
    best, start_epoch = float('inf'), 0
    last = run / 'last.pt'
    if last.exists():
        state = torch.load(last, map_location='cpu')
        restore(state['backend'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        scaler.load_state_dict(state['scaler'])
        best, start_epoch = state['best_dev_eer'], state['epoch'] + 1
        random.setstate(state['python_rng'])
        np.random.set_state(state['numpy_rng'])
        torch.set_rng_state(state['torch_rng'])
        torch.cuda.set_rng_state_all(state['cuda_rng'])
        gen.set_state(state['loader_rng'])
    for epoch in range(start_epoch, args.epochs):
        start = time.time()
        loss = train_epoch(train, model, optimizer, scheduler, scaler, 'cuda', config)
        values = score(dev_rows)
        dev_eer = eer(dev_rows, values)
        if not np.isfinite(loss) or not np.isfinite(dev_eer):
            raise RuntimeError('Nonfinite training metric')
        if dev_eer < best:
            best = dev_eer
            save(run / 'best.pt', dict(backend=backend(), epoch=epoch, dev_eer=best))
        save(last, dict(backend=backend(), optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(), scaler=scaler.state_dict(), epoch=epoch,
            best_dev_eer=best, python_rng=random.getstate(), numpy_rng=np.random.get_state(),
            torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(), loader_rng=gen.get_state()))
        metric = dict(epoch=epoch, loss=loss, dev_eer=dev_eer, best_dev_eer=best, seconds=time.time()-start)
        with (run / 'epochs.jsonl').open('a') as f:
            f.write(json.dumps(metric) + '\n')
        dump(run / 'status.json', dict(stage='train', **metric))
        print(metric, flush=True)
    state = torch.load(run / 'best.pt', map_location='cpu')
    restore(state['backend'])
    checkpoint_hash = digest(run / 'best.pt')
    results = {}
    for target in TARGETS:
        dump(run / 'status.json', dict(stage='eval', target=target))
        rows = read_rows(args.out, target)
        values = score(rows)
        path = run / (target + '_scores.csv')
        with path.open('w', newline='') as f:
            w = csv.DictWriter(f, (*FIELDS, 'score'))
            w.writeheader()
            w.writerows(dict(r, score=float(v)) for r, v in zip(rows, values))
        result = dict(pooled_eer=eer(rows, values), n=len(rows))
        if target.startswith('KDFC_'):
            bona = np.array([r['label'] == 'bonafide' for r in rows])
            attacks = sorted({r['attack'] for r in rows if r['label'] == 'spoof'})
            per_attack = {}
            for attack in attacks:
                spoof = np.array([r['attack'] == attack and r['label'] == 'spoof' for r in rows])
                per_attack[attack] = float(100 * compute_eer(values[bona], values[spoof])[0])
            known = [v for a, v in per_attack.items() if a in {f'A{i:02d}' for i in range(1, 7)}]
            unseen = [v for a, v in per_attack.items() if a in {f'A{i:02d}' for i in range(13, 22)}]
            if len(known) != 6 or len(unseen) != 9 or len(attacks) != 15:
                raise ValueError(f'Unexpected KDFC attack mapping: {attacks}')
            result.update(K=float(np.mean(known)), U=float(np.mean(unseen)), per_attack=per_attack)
        results[target] = result
        dump(run / 'results.json', dict(checkpoint_sha256=checkpoint_hash,
            best_epoch=state['epoch'], best_dev_eer=state['dev_eer'], targets=results))
    dump(run / 'status.json', dict(stage='complete', checkpoint_sha256=checkpoint_hash))


def aggregate(out):
    columns = ('Train', 'KC', 'KV', 'UC', 'UV', '19LA', 'ASV5', '21DF', 'ITW')
    rows = []
    for source in SOURCES:
        r = json.loads((out / source / 'results.json').read_text())['targets']
        rows.append(dict(Train=source, KC=r['KDFC_clean']['K'], KV=r['KDFC_both']['K'],
            UC=r['KDFC_clean']['U'], UV=r['KDFC_both']['U'],
            **{t: r[t + '_eval']['pooled_eer'] for t in ('19LA', 'ASV5', '21DF', 'ITW')}))
    with (out / 'table5.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, columns)
        w.writeheader()
        w.writerows(rows)
    lines = [' & '.join([r['Train']] + [f'{r[c]:.2f}' for c in columns[1:]]) + r' \\' for r in rows]
    (out / 'table5_rows.tex').write_text('\n'.join(lines) + '\n')
    r = json.loads((out / 'KDFC/results.json').read_text())['targets']
    cells = [r['KDFC_' + condition][group]
             for condition in ('clean', 'codec', 'rir', 'both') for group in ('K', 'U')]
    (out / 'table4_ssl_row.tex').write_text('SSL-AASIST & ' +
        ' & '.join(f'{v:.2f}' for v in cells) + r' \\' + '\n')


def manage(args):
    import fcntl
    lock = (args.out / 'run.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    children, handles = [], []
    def stop(signum, frame):
        for p in children:
            if p.poll() is None:
                p.terminate()
        for p in children:
            p.wait()
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        for source, gpu in zip(SOURCES, args.gpus.split(',')):
            status = args.out / source / 'status.json'
            if not args.smoke and status.exists() and json.loads(status.read_text()).get('stage') == 'complete':
                continue
            cmd = [sys.executable, str(Path(__file__).resolve()), '--worker', '--source', source,
                '--gpu', gpu, '--out', str(args.out), '--ssl', str(args.ssl),
                '--epochs', str(args.epochs), '--batch-size', str(args.batch_size),
                '--workers', str(args.workers), '--seed', str(args.seed),
                '--memory-fraction', str(.43 if args.gpus.split(',').count(gpu) > 1 else .60)]
            if args.smoke:
                cmd.append('--worker-smoke')
            handle = (args.out / f'{source}{"_smoke" if args.smoke else ""}.log').open('a')
            handles.append(handle)
            p = subprocess.Popen(cmd, stdout=handle, stderr=subprocess.STDOUT, cwd=HERE)
            children.append(p)
            print(f'{source}: gpu={gpu} pid={p.pid}', flush=True)
        dump(args.out / ('smoke_pids.json' if args.smoke else 'pids.json'),
             dict(manager=os.getpid(), workers=[p.pid for p in children]))
        failed = False
        while any(p.poll() is None for p in children):
            failed = failed or any(p.poll() not in (None, 0) for p in children)
            time.sleep(2)
        failed = failed or any(p.returncode for p in children)
        if failed:
            raise RuntimeError('Worker failed; inspect domain logs. Other workers were allowed to finish.')
        if not args.smoke:
            aggregate(args.out)
    finally:
        for h in handles:
            h.close()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--datasets', type=Path)
    p.add_argument('--out', type=Path, default=DEFAULT_OUT)
    p.add_argument('--ssl', type=Path, default=HERE / 'pretrained/xlsr2_300m.pt')
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--seed', type=int, default=1234)
    p.add_argument('--gpus', default='0,0,1', help='KDFC,19LA,ASV5 GPU assignments')
    p.add_argument('--write-config', type=Path)
    p.add_argument('--prepare', action='store_true')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--launch', action='store_true')
    p.add_argument('--status', action='store_true')
    p.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--worker-smoke', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--source', choices=SOURCES)
    p.add_argument('--gpu', default='0')
    p.add_argument('--memory-fraction', type=float, default=.43)
    args = p.parse_args()
    args.out, args.ssl = args.out.resolve(), args.ssl.resolve()
    if args.write_config:
        if args.write_config.exists():
            raise FileExistsError(args.write_config)
        dump(args.write_config, template())
        return
    if args.status:
        for source in SOURCES:
            f = args.out / source / 'status.json'
            print(source, f.read_text() if f.exists() else 'not started')
        return
    if args.worker:
        worker(args)
        return
    if args.smoke:
        if len(args.gpus.split(',')) != 3 or args.batch_size < 2:
            p.error('Smoke test requires three GPU assignments and batch-size >= 2')
        args.out.mkdir(parents=True, exist_ok=True)
        manage(args)
        return
    if not args.datasets or len(args.gpus.split(',')) != 3 or args.batch_size < 2 or args.epochs < 1:
        p.error('--datasets JSON, three GPU assignments, batch-size >= 2 and epochs >= 1 required')
    args.out.mkdir(parents=True, exist_ok=True)
    settings = dict(epochs=args.epochs, batch_size=args.batch_size, seed=args.seed,
        ssl=str(args.ssl), datasets_sha256=digest(args.datasets), runner_sha256=digest(__file__))
    settings_file = args.out / 'settings.json'
    if settings_file.exists() and json.loads(settings_file.read_text()) != settings:
        raise ValueError('Settings changed: use a new --out directory to avoid mixing runs')
    if not settings_file.exists():
        prepare(args)
        dump(settings_file, settings)
    if args.prepare:
        return
    if args.launch:
        # The detached manager retains the lock and reaps all three workers.
        cmd = [sys.executable, str(Path(__file__).resolve())] + [v for v in sys.argv[1:] if v != '--launch']
        with (args.out / 'manager.log').open('a') as f:
            child = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, start_new_session=True)
        print(f'Launched manager pid={child.pid}; logs: {args.out}')
    else:
        manage(args)


if __name__ == '__main__':
    main()
