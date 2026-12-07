#!/usr/bin/env python3
"""Rebuild the KDFC development set (Clean 60 / Codec 20 / RIR 15 / Both 5 %) from recorded settings.

Reads clean files from data/KDFC/dev_clean/flac and the per-utterance settings in
data/KDFC/INFO/dev_processing.txt; writes data/KDFC/dev/flac.
"""
import argparse
import math
import re
import shutil
import subprocess
from pathlib import Path

try:
    import numpy as np
    import scipy.signal as ss
    import soundfile as sf
    import rir_generator as rir
    HAVE_RIR = True
except Exception:
    HAVE_RIR = False

ROOT = Path(__file__).resolve().parents[1]  # repository root
KDFC_DIR = ROOT / 'data' / 'KDFC'
DEV_FLAC_DIR = KDFC_DIR / 'dev_clean' / 'flac'
OUT_DIR = KDFC_DIR / 'dev' / 'flac'
OUT_INFO = KDFC_DIR / 'INFO' / 'dev_processing.txt'


def ffmpeg_run(cmd):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def apply_codec(in_flac: Path, out_flac: Path, codec_name: str, params: dict, tmp_dir: Path):
    if codec_name == 'aac':
        codec_args = ['-c:a', 'aac', '-b:a', f"{params['kbps']}k"]
    elif codec_name == 'opus':
        codec_args = ['-c:a', 'libopus', '-b:a', f"{params['kbps']}k"]
    elif codec_name == 'mp3':
        codec_args = ['-c:a', 'libmp3lame', '-b:a', f"{params['kbps']}k"]
    elif codec_name == 'vorbis':
        codec_args = ['-c:a', 'libvorbis', '-q:a', str(params['q'])]
    else:
        raise RuntimeError(f'Unknown codec: {codec_name}')

    tmp_enc = tmp_dir / (out_flac.stem + '.tmp')
    if codec_name == 'opus':
        tmp_enc = tmp_enc.with_suffix('.opus')
    elif codec_name == 'mp3':
        tmp_enc = tmp_enc.with_suffix('.mp3')
    elif codec_name == 'vorbis':
        tmp_enc = tmp_enc.with_suffix('.ogg')
    else:
        tmp_enc = tmp_enc.with_suffix('.m4a')

    cmd_enc = ['ffmpeg', '-y', '-i', str(in_flac), '-ar', '16000', '-ac', '1'] + codec_args + [str(tmp_enc)]
    cmd_dec = ['ffmpeg', '-y', '-i', str(tmp_enc), '-ar', '16000', '-ac', '1', str(out_flac)]
    ffmpeg_run(cmd_enc)
    ffmpeg_run(cmd_dec)
    tmp_enc.unlink(missing_ok=True)


def apply_rir_from_params(in_flac: Path, out_flac: Path, params: dict):
    if not HAVE_RIR:
        raise RuntimeError('Missing RIR deps. Install: pip install rir-generator soundfile scipy')
    x, fs = sf.read(str(in_flac), always_2d=False)
    if x.ndim > 1:
        x = x[:, 0]

    L = params['L']
    r = params['r']
    s = params['s']
    rt60 = params['rt60']
    alpha = params['alpha']
    nsample = int(fs * 0.6)
    h = rir.generate(
        c=340,
        fs=fs,
        r=list(r),
        s=list(s),
        L=list(L),
        reverberation_time=rt60,
        nsample=nsample,
    )
    h = np.asarray(h).reshape(-1)
    y = ss.fftconvolve(x, h)[:len(x)]
    y = (1 - alpha) * x + alpha * y
    mx = np.max(np.abs(y))
    if mx > 1.0:
        y = y / mx
    sf.write(str(out_flac), y, fs)


def parse_codec_token(tok: str):
    if tok.startswith('aac@'):
        kbps = int(tok.split('@')[1].replace('k', ''))
        return 'aac', {'kbps': kbps}
    if tok.startswith('opus@'):
        kbps = int(tok.split('@')[1].replace('k', ''))
        return 'opus', {'kbps': kbps}
    if tok.startswith('mp3@'):
        kbps = int(tok.split('@')[1].replace('k', ''))
        return 'mp3', {'kbps': kbps}
    if tok.startswith('vorbis@q'):
        q = int(tok.split('@q')[1])
        return 'vorbis', {'q': q}
    raise RuntimeError(f'Unknown codec token: {tok}')


def parse_params(tokens):
    params = {}
    for t in tokens:
        if t.startswith('alpha='):
            params['alpha'] = float(t.split('=')[1])
        elif t.startswith('rt60='):
            params['rt60'] = float(t.split('=')[1])
        elif t.startswith('L='):
            nums = t.split('=')[1].split(',')
            params['L'] = tuple(float(x) for x in nums)
        elif t.startswith('r='):
            nums = t.split('=')[1].split(',')
            params['r'] = tuple(float(x) for x in nums)
        elif t.startswith('s='):
            nums = t.split('=')[1].split(',')
            params['s'] = tuple(float(x) for x in nums)
    return params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = OUT_DIR / '_tmp_rebuild'
    if not args.dry_run:
        tmp_dir.mkdir(parents=True, exist_ok=True)

    lines = OUT_INFO.read_text(encoding='utf-8').splitlines()
    for line in lines:
        if not line.strip():
            continue
        parts = line.split()
        speaker, fname = parts[0], parts[1]
        cond = parts[2]
        src = DEV_FLAC_DIR / f'{fname}.flac'
        out = OUT_DIR / f'{fname}.flac'
        if out.exists():
            continue
        if args.dry_run:
            print(f"dry_run {fname} {cond}")
            continue

        if cond == 'clean':
            shutil.copy2(src, out)
            continue

        if cond == 'codec':
            codec_tok = parts[3]
            codec_name, params = parse_codec_token(codec_tok)
            apply_codec(src, out, codec_name, params, tmp_dir)
            continue

        if cond == 'rir':
            params = parse_params(parts[3:])
            apply_rir_from_params(src, out, params)
            continue

        if cond == 'codec_rir':
            codec_tok = parts[3]
            codec_name, cparams = parse_codec_token(codec_tok)
            tmp_flac = tmp_dir / f'{fname}.codec.flac'
            apply_codec(src, tmp_flac, codec_name, cparams, tmp_dir)
            rparams = parse_params(parts[4:])
            apply_rir_from_params(tmp_flac, out, rparams)
            tmp_flac.unlink(missing_ok=True)
            continue

        raise RuntimeError(f'Unknown condition: {cond}')

    if not args.dry_run:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    print('DONE')


if __name__ == '__main__':
    main()
