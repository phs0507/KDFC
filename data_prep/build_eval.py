#!/usr/bin/env python3
import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED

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
INFO_DIR = KDFC_DIR / 'INFO'

EVAL_INFO = INFO_DIR / 'KDFC_eval_info.txt'
EVAL_VARIANTS_INFO = INFO_DIR / 'KDFC_eval_both_info.txt'
EVAL_FLAC_DIR = KDFC_DIR / 'eval' / 'flac'
# strong variants are stored separately
VARIANT_DIR = KDFC_DIR / 'eval_both' / 'flac'
VARIANT_INFO = INFO_DIR / 'eval_processing_plan.jsonl'

# Strong-variant AttackID mapping (Table 2c)
# known -> A07~A12, unseen -> A22~A30
STRONG_ATTACK_ID = {
    'GPT-SoVITS': 'A07',
    'XTTS': 'A08',
    'Zonos': 'A09',
    'fish-speech': 'A10',
    'RVC': 'A11',
    'seed-vc': 'A12',
    'OpenVoice': 'A22',
    'chatterbox': 'A23',
    'CosyVoice': 'A24',
    'FreeVC': 'A25',
    'Diff-HierVC': 'A26',
    'taco2': 'A27',
    'taco2_waveglow': 'A27',
    'supertonic': 'A28',
    'elevenlabs-python': 'A29',
    'typecast-python': 'A30',
}

TRAD_CODECS = [
    # (name, ffmpeg_args_template, note_template)
    ('aac',    ['-c:a', 'aac',        '-b:a', '{kbps}k'],  'aac@{kbps}k'),
    ('opus',   ['-c:a', 'libopus',    '-b:a', '{kbps}k'],  'opus@{kbps}k'),
    ('mp3',    ['-c:a', 'libmp3lame', '-b:a', '{kbps}k'],  'mp3@{kbps}k'),
    ('vorbis', ['-c:a', 'libvorbis',  '-q:a', '{q}'],      'vorbis@q{q}'),
    ('amrwb',  ['-c:a', 'libvo_amrwbenc', '-b:a', '{kbps}k'], 'amrwb@{kbps}k'),
    ('speex',  ['-c:a', 'libspeex',      '-b:a', '{kbps}k'], 'speex@{kbps}k'),
]

# eval codec ranges (strong)
AAC_KBPS_RANGE = (24, 48)
OPUS_KBPS_RANGE = (8, 16)
MP3_KBPS_RANGE = (24, 48)
VORBIS_Q_RANGE = (1, 3)
AMRWB_KBPS_RANGE = (6.6, 23.85)
SPEEX_KBPS_RANGE = (5.75, 34.2)

# Strong RIR (reduced strength for intelligibility)
RIR_ALPHA_RANGE = (0.30, 0.60)
RIR_RT60_RANGE = (0.60, 1.10)
RIR_ROOM_X_RANGE = (4.0, 10.0)
RIR_ROOM_Y_RANGE = (4.0, 8.0)
RIR_ROOM_Z_RANGE = (2.4, 3.6)
RIR_DIST_RANGE = (0.5, 3.0)
RIR_PREDELAY_MS_RANGE = (0, 20)
RIR_TAIL_LEN_S_RANGE = (0.60, 1.10)

# Measured RIR (BUT) mixing
MEASURED_RATIO = 0.5  # measured vs simulated
MEASURED_ALPHA_BUCKETS = {
    'A': (0.15, 0.30),
    'B': (0.30, 0.45),
    'C': (0.45, 0.60),
    # Backward-compatible aliases for older plan files.
    'mild': (0.15, 0.30),
    'mid': (0.30, 0.45),
    'strong': (0.45, 0.60),
}
MEASURED_ALPHA_DIST = ['A'] * 3 + ['B'] * 3 + ['C'] * 4

BUT_RIR_DIR = ROOT / 'data' / 'RIR' / 'BUT_ReverbDB'

# Room category tags (measured RIR)
ROOM_EXTREME_TAGS = {'VUT_FIT_L227'}  # stairway, strong reverb/noise (per BUT read_me)
ROOM_HOTEL_TAGS = {'Hotel_SkalskyDvur_ConferenceRoom2', 'Hotel_SkalskyDvur_Room112'}

# Use the currently active Python environment for neural codecs.
CODEC_PY = Path(sys.executable)
ENCODEC_PY = CODEC_PY
DAC_PY = CODEC_PY

RIR_CACHE_DIR = ROOT / 'data' / 'RIR' / 'cache'
SIM_CACHE_FILE = RIR_CACHE_DIR / 'sim_rir_cache.npz'
SIM_CACHE_FS = 16000

WORKER_DIR = ROOT / 'data_prep' / 'codec_workers'
ENCODEC_WORKER = WORKER_DIR / 'encodec_worker.py'
DAC_WORKER = WORKER_DIR / 'dac_worker.py'


def recommend_workers() -> int:
    """Conservative default for high-core machines to avoid I/O collapse."""
    ncpu = os.cpu_count() or 1
    if ncpu >= 64:
        return min(72, max(16, int(ncpu * 0.75)))
    if ncpu >= 16:
        return max(8, int(ncpu * 0.66))
    return max(1, ncpu // 2)


def configure_runtime_threads():
    """
    Prevent nested thread over-subscription.
    Each worker already parallelizes across processes.
    """
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    os.environ.setdefault('MKL_NUM_THREADS', '1')
    os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')

@dataclass
class Item:
    speaker: str
    fname: str  # without extension
    label: str  # bonafide / spoof
    algo: str


def parse_eval_info(path: Path):
    items = []
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        speaker = parts[0]
        fname = parts[1]
        label = parts[-1]
        if label == 'bonafide':
            algo = 'bonafide'
        else:
            algo = fname.split('_')[0]
        items.append(Item(speaker, fname, label, algo))
    return items


def ensure_dirs():
    VARIANT_DIR.mkdir(parents=True, exist_ok=True)
    INFO_DIR.mkdir(parents=True, exist_ok=True)


def ffmpeg_run(cmd):
    proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\n{proc.stderr}")


def ffmpeg_has_encoder(encoder_name: str) -> bool:
    proc = subprocess.run(
        ['ffmpeg', '-hide_banner', '-encoders'],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        check=False,
    )
    return encoder_name in proc.stdout


class CodecWorker:
    def __init__(self, py_path: Path, script_path: Path, env=None):
        self.proc = subprocess.Popen(
            [str(py_path), str(script_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )

    def run(self, payload: dict):
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read() if self.proc.stderr else ''
            raise RuntimeError(f'Worker died. stderr:\n{err}')
        resp = json.loads(line)
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error", "worker error"))
        return resp

    def close(self):
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
            self.proc.terminate()
        except Exception:
            pass


def apply_codec_ffmpeg(in_flac: Path, out_flac: Path, codec_args, tmp_dir: Path):
    tmp_enc = tmp_dir / (out_flac.stem + '.tmp')
    if 'libopus' in codec_args:
        tmp_enc = tmp_enc.with_suffix('.opus')
    elif 'libmp3lame' in codec_args:
        tmp_enc = tmp_enc.with_suffix('.mp3')
    elif 'libvorbis' in codec_args:
        tmp_enc = tmp_enc.with_suffix('.ogg')
    elif 'libspeex' in codec_args:
        tmp_enc = tmp_enc.with_suffix('.spx')
    elif 'libvo_amrwbenc' in codec_args or 'libopencore_amrwb' in codec_args:
        tmp_enc = tmp_enc.with_suffix('.amr')
    else:
        tmp_enc = tmp_enc.with_suffix('.m4a')

    cmd_enc = ['ffmpeg', '-y', '-threads', '1', '-i', str(in_flac), '-ar', '16000', '-ac', '1'] + codec_args + [str(tmp_enc)]
    cmd_dec = ['ffmpeg', '-y', '-threads', '1', '-i', str(tmp_enc), '-ar', '16000', '-ac', '1', str(out_flac)]
    ffmpeg_run(cmd_enc)
    ffmpeg_run(cmd_dec)
    tmp_enc.unlink(missing_ok=True)


def generate_rir(fs, rng):
    if not HAVE_RIR:
        raise RuntimeError('Missing RIR deps. Install: pip install rir-generator soundfile scipy')
    Lx = rng.uniform(*RIR_ROOM_X_RANGE)
    Ly = rng.uniform(*RIR_ROOM_Y_RANGE)
    Lz = rng.uniform(*RIR_ROOM_Z_RANGE)
    rx = rng.uniform(0.5, Lx - 0.5)
    ry = rng.uniform(0.5, Ly - 0.5)
    rz = rng.uniform(1.0, Lz - 0.2)
    dist = rng.uniform(*RIR_DIST_RANGE)
    theta = rng.uniform(0, 2 * math.pi)
    sx = min(max(rx + dist * math.cos(theta), 0.5), Lx - 0.5)
    sy = min(max(ry + dist * math.sin(theta), 0.5), Ly - 0.5)
    sz = rng.uniform(1.0, Lz - 0.2)
    rt60 = rng.uniform(*RIR_RT60_RANGE)
    tail_len = rng.uniform(*RIR_TAIL_LEN_S_RANGE)
    nsample = int(fs * tail_len)
    h = rir.generate(
        c=340,
        fs=fs,
        r=[rx, ry, rz],
        s=[sx, sy, sz],
        L=[Lx, Ly, Lz],
        reverberation_time=rt60,
        nsample=nsample,
    )
    h = np.asarray(h).reshape(-1)
    params = {
        'alpha': None,
        'rt60': rt60,
        'L': (Lx, Ly, Lz),
        'r': (rx, ry, rz),
        's': (sx, sy, sz),
        'pre_delay_ms': None,
        'tail_len_s': tail_len,
    }
    return h, params


def build_sim_cache(cache_path: Path, seed: int):
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    # discretized bins -> number of cached filters
    bins = {
        'alpha': 4,
        'rt60': 3,
        'room': 3,
        'dist': 3,
        'predelay': 2,
        'tail': 2,
    }
    total = bins['alpha'] * bins['rt60'] * bins['room'] * bins['dist'] * bins['predelay'] * bins['tail']
    h_list = []
    params_list = []
    for idx in range(total):
        h, params = generate_rir(SIM_CACHE_FS, rng)
        pre_delay_ms = rng.uniform(*RIR_PREDELAY_MS_RANGE)
        pre_delay_samples = int(SIM_CACHE_FS * pre_delay_ms / 1000.0)
        if pre_delay_samples > 0:
            h = np.pad(h, (pre_delay_samples, 0))
        alpha = rng.uniform(*RIR_ALPHA_RANGE)
        params['alpha'] = alpha
        params['pre_delay_ms'] = pre_delay_ms
        h_list.append(h.astype(np.float32))
        params_list.append(params)
        if (idx + 1) % 24 == 0 or (idx + 1) == total:
            print(f'[cache] building sim RIR: {idx + 1}/{total}')
    np.savez_compressed(
        cache_path,
        h_list=np.array(h_list, dtype=object),
        params_list=np.array(params_list, dtype=object),
        fs=np.array([SIM_CACHE_FS]),
    )
    return total


def load_sim_cache(cache_path: Path):
    data = np.load(cache_path, allow_pickle=True)
    h_list = list(data['h_list'])
    params_list = list(data['params_list'])
    return h_list, params_list


def apply_rir_sim_cached(in_flac: Path, out_flac: Path, rng, h_list, params_list):
    if not HAVE_RIR:
        raise RuntimeError('Missing RIR deps. Install: pip install rir-generator soundfile scipy')
    x, fs = sf.read(str(in_flac), always_2d=False)
    if x.ndim > 1:
        x = x[:, 0]
    idx = rng.randrange(len(h_list))
    h = h_list[idx]
    params = dict(params_list[idx])
    # if sample rate differs, resample cached RIR
    if fs != SIM_CACHE_FS:
        g = math.gcd(SIM_CACHE_FS, fs)
        up = fs // g
        down = SIM_CACHE_FS // g
        h = ss.resample_poly(h, up, down)
    y = ss.fftconvolve(x, h)[:len(x)]
    alpha = params.get('alpha', rng.uniform(*RIR_ALPHA_RANGE))
    y = (1 - alpha) * x + alpha * y
    write_audio_pcm16_safe(out_flac, y, fs)
    return params


def load_rir_wav(path: Path, target_fs: int):
    h, fs = sf.read(str(path), always_2d=False)
    if h.ndim > 1:
        h = h[:, 0]
    if fs != target_fs:
        # resample using polyphase
        import math
        g = math.gcd(fs, target_fs)
        up = target_fs // g
        down = fs // g
        h = ss.resample_poly(h, up, down)
    return h


def write_audio_pcm16_safe(out_flac: Path, y, fs: int):
    y = np.asarray(y, dtype=np.float32)
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    mx = float(np.max(np.abs(y))) if y.size else 0.0
    if mx > 0.0:
        y = y / max(mx, 1.0) * 0.999
    y = np.clip(y, -0.999, 0.999)
    sf.write(str(out_flac), y, fs, subtype='PCM_16')


def measured_room_from_path(p: Path):
    for part in p.parts:
        if part.startswith('VUT_FIT_') or part.startswith('Hotel_'):
            return part
    return None


def measured_condition_from_path(p: Path):
    # Room condition is kept as analysis metadata only.
    room = measured_room_from_path(p)
    if room in ROOM_EXTREME_TAGS:
        return 'C'
    if room in ROOM_HOTEL_TAGS:
        return 'B'
    return 'A'


def apply_rir_measured(in_flac: Path, out_flac: Path, rng, rir_path: Path, alpha_bucket: str):
    if not HAVE_RIR:
        raise RuntimeError('Missing RIR deps. Install: pip install rir-generator soundfile scipy')
    x, fs = sf.read(str(in_flac), always_2d=False)
    if x.ndim > 1:
        x = x[:, 0]
    h = load_rir_wav(rir_path, fs)
    # limit extremely long RIRs for stability
    max_len = int(fs * 3.0)
    if len(h) > max_len:
        h = h[:max_len]
    y = ss.fftconvolve(x, h)[:len(x)]
    a_min, a_max = MEASURED_ALPHA_BUCKETS[alpha_bucket]
    alpha = rng.uniform(a_min, a_max)
    y = (1 - alpha) * x + alpha * y
    write_audio_pcm16_safe(out_flac, y, fs)
    return {
        'alpha': alpha,
        'rir_path': str(rir_path),
        'alpha_bucket': alpha_bucket,
        'room': measured_room_from_path(rir_path),
        'cond': measured_condition_from_path(rir_path),
    }


_SIM_CACHE = None
_SIM_PARAMS = None
_MEASURED_RIR_CACHE = {}
# Per-worker measured RIR cache size. With large RAM systems, 1024 is practical.
_MEASURED_RIR_CACHE_MAX = 1024


def _init_worker(sim_cache_path: str):
    global _SIM_CACHE, _SIM_PARAMS, _MEASURED_RIR_CACHE
    if sim_cache_path:
        h_list, params_list = load_sim_cache(Path(sim_cache_path))
        _SIM_CACHE = h_list
        _SIM_PARAMS = params_list
    _MEASURED_RIR_CACHE = {}


def _load_measured_rir_cached(rir_path: Path, target_fs: int):
    global _MEASURED_RIR_CACHE
    key = (str(rir_path), target_fs)
    hit = _MEASURED_RIR_CACHE.get(key)
    if hit is not None:
        return hit
    h = load_rir_wav(rir_path, target_fs)
    if len(_MEASURED_RIR_CACHE) >= _MEASURED_RIR_CACHE_MAX:
        old_key = next(iter(_MEASURED_RIR_CACHE))
        _MEASURED_RIR_CACHE.pop(old_key, None)
    _MEASURED_RIR_CACHE[key] = h
    return h


def apply_rir_measured_cached(in_flac: Path, out_flac: Path, rng, rir_path: Path, alpha_bucket: str):
    if not HAVE_RIR:
        raise RuntimeError('Missing RIR deps. Install: pip install rir-generator soundfile scipy')
    x, fs = sf.read(str(in_flac), always_2d=False)
    if x.ndim > 1:
        x = x[:, 0]
    h = _load_measured_rir_cached(rir_path, fs)
    max_len = int(fs * 3.0)
    if len(h) > max_len:
        h = h[:max_len]
    y = ss.fftconvolve(x, h)[:len(x)]
    a_min, a_max = MEASURED_ALPHA_BUCKETS[alpha_bucket]
    alpha = rng.uniform(a_min, a_max)
    y = (1 - alpha) * x + alpha * y
    write_audio_pcm16_safe(out_flac, y, fs)
    return {
        'alpha': alpha,
        'rir_path': str(rir_path),
        'alpha_bucket': alpha_bucket,
        'room': measured_room_from_path(rir_path),
        'cond': measured_condition_from_path(rir_path),
    }


def _process_cpu_job(job):
    it = job['item']
    src = Path(job['src'])
    out = Path(job['out'])
    tmp_dir = Path(job['tmp_dir'])
    rng = random.Random(job['seed'])

    # codec (traditional only)
    name = job['codec_name']
    codec_args = job['codec_args']
    note = job['note']
    tmp_flac = tmp_dir / f'{out.stem}.codec.flac'
    apply_codec_ffmpeg(src, tmp_flac, codec_args, tmp_dir)

    # RIR
    if job['rir_src'] == 'measured':
        params = apply_rir_measured_cached(tmp_flac, out, rng, Path(job['rir_path']), job['rir_bucket'])
        rir_note = f"measured:{Path(job['rir_path']).name} bucket={job['rir_bucket']} cond={params.get('cond')}"
    else:
        params = apply_rir_sim_cached(tmp_flac, out, rng, _SIM_CACHE, _SIM_PARAMS)
        rir_note = "sim"
    tmp_flac.unlink(missing_ok=True)

    aid = job['attack_id']
    line = (
        f"{it.speaker} {out.stem} codec_rir {note} "
        f"rir={rir_note} "
        + (f"alpha={params['alpha']:.3f} " if 'alpha' in params and params['alpha'] is not None else "")
        + (f"rt60={params['rt60']:.3f} " if 'rt60' in params and params['rt60'] is not None else "")
        + (f"L={params['L'][0]:.2f},{params['L'][1]:.2f},{params['L'][2]:.2f} " if 'L' in params and params['L'] is not None else "")
        + (f"r={params['r'][0]:.2f},{params['r'][1]:.2f},{params['r'][2]:.2f} " if 'r' in params and params['r'] is not None else "")
        + (f"s={params['s'][0]:.2f},{params['s'][1]:.2f},{params['s'][2]:.2f} " if 's' in params and params['s'] is not None else "")
        + (f"pre_delay_ms={params['pre_delay_ms']:.2f} " if 'pre_delay_ms' in params and params['pre_delay_ms'] is not None else "")
        + (f"tail_len_s={params['tail_len_s']:.2f} " if 'tail_len_s' in params and params['tail_len_s'] is not None else "")
        + f"attack_id={aid}"
    )
    eval_label = 'spoof' if it.label == 'spoof' else 'bonafide'
    eval_line = f"{it.speaker} {out.stem} - {aid} {eval_label}"
    return line, eval_line


NEURAL_CODECS = [
    # name, param
    ('encodec', {'type': 'choice', 'name': 'bw', 'values': [1.5, 3, 6, 12, 24]}),
    ('dac', {'type': 'choice', 'name': 'model_bitrate', 'values': ['8kbps']}),
]


def sample_trad_params(rng, codec_name):
    if codec_name == 'aac':
        kbps = rng.randint(*AAC_KBPS_RANGE)
        return {'kbps': kbps}, f'aac@{kbps}k'
    if codec_name == 'opus':
        kbps = rng.randint(*OPUS_KBPS_RANGE)
        return {'kbps': kbps}, f'opus@{kbps}k'
    if codec_name == 'mp3':
        kbps = rng.randint(*MP3_KBPS_RANGE)
        return {'kbps': kbps}, f'mp3@{kbps}k'
    if codec_name == 'vorbis':
        q = rng.randint(*VORBIS_Q_RANGE)
        return {'q': q}, f'vorbis@q{q}'
    if codec_name == 'amrwb':
        kbps = round(rng.uniform(*AMRWB_KBPS_RANGE), 2)
        return {'kbps': kbps}, f'amrwb@{kbps}k'
    if codec_name == 'speex':
        kbps = round(rng.uniform(*SPEEX_KBPS_RANGE), 2)
        return {'kbps': kbps}, f'speex@{kbps}k'
    return {}, codec_name


def sample_neural_params(rng, param):
    if not param:
        return {}, None
    ptype = param.get('type')
    name = param.get('name', 'param')
    if ptype == 'choice':
        val = rng.choice(param.get('values', []))
        return {name: val}, f'{name}={val}'
    if ptype == 'int':
        val = rng.randint(param.get('min'), param.get('max'))
        return {name: val}, f'{name}={val}'
    if ptype == 'float':
        val = round(rng.uniform(param.get('min'), param.get('max')), 2)
        return {name: val}, f'{name}={val}'
    if ptype == 'fixed':
        val = param.get('value')
        return {name: val}, f'{name}={val}'
    return {}, None


def apply_encodec(in_flac: Path, out_flac: Path, tmp_dir: Path, bw):
    tmp_wav = tmp_dir / f'{out_flac.stem}.encodec.wav'
    cmd = [
        str(ENCODEC_PY), '-m', 'encodec',
        '-b', str(bw), '-f',
        str(in_flac), str(tmp_wav),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\n{proc.stderr}")
    ffmpeg_run(['ffmpeg', '-y', '-i', str(tmp_wav), '-ar', '16000', '-ac', '1', str(out_flac)])
    tmp_wav.unlink(missing_ok=True)


def apply_dac(in_flac: Path, out_flac: Path, tmp_dir: Path, model_bitrate: str):
    encode_dir = tmp_dir / f'dac_codes_{out_flac.stem}'
    decode_dir = tmp_dir / f'dac_decode_{out_flac.stem}'
    encode_dir.mkdir(parents=True, exist_ok=True)
    decode_dir.mkdir(parents=True, exist_ok=True)
    # Use win_duration to avoid length mismatch in decode
    for win_duration in ('1.0', '0.5'):
        cmd_enc = [
            str(DAC_PY), '-m', 'dac', 'encode', str(in_flac),
            '--output', str(encode_dir),
            '--model_type', '16khz',
            '--model_bitrate', model_bitrate,
            '--win_duration', win_duration,
        ]
        cmd_dec = [
            str(DAC_PY), '-m', 'dac', 'decode', str(encode_dir),
            '--output', str(decode_dir),
            '--model_type', '16khz',
            '--model_bitrate', model_bitrate,
            '--win_duration', win_duration,
        ]
        try:
            proc = subprocess.run(cmd_enc, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            if proc.returncode != 0:
                raise RuntimeError(f"Command failed: {' '.join(cmd_enc)}\n{proc.stderr}")
            proc = subprocess.run(cmd_dec, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
            if proc.returncode != 0:
                raise RuntimeError(f"Command failed: {' '.join(cmd_dec)}\n{proc.stderr}")
            break
        except RuntimeError:
            # clean partial outputs and retry with shorter window
            shutil.rmtree(encode_dir, ignore_errors=True)
            shutil.rmtree(decode_dir, ignore_errors=True)
            encode_dir.mkdir(parents=True, exist_ok=True)
            decode_dir.mkdir(parents=True, exist_ok=True)
    else:
        raise RuntimeError('DAC encode/decode failed for all win_duration settings')
    # expected output wav has same stem
    out_wav = decode_dir / f'{in_flac.stem}.wav'
    if not out_wav.exists():
        # fallback: first wav in decode_dir
        wavs = list(decode_dir.glob('*.wav'))
        if not wavs:
            raise RuntimeError('DAC decode produced no wav output')
        out_wav = wavs[0]
    ffmpeg_run(['ffmpeg', '-y', '-i', str(out_wav), '-ar', '16000', '-ac', '1', str(out_flac)])
    shutil.rmtree(encode_dir, ignore_errors=True)
    shutil.rmtree(decode_dir, ignore_errors=True)


def split_counts_ratio(total, ratios):
    # ratios: dict name->float (sum=1.0)
    counts = {k: int(total * v) for k, v in ratios.items()}
    used = sum(counts.values())
    # distribute remainder by largest fractional part
    remainders = sorted(
        ((total * ratios[k] - counts[k], k) for k in ratios),
        reverse=True
    )
    i = 0
    while used < total:
        _, k = remainders[i % len(remainders)]
        counts[k] += 1
        used += 1
        i += 1
    return counts


def list_but_rirs(but_dir: Path):
    if not but_dir.exists():
        raise RuntimeError(f'BUT RIR dir not found: {but_dir}')
    but_rirs = sorted([
        p for p in but_dir.rglob('*.wav')
        if '/RIR/' in str(p) and 'IR_sweep' in p.name
    ])
    if not but_rirs:
        raise RuntimeError(f'No RIR wav files found under: {but_dir}')
    return but_rirs


def build_codec_pool():
    codec_pool = []
    encoder_req = {
        'aac': 'aac',
        'opus': 'libopus',
        'mp3': 'libmp3lame',
        'vorbis': 'libvorbis',
        'amrwb': 'libvo_amrwbenc',
        'speex': 'libspeex',
    }
    for name, args_or_cmd, note in TRAD_CODECS:
        enc = encoder_req.get(name)
        if enc and not ffmpeg_has_encoder(enc):
            print(f'[warn] ffmpeg missing encoder {enc}; skipping codec {name}')
            continue
        codec_pool.append({'kind': 'trad', 'name': name, 'args': args_or_cmd, 'note': note})
    for name, param in NEURAL_CODECS:
        codec_pool.append({'kind': 'neural', 'name': name, 'param': param})
    if not codec_pool:
        raise RuntimeError('No codec available. Check ffmpeg encoders and neural codec setup.')
    return codec_pool


def build_variant_plan(items, seed: int, codec_pool, but_rirs):
    rng = random.Random(seed)
    targets = [it for it in items if it.algo in STRONG_ATTACK_ID or it.label == 'bonafide']
    by_algo = {}
    for it in targets:
        by_algo.setdefault(it.algo, []).append(it)

    algo_codec_pool = {}
    for algo, lst in by_algo.items():
        total = len(lst)
        per = [total // len(codec_pool)] * len(codec_pool)
        for i in range(total % len(codec_pool)):
            per[i] += 1
        pool = []
        for entry, k in zip(codec_pool, per):
            pool += [entry] * k
        rng.shuffle(pool)
        algo_codec_pool[algo] = pool

    rir_source_pool = {}
    rir_bucket_pool = {}
    for algo, lst in by_algo.items():
        total = len(lst)
        measured = int(round(total * MEASURED_RATIO))
        measured = min(max(measured, 0), total)
        sim = total - measured
        pool = ['measured'] * measured + ['sim'] * sim
        rng.shuffle(pool)
        rir_source_pool[algo] = pool
        if measured > 0:
            counts = split_counts_ratio(measured, {'A': 0.3, 'B': 0.3, 'C': 0.4})
            buckets = []
            for k, v in counts.items():
                buckets += [k] * v
            rng.shuffle(buckets)
            rir_bucket_pool[algo] = buckets

    plan_rows = []
    for it in targets:
        codec = algo_codec_pool[it.algo].pop()
        name = codec['name']
        note = name
        codec_args = None
        neural_params = {}

        rir_src = rir_source_pool[it.algo].pop()
        if rir_src == 'measured':
            bucket = rir_bucket_pool[it.algo].pop()
            # A/B/C now controls only wet alpha. Every bucket samples from the
            # full measured room pool so room effects can be analyzed separately.
            rir_path_obj = rng.choice(but_rirs)
            rir_path = str(rir_path_obj)
            rir_bucket = bucket
            rir_room = measured_room_from_path(rir_path_obj)
            rir_room_cond = measured_condition_from_path(rir_path_obj)
        else:
            rir_path = None
            rir_bucket = None
            rir_room = None
            rir_room_cond = None

        if codec['kind'] == 'trad':
            p, note_s = sample_trad_params(rng, name)
            codec_args = [a.format(**p) for a in codec['args']]
            note = note_s
        else:
            p, note_s = sample_neural_params(rng, codec['param'])
            neural_params = p
            if note_s:
                note = f'{note} {note_s}'.strip()

        aid = STRONG_ATTACK_ID[it.algo] if it.label == 'spoof' else '-'
        plan_rows.append({
            'speaker': it.speaker,
            'src_fname': it.fname,
            'out_fname': f'{it.fname}_CR',
            'label': it.label,
            'algo': it.algo,
            'attack_id': aid,
            'codec_kind': codec['kind'],
            'codec_name': name,
            'codec_note': note,
            'codec_args': codec_args,
            'neural_params': neural_params,
            'rir_src': rir_src,
            'rir_path': rir_path,
            'rir_bucket': rir_bucket,
            'rir_room': rir_room,
            'rir_room_cond': rir_room_cond,
            'seed': rng.randint(0, 10**9),
        })
    return plan_rows


def write_plan(path: Path, plan_rows, seed: int):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        f.write(f'# eval_variants plan seed={seed}\n')
        f.write('# jsonl: one sample per line\n')
        for row in plan_rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')


def read_plan(path: Path):
    rows = []
    for line in path.read_text(encoding='utf-8').splitlines():
        s = line.strip()
        if not s or s.startswith('#'):
            continue
        rows.append(json.loads(s))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--but_rir_dir', type=str, default=str(BUT_RIR_DIR))
    ap.add_argument('--workers', type=int, default=recommend_workers())
    ap.add_argument('--max-pending', type=int, default=0,
                    help='CPU future queue size; 0 means auto based on workers')
    ap.add_argument('--plan-file', type=str, default=str(VARIANT_INFO))
    ap.add_argument('--make-plan', action='store_true')
    ap.add_argument('--plan-only', action='store_true')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    configure_runtime_threads()
    ensure_dirs()

    items = parse_eval_info(EVAL_INFO)
    if EVAL_VARIANTS_INFO.exists():
        existing_eval_lines = set(EVAL_VARIANTS_INFO.read_text(encoding='utf-8').splitlines())
    else:
        existing_eval_lines = set()
    plan_file = Path(args.plan_file)
    if args.make_plan:
        but_dir = Path(args.but_rir_dir)
        but_rirs = list_but_rirs(but_dir)
        codec_pool = build_codec_pool()
        plan_rows = build_variant_plan(items, args.seed, codec_pool, but_rirs)
        write_plan(plan_file, plan_rows, args.seed)
        print(f'[plan] written: {plan_file} ({len(plan_rows)} entries)')
    else:
        if not plan_file.exists():
            raise RuntimeError(
                f'Plan file not found: {plan_file}. '
                'Create it first with --make-plan.'
            )
        plan_rows = read_plan(plan_file)
        print(f'[plan] loaded: {plan_file} ({len(plan_rows)} entries)')

    if args.plan_only or args.dry_run:
        print('DONE (plan only)')
        return

    print(f'[stage] starting generation: total plan rows={len(plan_rows)}')

    if not SIM_CACHE_FILE.exists():
        if not HAVE_RIR:
            raise RuntimeError('Missing RIR deps. Install: pip install rir-generator soundfile scipy')
        n = build_sim_cache(SIM_CACHE_FILE, args.seed)
        print(f'[cache] created sim RIR cache: {SIM_CACHE_FILE} ({n} filters)')
    else:
        print(f'[cache] found sim RIR cache: {SIM_CACHE_FILE}')
    sim_cache_path = str(SIM_CACHE_FILE)

    tmp_dir = KDFC_DIR / 'eval_both' / '_tmp_strong_variants'
    tmp_dir.mkdir(parents=True, exist_ok=True)

    eval_append_lines = []
    ef = EVAL_VARIANTS_INFO.open('a', encoding='utf-8')

    # schedule jobs
    cpu_jobs = []
    gpu_jobs = []
    for row in plan_rows:
        it = Item(row['speaker'], row['src_fname'], row['label'], row['algo'])
        src = EVAL_FLAC_DIR / f"{row['src_fname']}.flac"
        out = VARIANT_DIR / f"{row['out_fname']}.flac"
        aid = row['attack_id']
        note = row['codec_note']
        if out.exists():
            continue
        if not src.exists():
            print(f'[warn] missing source: {src}')
            continue

        if row['codec_kind'] == 'trad':
            cpu_jobs.append({
                'item': it,
                'src': str(src),
                'out': str(out),
                'tmp_dir': str(tmp_dir),
                'seed': int(row['seed']),
                'codec_name': row['codec_name'],
                'codec_args': row['codec_args'],
                'note': note,
                'rir_src': row['rir_src'],
                'rir_path': row['rir_path'],
                'rir_bucket': row['rir_bucket'],
                'attack_id': aid,
            })
        else:
            gpu_jobs.append({
                'item': it,
                'src': src,
                'out': out,
                'codec_name': row['codec_name'],
                'neural_params': row['neural_params'],
                'note': note,
                'rir_src': row['rir_src'],
                'rir_path': row['rir_path'],
                'rir_bucket': row['rir_bucket'],
                'attack_id': aid,
                'seed': int(row['seed']),
            })

    # run CPU jobs in parallel
    if cpu_jobs:
        print(f'[stage] CPU jobs: {len(cpu_jobs)}')
        print(f'[cfg] workers={args.workers}, max_pending={args.max_pending if args.max_pending > 0 else "auto"}')
        cpu_done = 0
        cpu_failed = 0
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(sim_cache_path,)) as ex:
            pending = set()
            submit_idx = 0
            if args.max_pending > 0:
                max_pending = args.max_pending
            else:
                # enough queueing to keep workers busy without large memory spikes
                max_pending = min(max(args.workers * 12, 256), 4096)
            while submit_idx < len(cpu_jobs) or pending:
                while submit_idx < len(cpu_jobs) and len(pending) < max_pending:
                    pending.add(ex.submit(_process_cpu_job, cpu_jobs[submit_idx]))
                    submit_idx += 1
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for fut in done:
                    try:
                        _, eval_line = fut.result()
                        if eval_line not in existing_eval_lines:
                            eval_append_lines.append(eval_line)
                            existing_eval_lines.add(eval_line)
                            ef.write(eval_line + '\n')
                            ef.flush()
                    except Exception as e:
                        cpu_failed += 1
                        if cpu_failed <= 10:
                            print(f'[warn][cpu] job failed: {e}')
                    finally:
                        cpu_done += 1
                        if cpu_done % 500 == 0 or cpu_done == len(cpu_jobs):
                            print(
                                f'[progress][cpu] {cpu_done}/{len(cpu_jobs)} '
                                f'({cpu_done / len(cpu_jobs) * 100:.2f}%), failed={cpu_failed}'
                            )
        print(f'[stage] CPU done: total={cpu_done}, failed={cpu_failed}')

    encodec_w = None
    dac_w = None
    try:
        if gpu_jobs:
            print(f'[stage] GPU jobs (sequential workers): {len(gpu_jobs)}')
            if not ENCODEC_WORKER.exists() or not DAC_WORKER.exists():
                raise RuntimeError(
                    'Codec worker script missing. Expected: '
                    f'{ENCODEC_WORKER} and {DAC_WORKER}'
                )
            codec_python = CODEC_PY
            if not codec_python.exists():
                raise RuntimeError(
                    f'codec python not found: {codec_python}. '
                    'Run this script from an environment with encodec/dac installed.'
                )
            encodec_w = CodecWorker(codec_python, ENCODEC_WORKER)
            dac_w = CodecWorker(codec_python, DAC_WORKER)

            sim_h_list = None
            sim_params_list = None
            gpu_failed = 0
            for idx, job in enumerate(gpu_jobs, 1):
                it = job['item']
                src = job['src']
                out = job['out']
                name = job['codec_name']
                note = job['note']
                rir_src = job['rir_src']
                rir_path_str = job['rir_path']
                rir_bucket = job['rir_bucket']
                aid = job['attack_id']
                rng = random.Random(job['seed'])
                tmp_flac = tmp_dir / f'{out.stem}.codec.flac'

                try:
                    if name == 'encodec':
                        bw = job['neural_params'].get('bw', 6)
                        try:
                            encodec_w.run({"in": str(src), "out": str(tmp_flac), "bw": bw})
                        except Exception as e:
                            # Fallback to CLI path for rare bitstream decode failures.
                            if 'stream ended sooner than expected' in str(e).lower():
                                print(f'[warn][gpu] encodec worker failed, fallback cli ({out.stem})')
                                apply_encodec(src, tmp_flac, tmp_dir, bw)
                            else:
                                raise
                    elif name == 'dac':
                        model_bitrate = job['neural_params'].get('model_bitrate', '8kbps')
                        try:
                            dac_w.run({"in": str(src), "out": str(tmp_flac), "model_bitrate": model_bitrate})
                        except Exception as e:
                            # Fallback to CLI path for robustness on corner cases.
                            print(f'[warn][gpu] dac worker failed, fallback cli ({out.stem}): {e}')
                            apply_dac(src, tmp_flac, tmp_dir, model_bitrate)
                    else:
                        raise RuntimeError(f'Unknown neural codec: {name}')

                    if rir_src == 'measured':
                        params = apply_rir_measured(tmp_flac, out, rng, Path(rir_path_str), rir_bucket)
                        rir_note = f"measured:{Path(rir_path_str).name} bucket={rir_bucket} cond={params.get('cond')}"
                    else:
                        if sim_h_list is None:
                            sim_h_list, sim_params_list = load_sim_cache(SIM_CACHE_FILE)
                        params = apply_rir_sim_cached(tmp_flac, out, rng, sim_h_list, sim_params_list)
                        rir_note = "sim"
                    tmp_flac.unlink(missing_ok=True)

                    line = (
                        f"{it.speaker} {out.stem} codec_rir {note} "
                        f"rir={rir_note} "
                        + (f"alpha={params['alpha']:.3f} " if 'alpha' in params and params['alpha'] is not None else "")
                        + (f"rt60={params['rt60']:.3f} " if 'rt60' in params and params['rt60'] is not None else "")
                        + (f"L={params['L'][0]:.2f},{params['L'][1]:.2f},{params['L'][2]:.2f} " if 'L' in params and params['L'] is not None else "")
                        + (f"r={params['r'][0]:.2f},{params['r'][1]:.2f},{params['r'][2]:.2f} " if 'r' in params and params['r'] is not None else "")
                        + (f"s={params['s'][0]:.2f},{params['s'][1]:.2f},{params['s'][2]:.2f} " if 's' in params and params['s'] is not None else "")
                        + (f"pre_delay_ms={params['pre_delay_ms']:.2f} " if 'pre_delay_ms' in params and params['pre_delay_ms'] is not None else "")
                        + (f"tail_len_s={params['tail_len_s']:.2f} " if 'tail_len_s' in params and params['tail_len_s'] is not None else "")
                        + f"attack_id={aid}"
                    )
                    eval_label = 'spoof' if it.label == 'spoof' else 'bonafide'
                    eval_line = f"{it.speaker} {out.stem} - {aid} {eval_label}"
                    if eval_line not in existing_eval_lines:
                        eval_append_lines.append(eval_line)
                        existing_eval_lines.add(eval_line)
                        ef.write(eval_line + '\n')
                        ef.flush()
                except Exception as e:
                    gpu_failed += 1
                    if gpu_failed <= 10:
                        print(f'[warn][gpu] job failed ({out.stem}): {e}')
                finally:
                    if idx % 200 == 0 or idx == len(gpu_jobs):
                        print(
                            f'[progress][gpu] {idx}/{len(gpu_jobs)} '
                            f'({idx / len(gpu_jobs) * 100:.2f}%), failed={gpu_failed}'
                        )
            print(f'[stage] GPU done: total={len(gpu_jobs)}, failed={gpu_failed}')
    finally:
        if encodec_w is not None:
            encodec_w.close()
        if dac_w is not None:
            dac_w.close()
        ef.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)

    print(f'DONE: appended {len(eval_append_lines)} lines to {EVAL_VARIANTS_INFO}')


if __name__ == '__main__':
    main()
