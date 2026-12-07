#!/usr/bin/env python3
import json
import sys

import torch
import torchaudio
from encodec import EncodecModel
from encodec.compress import compress, decompress
from encodec.utils import convert_audio, save_audio


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = EncodecModel.encodec_model_24khz().to(device)
    model.eval()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            in_path = req['in']
            out_path = req['out']
            bw = float(req.get('bw', 6.0))

            model.set_target_bandwidth(bw)
            wav, sr = torchaudio.load(in_path)
            wav = convert_audio(wav, sr, model.sample_rate, model.channels)
            wav = wav.to(device)
            packed = compress(model, wav)
            out_wav, out_sr = decompress(packed, device=device)
            save_audio(out_wav.cpu(), out_path, out_sr, rescale=False)

            print(json.dumps({'ok': True}), flush=True)
        except Exception as e:
            print(json.dumps({'ok': False, 'error': str(e)}), flush=True)


if __name__ == '__main__':
    main()
