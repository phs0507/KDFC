#!/usr/bin/env python3
import json
import sys

import torch
from dac.utils import load_model


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model_bitrate_loaded = '8kbps'
    model = load_model(model_type='16khz', model_bitrate=model_bitrate_loaded, tag='latest')
    model.to(device)
    model.eval()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            in_path = req['in']
            out_path = req['out']
            model_bitrate = req.get('model_bitrate', '8kbps')
            win_duration = float(req.get('win_duration', 1.0))

            if model_bitrate != model_bitrate_loaded:
                model = load_model(model_type='16khz', model_bitrate=model_bitrate, tag='latest')
                model.to(device)
                model.eval()
                model_bitrate_loaded = model_bitrate

            artifact = model.compress(in_path, win_duration=win_duration, verbose=False)
            recons = model.decompress(artifact, verbose=False)
            recons.write(out_path)

            print(json.dumps({'ok': True}), flush=True)
        except Exception as e:
            print(json.dumps({'ok': False, 'error': str(e)}), flush=True)


if __name__ == '__main__':
    main()
