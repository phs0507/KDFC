# UTMOSv2 on the KDFC Clean evaluation set (stratified sample)

UTMOSv2 is trained on English/Japanese ratings; values on Korean speech are a relative measure only.

| Class | Group | n | Mean UTMOS | Median [IQR] |
|---|---:|---:|---:|---:|
| Bona fide | – | 300 | 2.99 | 3.04 [2.77, 3.23] |
| GPT-SoVITS | K | 300 | 2.59 | 2.57 [2.34, 2.88] |
| XTTS | K | 300 | 2.51 | 2.50 [2.27, 2.78] |
| Zonos | K | 300 | 2.82 | 2.85 [2.57, 3.08] |
| Fish-Speech | K | 300 | 3.02 | 3.04 [2.82, 3.22] |
| RVC | K | 300 | 2.90 | 2.93 [2.68, 3.14] |
| SeedVC | K | 300 | 2.90 | 2.92 [2.69, 3.12] |
| OpenVoice | U | 300 | 2.80 | 2.79 [2.59, 3.02] |
| Chatterbox | U | 300 | 2.96 | 2.98 [2.77, 3.19] |
| CosyVoice | U | 300 | 2.95 | 3.01 [2.75, 3.22] |
| FreeVC | U | 300 | 2.68 | 2.70 [2.47, 2.89] |
| Diff-HierVC | U | 300 | 2.88 | 2.91 [2.68, 3.11] |
| Tacotron2 | U | 300 | 2.45 | 2.45 [2.12, 2.75] |
| SuperTonic | U | 300 | 3.12 | 3.13 [2.93, 3.33] |
| ElevenLabs | U | 300 | 2.79 | 2.83 [2.60, 3.02] |
| Typecast | U | 300 | 2.93 | 2.94 [2.72, 3.15] |

Spearman ρ between generator mean MOS and Clean EER averaged over the four Table 4 detectors: 0.14 (p = 0.63, 15 generators).
