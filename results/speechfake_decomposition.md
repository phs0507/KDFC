# SpeechFake-KO cross-dataset evaluation with class substitution (pooled EER %)

CV = Common Voice bona fide speech, SF = SpeechFake-KO spoofs. Each EER column pairs a different bona fide
and spoof set. The last column is a rejection rate (FRR) at each model's KDFC Clean EER threshold, not an EER.

| Train | KDFC Clean (pooled) | SpeechFake-KO (CV bona fide vs. SF spoof) | KDFC bona fide vs. SF spoof | CV bona fide vs. KDFC spoof | CV bona fide rejected at KDFC EER threshold (%) |
|---|---:|---:|---:|---:|---:|
| KDFC only | 7.99 | 25.57 | 1.69 | 40.47 | 89.1 |
| 19LA only | 31.26 | 70.09 | 31.49 | 68.87 | 89.3 |
| ASV5 only | 30.81 | 31.24 | 20.02 | 41.53 | 61.7 |
| MLAAD (M0) | 20.36 | 54.77 | 12.56 | 67.56 | 94.9 |
| M+M | 19.41 | 45.20 | 12.64 | 58.40 | 89.6 |
| M+K | 14.69 | 52.69 | 9.78 | 62.42 | 93.8 |
| M+M aug | 20.10 | 42.99 | 12.46 | 55.68 | 86.8 |
| M+K aug | 16.34 | 41.43 | 11.03 | 51.84 | 85.5 |
