# KDFC-trained SSL-AASIST with channel augmentation (common trials, attack-macro EER %)

Frozen SSL-AASIST trained on KDFC with codec/RIR augmentation of both classes (Table 5 setup, 100 epochs, one seed).

| Train | Clean K | Clean U | Codec K | Codec U | RIR K | RIR U | Both K | Both U |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| KDFC (no augmentation, Table 5 run) | 2.71 | 10.13 | 6.57 | 15.91 | 30.35 | 35.60 | 34.27 | 38.38 |
| KDFC + codec/RIR augmentation | 2.37 | 11.51 | 4.24 | 15.43 | 22.25 | 33.05 | 22.70 | 33.25 |
