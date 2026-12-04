# KDFC-trained SSL-AASIST with standard channel augmentation (common cohort, attack-macro EER %)

Frozen SSL-AASIST trained on KDFC with codec/RIR augmentation of both classes in training (Table 5 setup, 100 epochs, one seed).

| Train | Clean K | Clean U | Codec K | Codec U | RIR K | RIR U | Both K | Both U |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| KDFC (no aug, Table 5 run) | 2.71 | 10.13 | 6.57 | 15.91 | 30.35 | 35.60 | 34.27 | 38.38 |
| KDFC + codec/RIR aug | 2.37 | 11.51 | 4.24 | 15.43 | 22.25 | 33.05 | 22.70 | 33.25 |
