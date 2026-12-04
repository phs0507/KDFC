#!/usr/bin/env python3
"""Leading-silence-only GBDT and kNN detectors on the features cached by analysis/silence_only_fcnn.py.

Same feature (librosa trim, top_db=40) for KDFC and 19LA; the FCNN numbers are those of silence_only_fcnn.py.
"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
sys.path.insert(0, str(Path(__file__).parent))
from common import OUT, SILENCE_ONLY, eer, require
F = SILENCE_ONLY / "features"
require([F / f"{ds}_{sp}_leading_silence.csv" for ds in ("KDFC", "19LA") for sp in ("train", "eval")])
res = {}
for ds in ("KDFC", "19LA"):
    tr = pd.read_csv(F / f"{ds}_train_leading_silence.csv"); ev = pd.read_csv(F / f"{ds}_eval_leading_silence.csv")
    X, y, Xe, ye = tr[["leading_silence_sec"]].values, tr.label.values, ev[["leading_silence_sec"]].values, ev.label.values
    r = {}
    for name, clf in (("GBDT", HistGradientBoostingClassifier(max_iter=300, class_weight="balanced", random_state=0)),
                      ("kNN-50", KNeighborsClassifier(50))):
        s = clf.fit(X, y).predict_proba(Xe)[:, 1]
        r[name] = eer(s[ye == 1], s[ye == 0])
    r["bona_median_s"] = float(np.median(ev.leading_silence_sec[ye == 1])); r["spoof_median_s"] = float(np.median(ev.leading_silence_sec[ye == 0]))
    r["bona_iqr_s"] = [float(x) for x in np.percentile(ev.leading_silence_sec[ye == 1], [25, 75])]
    res[ds] = r
json.dump(res, open(OUT / "silence_only_gbdt.json", "w"), indent=1)
print(json.dumps(res, indent=1))
