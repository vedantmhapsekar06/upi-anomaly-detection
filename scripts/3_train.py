"""Pick settings on the tune window, set thresholds on the next one. Never opens the test period.

Usage: python scripts/3_train.py full|date_only
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd
from sklearn.metrics import average_precision_score as ap

from upi import model as M
from upi.features import FEATURES

mode = sys.argv[1]
parts = M.split(M.load("main", mode))
own, tune, thresh = parts["train"], parts["tune"], parts["thresh"]
train = pd.concat([own, M.load("extra", mode)])  # different users, training days only
print(mode, {k: (len(v), int(v.label.sum())) for k, v in (("train", train), ("tune", tune), ("thresh", thresh))})

surprise = M.Surprise().fit(own)  # second layer; ignores labels
surprise.save(mode)
log = {"zscore": ap(tune.label, M.zscore(tune)), "rules": ap(tune.label, M.rules(tune)),
       "surprise": ap(tune.label, surprise.score(tune))}

# same data, but blind to later payments: shows what reading the whole statement adds
live = M.train_lgbm(train, tune, FEATURES[mode])
live.save_model(ROOT / f"data/live_{mode}.txt", num_iteration=live.best_iteration)
log["lightgbm, past payments only"] = ap(tune.label, live.predict(tune[live.feature_name()]))

best = None
for leaves in (31, 63):
    b = M.train_lgbm(train, tune, M.ALL[mode], leaves=leaves)
    log[f"lightgbm, whole statement, {leaves} leaves"] = s = ap(tune.label, b.predict(tune[b.feature_name()]))
    if best is None or s > best[0]:
        best = (s, b, leaves)
for k, v in log.items():
    print(f"  tune PR-AUC {v:.4f}  {k}")
_, booster, leaves = best
thresholds = M.pick_thresholds(thresh.label, booster.predict(thresh[booster.feature_name()]))
M.save(booster, thresholds, mode)
(ROOT / f"reports/tuning_{mode}.json").write_text(json.dumps(
    {"tune_pr_auc": log, "leaves": leaves, "trees": booster.best_iteration, "thresholds": thresholds}, indent=2))
print("chosen", leaves, "leaves,", booster.best_iteration, "trees", thresholds)
