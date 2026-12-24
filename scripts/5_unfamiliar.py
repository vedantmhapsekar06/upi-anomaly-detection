"""What happens with kinds of anomaly the model was never trained on?

Retrains LightGBM with one kind removed at a time, then compares everything at
the same budget: 0.5% of normal payments wrongly flagged.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from upi import model as M
from upi.plots import AQUA, BLUE, ORANGE, plt, save
from upi.simulate import MAIN_TYPES, NOVEL_TYPES

mode = "full"
parts = M.split(M.load("main", mode))
train = pd.concat([parts["train"], M.load("extra", mode)])
test, nov = pd.concat([parts["test_seen"], parts["test_unseen"]]), M.load("novel", mode)
booster, _ = M.load_model(mode)
surprise = M.Surprise.load(mode)
leaves = json.loads((ROOT / f"reports/tuning_{mode}.json").read_text())["leaves"]


def predict(b, d):
    return b.predict(d[b.feature_name()])


def caught(score, d, kind):
    limit = np.quantile(score[(d.label == 0).to_numpy()], 0.995)
    return float((score[(d.anomaly_type == kind).to_numpy()] > limit).mean())


res = {}
known, sur, rul = predict(booster, test), surprise.score(test), M.rules(test)


def without(kind):
    tr, tu = (p[p.anomaly_type != kind] for p in (train, parts["tune"]))
    return M.train_lgbm(tr, tu, M.ALL[mode], leaves=leaves, threads=4)


for t, b in zip(MAIN_TYPES, Parallel(n_jobs=2, prefer="threads")(delayed(without)(t) for t in MAIN_TYPES)):
    res[t] = {"trained_with_it": caught(known, test, t), "never_shown_it": caught(predict(b, test), test, t),
              "surprise": caught(sur, test, t), "rules": caught(rul, test, t)}
known, sur, rul = predict(booster, nov), surprise.score(nov), M.rules(nov)
for t in NOVEL_TYPES:
    res[t] = {"never_shown_it": caught(known, nov, t), "surprise": caught(sur, nov, t), "rules": caught(rul, nov, t)}
(ROOT / "reports/unfamiliar.json").write_text(json.dumps(res, indent=2))
print(pd.DataFrame(res).T.round(3).to_string())

fig, ax = plt.subplots(figsize=(8.5, 3.9))
x = np.arange(len(res))
for off, key, c, label in ((-0.27, "trained_with_it", BLUE, "LightGBM, trained on this kind"),
                           (0, "never_shown_it", ORANGE, "LightGBM, never shown this kind"),
                           (0.27, "surprise", AQUA, "Surprise score (no labels)")):
    v = [r.get(key, np.nan) * 100 for r in res.values()]
    bars = ax.bar(x + off, v, 0.25, color=c, label=label)
    ax.bar_label(bars, ["" if np.isnan(i) else f"{i:.0f}" for i in v], color="#666666", fontsize=8)
ax.set_xticks(x, [k.replace("_", " ").capitalize() for k in res])
ax.set(title="Payments caught when 0.5% of normal payments are wrongly flagged", ylabel="% caught", ylim=(0, 100))
ax.legend(loc="upper right")
save(fig, "eval_unfamiliar")
