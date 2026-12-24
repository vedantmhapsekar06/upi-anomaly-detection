"""Score the untouched test period, unseen users, a shifted population and novel attacks.

Usage: python scripts/4_evaluate.py full|date_only
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from upi import model as M
from upi.plots import AQUA, BLUE, ORANGE, plt, save
from upi.simulate import MAIN_TYPES

mode = sys.argv[1]
parts = M.split(M.load("main", mode))
test = pd.concat([parts["test_seen"], parts["test_unseen"]])
sets = {"test": test, "test_seen_users": parts["test_seen"], "test_unseen_users": parts["test_unseen"],
        "shifted_population": M.load("shifted", mode), "novel_attacks": M.load("novel", mode)}
booster, thresholds = M.load_model(mode)
forest = M.Forest(mode).fit(parts["train"])
surprise = M.Surprise.load(mode)
live = lgb.Booster(model_str=(ROOT / f"data/live_{mode}.txt").read_text())  # blind to later payments
METHODS = {"zscore": M.zscore, "rules": M.rules, "isolation_forest": forest.score, "surprise": surprise.score,
           "lightgbm_live": lambda d: live.predict(d[live.feature_name()]),
           "lightgbm": lambda d: booster.predict(d[booster.feature_name()])}
cut = {n: M.pick_thresholds(parts["thresh"].label, f(parts["thresh"]))["balanced"] for n, f in METHODS.items()}
cut["lightgbm"] = thresholds["balanced"]


def at(y, flag):
    tp = int((flag & (y == 1)).sum())
    p, r = tp / max(flag.sum(), 1), tp / y.sum()
    return dict(precision=p, recall=r, f1=2 * p * r / max(p + r, 1e-12))


def episode_recall(d, flag):
    bad = d.label == 1
    hit = pd.Series(flag[bad.to_numpy()]).groupby([d.user[bad].to_numpy(), d.episode[bad].to_numpy()]).max()
    return float(hit.mean())


res = {"mode": mode, "sets": {}}
scores = {}
for sname, d in sets.items():
    y = d.label.to_numpy()
    res["sets"][sname] = {"payments": len(d), "anomaly_rate": y.mean(), "methods": {}}
    for m, f in METHODS.items():
        s = scores[sname, m] = np.asarray(f(d))
        flag = np.logical_or(*surprise.flags(d)) if m == "surprise" else s >= cut[m]
        res["sets"][sname]["methods"][m] = dict(
            pr_auc=average_precision_score(y, s), roc_auc=roc_auc_score(y, s), **at(y, flag),
            episode_recall=episode_recall(d, flag))
    # what the app does: flag if either layer fires
    either = (scores[sname, "lightgbm"] >= cut["lightgbm"]) | np.logical_or(*surprise.flags(d))
    res["sets"][sname]["methods"]["app_both_layers"] = dict(
        **at(y, either), episode_recall=episode_recall(d, either),
        alerts_per_user_month=either.sum() / (d.user.nunique() * (d.day.max() - d.day.min() + 1) / 30))

# --- the final model in detail, on the test period
s, y = scores["test", "lightgbm"], test.label.to_numpy()
months = test.user.nunique() * (test.day.max() - test.day.min() + 1) / 30
res["sensitivity"] = {}
for name, t in thresholds.items():
    flag = s >= t
    res["sensitivity"][name] = dict(threshold=t, **at(y, flag), episode_recall=episode_recall(test, flag),
                                    alerts_per_user_month=flag.sum() / months)
# the same two settings as the app runs them, with both layers on
res["app_sensitivity"] = {}
for name, t in thresholds.items():
    flag = (s >= t) | np.logical_or(*surprise.flags(test, name))
    res["app_sensitivity"][name] = dict(
        **at(y, flag), episode_recall=episode_recall(test, flag), alerts_per_user_month=flag.sum() / months,
        alerts=int(flag.sum()), true_alerts=int((flag & (y == 1)).sum()), anomalies=int(y.sum()),
        false_alarm_rate=float(flag[y == 0].mean()),
        by_type={k: episode_recall(test[test.anomaly_type == k], flag[test.anomaly_type == k]) for k in MAIN_TYPES})
flag = s >= thresholds["balanced"]
res["by_type"] = {t: dict(payment_recall=float(flag[test.anomaly_type == t].mean()),
                          episode_recall=episode_recall(test[test.anomaly_type == t], flag[test.anomaly_type == t]))
                  for t in MAIN_TYPES}
nov = sets["novel_attacks"]
two = {"lightgbm": scores["novel_attacks", "lightgbm"] >= cut["lightgbm"],
       "surprise": np.logical_or(*surprise.flags(nov))}
two["app_both_layers"] = two["lightgbm"] | two["surprise"]
res["novel_episode_recall"] = {t: {n: episode_recall(nov[nov.anomaly_type == t], f[nov.anomaly_type == t])
                                   for n, f in two.items()} for t in nov.anomaly_type.unique() if t}
res["false_alarm_rate_by_kind"] = {k: float(flag[test.kind == k].mean()) for k in test.kind.unique() if k != "injected"}

rng = np.random.default_rng(0)
codes = pd.factorize(test.user)[0]
boot = []
for _ in range(200):  # resample whole users, since payments of one user are not independent
    w = np.bincount(rng.integers(0, codes.max() + 1, codes.max() + 1), minlength=codes.max() + 1)[codes]
    boot.append(average_precision_score(y, s, sample_weight=w))
res["pr_auc_ci95"] = np.quantile(boot, [0.025, 0.975]).tolist()


contrib = booster.predict(test[booster.feature_name()].sample(20000, random_state=0), pred_contrib=True)[:, :-1]
imp = pd.Series(np.abs(contrib).mean(0), booster.feature_name()).sort_values()
res["mean_abs_shap"] = imp.iloc[::-1].round(4).to_dict()
(ROOT / f"reports/eval_{mode}.json").write_text(json.dumps(res, indent=2))

if mode == "full":
    fig, ax = plt.subplots(figsize=(6.4, 4))
    label = {"lightgbm": "LightGBM, whole statement", "lightgbm_live": "LightGBM, past payments only", "rules": "Rules"}
    for m, c in (("lightgbm", BLUE), ("lightgbm_live", ORANGE), ("rules", AQUA)):
        p, r, _ = precision_recall_curve(y, scores["test", m])
        keep = r > 0.01
        ax.plot(r[keep], p[keep], lw=2, color=c, label=f"{label[m]} ({average_precision_score(y, scores['test', m]):.2f})")
    b = res["sensitivity"]["balanced"]
    ax.plot(b["recall"], b["precision"], "o", ms=8, color=BLUE, mec="white", mew=2)
    ax.annotate("default setting", (b["recall"], b["precision"]), xytext=(8, 6), textcoords="offset points", color="#666666")
    ax.set(title="Precision vs recall, test period", xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(title="PR-AUC in brackets", loc="upper center", bbox_to_anchor=(0.45, -0.14), ncol=3, fontsize=8)
    save(fig, "eval_pr_curve")

    fig, ax = plt.subplots(figsize=(6.4, 7.5))
    ax.barh(imp.index, imp, height=0.6, color=BLUE)
    ax.set(title="What drives the model's score", xlabel="Mean |SHAP value| (log-odds)")
    save(fig, "shap_importance")

for sname, v in res["sets"].items():
    print(f"\n{sname}  n={v['payments']:,} rate={v['anomaly_rate']:.2%}")
    print(pd.DataFrame(v["methods"]).T.round(3).to_string())
for k in ("sensitivity", "app_sensitivity", "by_type", "novel_episode_recall"):
    print(f"\n{k}\n", pd.DataFrame(res[k]).T.round(3).to_string())
print({k: round(v, 4) for k, v in res["false_alarm_rate_by_kind"].items()}, "CI", res["pr_auc_ci95"])
