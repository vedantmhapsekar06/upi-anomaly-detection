"""EDA and feature analysis on the TRAINING period only."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from upi import model as M
from upi.features import FEATURES
from upi.plots import BLUE, GREY, ORANGE, plt, save

df = M.split(M.load("main", "full"))["train"]
normal, bad = df[df.label == 0], df[df.label == 1]
NAMES = {"unusual_amount": "Unusual amount", "odd_hour": "Odd hour", "new_payee": "New payee", "burst": "Burst"}

# 1. class balance: counts, including the legitimate look-alikes
counts = pd.concat([normal.kind.value_counts(), bad.anomaly_type.value_counts()])
counts = counts.drop("routine").sort_values()
fig, ax = plt.subplots(figsize=(7, 3.6))
is_bad = [k in NAMES for k in counts.index]
ax.barh([NAMES.get(k, k.replace("_", " ").capitalize()) for k in counts.index], counts, height=0.6,
        color=[ORANGE if b else BLUE for b in is_bad])
for i, v in enumerate(counts):
    ax.text(v, i, f" {v:,}", va="center", color="#666666")
ax.barh([0], [0], color=BLUE, label="Legitimate but odd (labelled normal)")
ax.barh([0], [0], color=ORANGE, label="Injected anomaly")
ax.legend(loc="lower right")
ax.set_title(f"Unusual payments, beside {normal.kind.eq('routine').sum():,} routine ones ({df.label.mean():.2%} anomalous)")
ax.set_xlabel("Payments in training period")
save(fig, "eda_class_balance")

# 2. raw amount vs amount relative to the user
fig, axes = plt.subplots(1, 2, figsize=(9, 3.3))
for ax, col, title, xl in ((axes[0], np.log10(df.amount), "Raw amount separates poorly", "Amount (₹, log scale)"),
                           (axes[1], df.amt_z, "Relative to the user, it separates better", "Robust z-score vs user's last 100 payments")):
    bins = np.linspace(*np.quantile(col, [0.0005, 0.9995]), 45)
    ax.hist(col[df.label == 0], bins, density=True, histtype="step", lw=2, color=BLUE, label="Normal")
    ax.hist(col[df.label == 1], bins, density=True, histtype="step", lw=2, color=ORANGE, label="Anomalous")
    ax.set(title=title, xlabel=xl, ylabel="Density")
axes[0].set_xticks([1, 2, 3, 4, 5], ["10", "100", "1k", "10k", "1L"])
axes[0].legend()
save(fig, "eda_amounts")

# 3. timing
fig, axes = plt.subplots(1, 2, figsize=(9, 3.3))
hrs = np.arange(24)
for part, c, l in ((normal, BLUE, "Normal"), (bad, ORANGE, "Anomalous")):
    axes[0].plot(hrs, np.bincount(part.hour.astype(int), minlength=24) / len(part) * 100, lw=2, color=c, label=l)
axes[0].set(title="Payments by hour", xlabel="Hour of day", ylabel="% of payments", xticks=range(0, 24, 4))
axes[0].legend()
k = np.arange(6)
for off, part, c in ((-0.2, normal, BLUE), (0.2, bad, ORANGE)):
    s = part.cnt_1h.clip(upper=5).value_counts(normalize=True).reindex(k, fill_value=0) * 100
    axes[1].bar(k + off, s, 0.36, color=c)
axes[1].set(title="Payments already made in the past hour", xlabel="Count", ylabel="% of payments")
axes[1].set_xticks(k, ["0", "1", "2", "3", "4", "5+"])
save(fig, "eda_timing")

# 4. payees
fig, axes = plt.subplots(1, 2, figsize=(9, 3.3))
rate = df.groupby("new_payee").label.mean() * 100
bars = axes[0].bar(["Known payee", "New payee"], rate, 0.5, color=[BLUE, BLUE])
axes[0].bar_label(bars, fmt="%.2f%%", color="#666666")
axes[0].set(title="Anomaly rate by payee type", ylabel="% anomalous")
per = normal.groupby("user").new_payee.mean() * 100
axes[1].hist(per, 30, color=BLUE, edgecolor="white")
axes[1].set(title="New payees are ordinary for some users", xlabel="% of a user's normal payments to new payees", ylabel="Users")
save(fig, "eda_payees")

# 5. single-feature strength + correlations
rows = []
for f in FEATURES["full"]:
    x = df[f].fillna(df[f].median())
    auc = roc_auc_score(df.label, x)
    x = x if auc >= 0.5 else -x
    rows.append((f, max(auc, 1 - auc), average_precision_score(df.label, x)))
fa = pd.DataFrame(rows, columns=["feature", "roc_auc", "pr_auc"]).sort_values("pr_auc")
fig, ax = plt.subplots(figsize=(7, 5))
ax.barh(fa.feature, fa.pr_auc, height=0.6, color=BLUE)
ax.axvline(df.label.mean(), color=GREY, ls="--", lw=1)
ax.text(df.label.mean(), -1.3, " random guess", color="#666666", fontsize=8)
ax.set(title="How well each feature works alone", xlabel="PR-AUC (training period)")
save(fig, "feature_strength")

corr = df[FEATURES["full"]].corr("spearman")
pairs = corr.where(np.triu(np.ones(corr.shape, bool), 1)).stack()
pairs = pairs[pairs.abs() > 0.85]
out = {"rows": len(df), "anomaly_rate": df.label.mean(),
       "features": fa.iloc[::-1].round(4).to_dict("records"),
       "highly_correlated": {f"{a} ~ {b}": round(v, 3) for (a, b), v in pairs.items()}}
(ROOT / "reports/eda.json").write_text(json.dumps(out, indent=2))
print(fa.iloc[::-1].to_string(index=False))
print(out["highly_correlated"])
