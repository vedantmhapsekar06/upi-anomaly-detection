"""Splits, baselines, the final model and its decision thresholds."""
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_curve

from upi.features import FEATURES, WARMUP
from upi.hindsight import HINDSIGHT

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"

# past-only features plus whole-statement ones
ALL = {m: FEATURES[m] + HINDSIGHT[m] for m in FEATURES}

# Time split, in days. Users divisible by 5 are kept out of everything but the
# test period, because a real uploader is someone the model has never seen.
TRAIN_END, TUNE_END, THRESH_END = 120, 140, 160


def load(name, mode):
    """Payments joined to features, minus each user's warm-up period."""
    df = pd.read_parquet(ROOT / f"data/{name}.parquet")
    df = pd.concat([df] + [pd.read_parquet(ROOT / f"data/{name}_{mode}{x}.parquet").astype("float32")
                           for x in ("", "_whole")], axis=1)
    return df[df.n_prior >= WARMUP].reset_index(drop=True)


def split(df):
    unseen = df.user.str[1:].astype(int) % 5 == 0
    return {
        "train": df[(df.day < TRAIN_END) & ~unseen],
        "tune": df[df.day.between(TRAIN_END, TUNE_END - 1) & ~unseen],
        "thresh": df[df.day.between(TUNE_END, THRESH_END - 1) & ~unseen],
        "test_seen": df[(df.day >= THRESH_END) & ~unseen],
        "test_unseen": df[(df.day >= THRESH_END) & unseen],
    }


# ---- baselines -------------------------------------------------------------
def zscore(df):
    return df.amt_z.to_numpy()


def rules(df):
    """Points for each rule broken; the amount z-score only breaks ties."""
    points = (
        (df.amt_z > 3).astype(int)
        + ((df.new_payee == 1) & (df.amt_vs_median > np.log(3)))
        + (df.cnt_1h.fillna(0) >= 3)
        + (df.hour_share.fillna(1) < 0.02)
        + (df.sum_day_ratio > np.log(5))
        + (df.cnt_day_ratio > 3)
    )
    return points.to_numpy() + df.amt_z.clip(-5, 20).to_numpy() / 100


class Forest:
    """Isolation Forest: learns "normal" without looking at any label."""

    def __init__(self, mode, seed=0):
        self.cols = ALL[mode]
        self.model = IsolationForest(n_estimators=200, max_samples=4096, random_state=seed, n_jobs=4)

    def _x(self, df):
        return df[self.cols].fillna(self.fill).to_numpy()

    def fit(self, df):
        self.fill = df[self.cols].median()
        self.model.fit(self._x(df))
        return self

    def score(self, df):
        return -self.model.score_samples(self._x(df))


# ---- final model -----------------------------------------------------------
def train_lgbm(train, tune, cols, leaves=31, seed=0, rounds=1500, threads=7):
    params = dict(objective="binary", metric="average_precision", learning_rate=0.08,
                  num_leaves=leaves, min_data_in_leaf=200, feature_fraction=0.6,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, num_threads=threads,
                  seed=seed, deterministic=True, force_row_wise=True, verbosity=-1)
    dtrain = lgb.Dataset(train[cols], train.label)
    return lgb.train(params, dtrain, rounds, [lgb.Dataset(tune[cols], tune.label, reference=dtrain)],
                     callbacks=[lgb.early_stopping(50, verbose=False)])


def pick_thresholds(y, p):
    """Two sensitivity levels, chosen on the threshold window only."""
    prec, rec, thr = precision_recall_curve(y, p)
    prec, rec = prec[:-1], rec[:-1]

    def best(beta):
        f = (1 + beta**2) * prec * rec / np.maximum(beta**2 * prec + rec, 1e-12)
        return float(thr[np.argmax(f)])

    return {"balanced": best(1), "sensitive": best(2)}


def save(booster, thresholds, mode):
    MODELS.mkdir(exist_ok=True)
    booster.save_model(MODELS / f"{mode}.txt", num_iteration=booster.best_iteration)
    (MODELS / f"{mode}.json").write_text(json.dumps({"features": ALL[mode], "thresholds": thresholds}, indent=2))


def load_model(mode):
    meta = json.loads((MODELS / f"{mode}.json").read_text())
    if meta["features"] != ALL[mode]:
        raise RuntimeError("Saved model and feature code disagree; rerun scripts/3_train.py")
    # model_str avoids LightGBM's trouble with non-ASCII Windows paths
    return lgb.Booster(model_str=(MODELS / f"{mode}.txt").read_text()), meta["thresholds"]


# ---- second layer: "unusual for you", no labels involved --------------------
# LightGBM only recognises kinds of anomaly it was trained on. This layer asks
# how rare a payment is, whatever the reason. Per group, keep the most surprising
# feature (so correlated amount features do not count twice), then add the groups.
TAIL_GROUPS = {
    "amount": ["amt_z", "amt_vs_max", "payee_amt_ratio"],
    "speed": ["cnt_10m", "cnt_1h", "cnt_day_ratio", "sum_day_ratio", "payee_sum_day_ratio"],
    "time": ["hour_share"],   # low = rare hour, so it is negated
    "payee": ["new_payee"],   # surprise depends on how often this user pays new people
}
TAIL_P = np.logspace(-5, 0, 80)
# Share of training payments each check may flag. Set on tuning data and an
# earlier set of simulated attacks, never on the final test.
BUDGET = {"balanced": {"rare": 0.002, "week": 0.001}, "sensitive": {"rare": 0.005, "week": 0.002}}


class Surprise:
    def fit(self, df):
        self.grid = {}
        for f in sum(TAIL_GROUPS.values(), []):
            x = self._x(df, f)
            x = x[~np.isnan(x)]
            if f != "new_payee" and len(x):
                self.grid[f] = np.maximum.accumulate(np.quantile(x, 1 - TAIL_P)[::-1]).tolist()
        rare, week = self.score(df), self.week(df)
        self.limits = {k: {"rare": float(np.quantile(rare, 1 - b["rare"])), "week": float(np.quantile(week, 1 - b["week"]))}
                       for k, b in BUDGET.items()}
        return self

    @staticmethod
    def week(df):
        """Slow drains: 3+ payments in about a week to someone first paid recently.
        Returns the total against average daily spending (log), or -99 if not that pattern."""
        drip = (df.payee_week_cnt >= 3) & (df.payee_span_days <= 14)
        return np.where(drip, df.payee_week_sum_ratio, -99.0)

    def flags(self, df, level="balanced"):
        lim = self.limits[level]
        return self.score(df) >= lim["rare"], self.week(df) >= lim["week"]

    @staticmethod
    def _x(df, f):
        x = df[f].to_numpy(float)
        return -x if f == "hour_share" else x

    def groups(self, df):
        """Surprise per group, in nats (-log of how rare it is)."""
        nats = -np.log(TAIL_P[::-1])
        out = {}
        for g, feats in TAIL_GROUPS.items():
            if g == "payee":
                v = np.where(df.new_payee == 1, -np.log(df.new_payee_rate.clip(0.02, 1)), 0.0)
            else:
                cols = []
                for f in feats:
                    if f in self.grid:
                        x = self._x(df, f)
                        # side="left": a tie counts as the common case, not the rare one
                        i = np.searchsorted(self.grid[f], x, side="left").clip(0, len(nats) - 1)
                        cols.append(np.where(np.isnan(x), 0.0, nats[i]))
                v = np.max(cols, axis=0) if cols else np.zeros(len(df))
            out[g] = v
        return pd.DataFrame(out, index=df.index)

    def score(self, df):
        return self.groups(df).sum(axis=1).to_numpy()

    def save(self, mode):
        (MODELS / f"surprise_{mode}.json").write_text(json.dumps({"grid": self.grid, "limits": self.limits}))

    @classmethod
    def load(cls, mode):
        s = cls()
        s.__dict__.update(json.loads((MODELS / f"surprise_{mode}.json").read_text()))
        return s
