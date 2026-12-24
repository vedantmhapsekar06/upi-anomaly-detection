"""Whole-statement features: they look at payments before AND after each one.

This is not leakage for this app. It reviews a finished statement, so later
payments really are available. It would be wrong for blocking payments live.
Labels are never used, and training rows never see beyond the training period.
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

DAY = 86400
BOTH = ["days_left", "share_larger", "amt_vs_all_median", "amt_vs_first_payments", "payee_later_30d",
        "payee_total", "payee_others_ratio", "day_total_cnt", "day_total_ratio", "payee_day_cnt",
        "payee_day_sum_ratio", "payee_week_cnt", "payee_week_sum_ratio", "payee_span_days"]
TIMED = ["cnt_next_10m", "cnt_next_1h", "around_1h_cnt", "around_1h_sum_ratio", "payee_around_1h",
         "mins_to_next", "hour_share_all"]
HINDSIGHT = {"full": BOTH + TIMED, "date_only": BOTH}


def _windows(t, a, back, ahead):
    """Count and total within [t-back, t+ahead], including the payment itself."""
    lo, hi = np.searchsorted(t, t - back, "left"), np.searchsorted(t, t + ahead, "right")
    c = np.concatenate([[0.0], np.cumsum(a)])
    return hi - lo, c[hi] - c[lo]


def _user(t, a, p, has_time):
    n, la, f = len(t), np.log1p(a), {}
    daily = a.sum() / max(1.0, (t[-1] - t[0]) / DAY)
    ratio = lambda s: np.log(np.maximum(s, 1e-9) / daily)
    day = DAY / 2 if has_time else 0  # half a day either side, or the same date
    order = np.sort(a)
    f["days_left"] = np.minimum(30, (t[-1] - t) / DAY)
    f["share_larger"] = (n - np.searchsorted(order, a, "right")) / n
    f["amt_vs_all_median"] = la - np.median(la)
    f["day_total_cnt"], s = _windows(t, a, day, day)
    f["day_total_ratio"] = ratio(s)
    for name in BOTH + (TIMED if has_time else []):
        f.setdefault(name, np.full(n, np.nan))
    codes = pd.factorize(p)[0]
    by_payee = np.argsort(codes, kind="stable")
    groups = np.split(by_payee, np.flatnonzero(np.diff(codes[by_payee])) + 1)
    first = np.array([g[0] for g in groups])
    f["amt_vs_first_payments"][first] = la[first] - np.median(la[first])
    for g in groups:
        gt, ga, m = t[g], a[g], len(g)
        f["payee_total"][g] = np.log1p(m)
        f["payee_span_days"][g] = (gt[-1] - gt[0]) / DAY
        f["payee_later_30d"][g] = np.searchsorted(gt, gt + 30 * DAY, "right") - np.searchsorted(gt, gt + DAY, "right")
        if m > 1:
            f["payee_others_ratio"][g] = la[g] - np.median(la[g])
        f["payee_day_cnt"][g], s = _windows(gt, ga, day, day)
        f["payee_day_sum_ratio"][g] = ratio(s)
        f["payee_week_cnt"][g], s = _windows(gt, ga, 4 * DAY, 4 * DAY)
        f["payee_week_sum_ratio"][g] = ratio(s)
        if has_time:
            f["payee_around_1h"][g] = _windows(gt, ga, 3600, 3600)[0]
    if has_time:
        f["cnt_next_10m"] = _windows(t, a, 0, 600)[0]
        f["cnt_next_1h"] = _windows(t, a, 0, 3600)[0]
        f["around_1h_cnt"], s = _windows(t, a, 3600, 3600)
        f["around_1h_sum_ratio"] = ratio(s)
        f["mins_to_next"] = np.log1p(np.append(np.diff(t), 30 * DAY) / 60)
        hour = (t % DAY // 3600).astype(int)
        h = np.bincount(hour, minlength=24)
        f["hour_share_all"] = ((h + np.roll(h, 1) + np.roll(h, -1))[hour] - 1) / n
    return f


def _matrix(t, a, p, mode):
    f = _user(t, a, p, mode == "full")
    return np.column_stack([f[c] for c in HINDSIGHT[mode]])


def hindsight_features(df, mode="full", n_jobs=1):
    """df: user, timestamp, amount, payee; in time order within each user."""
    ts = pd.to_datetime(df["timestamp"])
    if mode != "full":
        ts = ts.dt.normalize()
    t = ((ts - pd.Timestamp("2000-01-01")) / pd.Timedelta(seconds=1)).to_numpy()
    a, p = df["amount"].to_numpy(float), df["payee"].astype(str).to_numpy()
    cols = HINDSIGHT[mode]
    out = np.empty((len(df), len(cols)))
    groups = list(df.groupby("user", sort=False).indices.values())
    for g, x in zip(groups, Parallel(n_jobs=n_jobs)(delayed(_matrix)(t[g], a[g], p[g], mode) for g in groups)):
        out[g] = x
    return pd.DataFrame(out, columns=cols, index=df.index)
