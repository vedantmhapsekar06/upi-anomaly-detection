"""Behavioural features. Each row only sees that user's EARLIER payments.

The same function feeds training and the app, so there is no train/serve skew.
Two feature sets exist because many bank statements print only a date:
  full       timestamps are available
  date_only  times are missing; velocity is measured per calendar day
"""
from bisect import bisect_left, insort
from collections import deque

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

WARMUP = 20   # payments needed before a user has a usable "normal"
WINDOW = 100  # payments that define "recent normal"
DAY = 86400

COMMON = ["log_amount", "amt_vs_median", "amt_z", "amt_vs_max", "amt_vs_avg30d",
          "new_payee", "payee_count", "payee_amt_ratio", "payee_age_days", "new_payee_rate",
          "cnt_day", "cnt_day_ratio", "sum_day_ratio", "new_payees_day", "same_payee_day",
          "payee_sum_day_ratio", "amt_vs_day_max"]
TIME_ONLY = ["hour", "hour_share", "mins_since_last", "cnt_10m", "cnt_1h", "sum_1h_ratio"]
FEATURES = {"full": COMMON + TIME_ONLY, "date_only": COMMON}
# shown to people in explanations, never given to a model
CONTEXT = ["n_prior", "usual_amount", "usual_payee_amount", "avg_daily_spend"]


def _quantile(s, q):
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def _user_rows(secs, amounts, payees, has_time):
    cols = COMMON + TIME_ONLY + CONTEXT
    out = np.full((len(secs), len(cols)), np.nan)
    ix = {c: i for i, c in enumerate(cols)}
    window, ordered = deque(), []            # last WINDOW log-amounts, and the same sorted
    recent30, sum30 = deque(), 0.0           # (t, amount) over 30 days
    today = deque()                          # (t, amount, payee, was_new) over 24h / same date
    seen, novelty = {}, deque(maxlen=50)     # payee -> [first_t, amounts]
    hours = np.zeros(24)
    first_t = last_t = None

    for i, (t, amt, payee) in enumerate(zip(secs, amounts, payees)):
        la = np.log1p(amt)
        while recent30 and recent30[0][0] < t - 30 * DAY:
            sum30 -= recent30.popleft()[1]
        while today and (today[0][0] <= t - DAY):
            today.popleft()
        is_new = payee not in seen
        row = out[i]
        row[ix["n_prior"]] = i
        if i >= 5:
            med = _quantile(ordered, 0.5)
            iqr = (_quantile(ordered, 0.75) - _quantile(ordered, 0.25)) / 1.349
            days = min(30.0, max(1.0, (t - first_t) / DAY))
            daily = max(sum30, 1.0) / days
            avg30 = sum30 / len(recent30) if recent30 else np.expm1(med)
            day_sum = sum(x[1] for x in today)
            row[ix["log_amount"]] = la
            row[ix["amt_vs_median"]] = la - med
            row[ix["amt_z"]] = (la - med) / max(iqr, 0.25)
            row[ix["amt_vs_max"]] = la - ordered[-1]
            row[ix["amt_vs_avg30d"]] = la - np.log1p(avg30)
            row[ix["new_payee"]] = is_new
            row[ix["payee_count"]] = 0 if is_new else np.log1p(len(seen[payee][1]))
            if not is_new:
                usual = float(np.median(seen[payee][1][-20:]))
                row[ix["payee_amt_ratio"]] = la - np.log1p(usual)
                row[ix["payee_age_days"]] = (t - seen[payee][0]) / DAY
                row[ix["usual_payee_amount"]] = usual
            row[ix["new_payee_rate"]] = sum(novelty) / len(novelty)
            row[ix["cnt_day"]] = len(today)
            row[ix["cnt_day_ratio"]] = (len(today) + 1) / (len(recent30) / days + 0.5)
            row[ix["sum_day_ratio"]] = np.log((day_sum + amt) / daily)
            row[ix["new_payees_day"]] = sum(x[3] for x in today) + is_new
            row[ix["same_payee_day"]] = sum(x[2] == payee for x in today)
            to_payee = sum(x[1] for x in today if x[2] == payee)
            row[ix["payee_sum_day_ratio"]] = np.log((to_payee + amt) / daily)
            if today:
                row[ix["amt_vs_day_max"]] = la - np.log1p(max(x[1] for x in today))
            row[ix["usual_amount"]] = np.expm1(med)
            row[ix["avg_daily_spend"]] = daily
            if has_time:
                h = t % DAY / 3600
                hi = int(h)
                near = hours[hi] + hours[hi - 1] + hours[(hi + 1) % 24]
                hour_sum = sum(x[1] for x in today if x[0] > t - 3600)
                row[ix["hour"]] = h
                row[ix["hour_share"]] = (near + 0.5) / (i + 4)
                row[ix["mins_since_last"]] = np.log1p((t - last_t) / 60)
                row[ix["cnt_10m"]] = sum(x[0] > t - 600 for x in today)
                row[ix["cnt_1h"]] = sum(x[0] > t - 3600 for x in today)
                row[ix["sum_1h_ratio"]] = np.log((hour_sum + amt) / daily)
        # only now does the current payment join the history
        if len(window) == WINDOW:
            ordered.pop(bisect_left(ordered, window.popleft()))
        window.append(la)
        insort(ordered, la)
        recent30.append((t, amt))
        sum30 += amt
        today.append((t, amt, payee, is_new))
        seen.setdefault(payee, [t, []])[1].append(amt)
        novelty.append(is_new)
        if has_time:
            hours[int(t % DAY / 3600)] += 1
        first_t = t if first_t is None else first_t
        last_t = t
    return out


def build_features(df, mode="full", n_jobs=1):
    """df: user, timestamp, amount, payee; already in time order within each user."""
    ts = pd.to_datetime(df["timestamp"])
    has_time = mode == "full"
    if not has_time:
        ts = ts.dt.normalize()
    secs = ((ts - pd.Timestamp("2000-01-01")) / pd.Timedelta(seconds=1)).to_numpy()
    amounts, payees = df["amount"].to_numpy(float), df["payee"].astype(str).to_numpy()
    groups = list(df.groupby("user", sort=False).indices.values())
    for g in groups:
        if np.any(np.diff(secs[g]) < 0):
            raise ValueError("Payments must be sorted by time within each user")
    parts = Parallel(n_jobs=n_jobs)(
        delayed(_user_rows)(secs[g].tolist(), amounts[g].tolist(), payees[g].tolist(), has_time) for g in groups)
    cols = COMMON + TIME_ONLY + CONTEXT
    out = np.empty((len(df), len(cols)))
    for g, p in zip(groups, parts):
        out[g] = p
    return pd.DataFrame(out, columns=cols, index=df.index)
