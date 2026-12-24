"""Score one person's payments and say why, in plain words."""
import numpy as np
import pandas as pd

from upi.features import WARMUP, build_features
from upi.hindsight import hindsight_features
from upi.model import Surprise, load_model

GROUPS = {
    "amount": ["log_amount", "amt_vs_median", "amt_z", "amt_vs_max", "amt_vs_avg30d", "payee_amt_ratio", "amt_vs_day_max",
               "share_larger", "amt_vs_all_median", "amt_vs_first_payments", "payee_others_ratio"],
    "payee": ["new_payee", "payee_count", "payee_age_days", "new_payee_rate", "new_payees_day",
              "payee_later_30d", "payee_total", "payee_span_days", "days_left"],
    "speed": ["cnt_day", "cnt_day_ratio", "sum_day_ratio", "same_payee_day", "payee_sum_day_ratio",
              "mins_since_last", "cnt_10m", "cnt_1h", "sum_1h_ratio", "day_total_cnt", "day_total_ratio",
              "payee_day_cnt", "payee_day_sum_ratio", "payee_week_cnt", "payee_week_sum_ratio",
              "cnt_next_10m", "cnt_next_1h", "around_1h_cnt", "around_1h_sum_ratio", "payee_around_1h", "mins_to_next"],
    "time": ["hour", "hour_share", "hour_share_all"],
}
LEARNING, NORMAL, UNUSUAL, SUSPICIOUS = "Learning", "Normal", "Unusual for you", "Suspicious"


def rupees(x):
    s = f"{x:,.0f}" if x < 1000 else None
    if s is None:  # Indian grouping: 1,23,456
        n = f"{int(round(x))}"
        head, tail = n[:-3], n[-3:]
        parts = []
        while head:
            parts.insert(0, head[-2:])
            head = head[:-2]
        s = ",".join(parts + [tail])
    return f"₹{s}"


def _times(r):
    return f"{r:.0f}×" if r >= 3 else f"{r:.1f}×"


def describe(group, r, has_time):
    """A sentence backed by this row's own numbers, or None if they do not support one."""
    if group == "amount":
        usual = r.usual_payee_amount
        if r.amount > 1.5 * r.usual_amount:
            text = f"{rupees(r.amount)} is {_times(r.amount / r.usual_amount)} your usual payment ({rupees(r.usual_amount)})"
            if r.share_larger == 0:
                text += ", and your largest in this statement"
            return text
        if pd.notna(usual) and r.amount > 1.5 * usual:
            return f"{rupees(r.amount)} is {_times(r.amount / usual)} what you usually pay {r.payee}"
    elif group == "payee":
        if r.payee_total < np.log1p(1.5):
            return "The only payment to this payee in this statement"
        if r.new_payee:
            return "First payment to this payee"
        if r.payee_age_days < 1:
            return "You paid this payee for the first time less than a day earlier"
        if r.payee_age_days < 14:
            return f"You first paid this payee only {r.payee_age_days:.0f} day{'s' if round(r.payee_age_days) != 1 else ''} earlier"
    elif group == "speed":
        if has_time and r.around_1h_cnt >= 4:
            return f"{r.around_1h_cnt - 1:.0f} other payments within an hour of it"
        if r.payee_day_cnt >= 2:
            n, when = int(r.payee_day_cnt) - 1, "within 12 hours of it" if has_time else "that day"
            return f"{n} other payment{'s' if n > 1 else ''} to the same payee {when}"
        day_total = np.exp(r.sum_day_ratio)
        if day_total > 2:
            period = "the past 24 hours" if has_time else "that day"
            return f"Brings spending for {period} to {_times(day_total)} your daily average ({rupees(r.avg_daily_spend)})"
        if r.cnt_day_ratio > 2 and r.cnt_day >= 3:
            return f"{r.cnt_day:.0f} other payments that day, more than your usual pace"
    elif group == "time" and has_time and r.hour_share_all < 0.06:
        return f"Made around {r.timestamp:%I:%M %p}".replace(" 0", " ") + ", when you rarely pay anyone"
    elif group == "week":
        return (f"{r.payee_week_cnt:.0f} payments in about a week to someone you only recently started paying, "
                f"adding up to {_times(np.exp(r.payee_week_sum_ratio))} your average daily spending")
    return None


class Scorer:
    def __init__(self):
        self.models = {m: (*load_model(m), Surprise.load(m)) for m in ("full", "date_only")}

    def score(self, payments, sensitivity="balanced"):
        """payments: timestamp, amount, payee (time order). Adds status, risk and reasons."""
        has_time = payments.attrs.get("has_time", True)
        mode = "full" if has_time else "date_only"
        booster, thresholds, surprise = self.models[mode]
        cols = booster.feature_name()
        base = payments[["timestamp", "amount", "payee"]].reset_index(drop=True)
        one = base.assign(user="you")
        df = pd.concat([base, build_features(one, mode), hindsight_features(one, mode)], axis=1)
        ready = (df.n_prior >= WARMUP).to_numpy()
        df["risk"], df["status"], df["reasons"], df["shap"] = np.nan, LEARNING, [[] for _ in df.index], None
        df.attrs = {"has_time": has_time, "mode": mode}
        if not ready.any():
            return df

        risk = booster.predict(df.loc[ready, cols])
        # LightGBM's own exact TreeSHAP: contributions add up to the model's log-odds
        contrib = pd.DataFrame(booster.predict(df.loc[ready, cols], pred_contrib=True)[:, :-1],
                               columns=cols, index=df.index[ready])
        nats = surprise.groups(df[ready])
        rare, drip = surprise.flags(df[ready], sensitivity)
        nats["week"] = np.where(drip, 99.0, 0.0)  # when it fires, it is the main reason
        df.loc[ready, "risk"] = risk
        df.loc[ready, "status"] = np.where(risk >= thresholds[sensitivity], SUSPICIOUS, np.where(rare | drip, UNUSUAL, NORMAL))
        by_group = pd.DataFrame({g: contrib[[c for c in f if c in cols]].sum(axis=1) for g, f in GROUPS.items()})
        for i in df.index[ready]:
            status = df.at[i, "status"]
            df.at[i, "shap"] = by_group.loc[i].to_dict()
            if status == NORMAL:
                continue
            # Suspicious: ranked by SHAP. Unusual: ranked by the rarity that raised it.
            weight = (by_group if status == SUSPICIOUS else nats).loc[i].sort_values(ascending=False)
            reasons = [describe(g, df.loc[i], has_time) for g, w in weight.items() if w > 0.1]
            df.at[i, "reasons"] = [x for x in reasons if x] or ["An unusual combination of amount, payee and timing"]
        return df
