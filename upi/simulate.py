"""Simulated UPI users with habits, legitimate oddities, and injected anomalies.

Why simulate: PaySim customers almost never appear twice, so "unusual for this
user" cannot be computed there. Here every user has regular payees, active
hours, monthly bills and a spending level of their own.

The important part is the *legitimate* oddities (big purchases, nights out,
travel days, medical bills, moving house). They look like anomalies and are
labelled normal, so a model cannot win by flagging everything rare.
"""
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

START = pd.Timestamp("2025-07-01")
UPI_LIMIT = 100_000
FESTIVAL_DAYS = set(range(106, 113)) | {45, 58, 93, 177, 183}  # Diwali week etc.

# name: (weight, median rupees, log-sd, typical hour, hour sd, round-to)
CATEGORIES = {
    "tea_snacks": (5.0, 35, 0.45, 16, 3.5, 5),
    "groceries": (3.5, 320, 0.7, 18, 3.0, 1),
    "food_delivery": (2.0, 330, 0.45, 20, 2.2, 1),
    "transport": (2.5, 110, 0.6, 12, 4.5, 1),
    "shopping": (1.2, 900, 0.8, 16, 3.5, 1),
    "pharmacy": (0.6, 260, 0.7, 18, 3.5, 1),
    "person": (2.2, 600, 1.0, 17, 4.0, 50),
    "fuel": (0.7, 500, 0.5, 11, 4.5, 50),
}
CAT_NAMES = list(CATEGORIES)
CAT_P = np.array([c[0] for c in CATEGORIES.values()])
CAT_P = CAT_P / CAT_P.sum()

# archetype: (share, payments/day, spend multiplier, hour shift)
ARCHETYPES = {
    "student": (0.30, 2.8, 0.6, 1.5),
    "salaried": (0.45, 2.4, 1.2, 0.0),
    "self_employed": (0.15, 3.6, 1.8, -0.5),
    "retired": (0.10, 0.9, 0.9, -2.0),
}

MAIN_TYPES = ("unusual_amount", "odd_hour", "new_payee", "burst")
NOVEL_TYPES = ("probe_then_drain", "slow_drain")  # never used in training


@dataclass(frozen=True)
class Config:
    n_users: int = 1500
    n_days: int = 210
    seed: int = 7
    anomaly_types: tuple = MAIN_TYPES
    episodes_per_30d: float = 0.33
    oddities_per_30d: float = 1.2
    rate_mult: float = 1.0
    spend_mult: float = 1.0
    new_payee_mean: float = 0.15
    hour_shift: float = 0.0
    intensity: float = 1.0  # <1 makes anomalies subtler
    user_prefix: str = "U"


# A population the model was not built around: busier, richer, later hours,
# many more one-off payees, and anomalies 30% subtler.
SHIFTED = Config(n_users=400, seed=1234, rate_mult=1.5, spend_mult=1.7,
                 new_payee_mean=0.28, hour_shift=1.5, intensity=0.7,
                 oddities_per_30d=2.0, user_prefix="S")
# Extra training users. A third of their anomalies are "mixed": random combinations
# of oddities, so the model learns oddness in general and not four recipes.
EXTRA = Config(n_users=2000, n_days=120, seed=99, anomaly_types=MAIN_TYPES + ("mixed", "mixed"), user_prefix="X")
NOVEL = Config(n_users=400, seed=1357, anomaly_types=NOVEL_TYPES, user_prefix="N")


class _User:
    def __init__(self, uid, cfg):
        self.rng = np.random.default_rng([cfg.seed, uid])
        r, self.cfg = self.rng, cfg
        self.id = f"{cfg.user_prefix}{uid:05d}"
        arch = r.choice(list(ARCHETYPES), p=[a[0] for a in ARCHETYPES.values()])
        _, rate, spend, shift = ARCHETYPES[arch]
        self.rate = rate * cfg.rate_mult * r.lognormal(0, 0.35)
        self.spend = spend * cfg.spend_mult * r.lognormal(0, 0.45)
        self.shift = shift + cfg.hour_shift + r.normal(0, 1.0)
        self.p_new = r.beta(2, 2 / cfg.new_payee_mean - 2)
        self.drift = r.uniform(-0.25, 0.4)
        self.next_payee = 0
        self.regulars = [self.make_payee() for _ in range(r.integers(8, 28))]
        self.weights = 1 / np.arange(1, len(self.regulars) + 1) ** 0.8
        self.rows = []

    def make_payee(self, cat=None):
        r = self.rng
        cat = cat or r.choice(CAT_NAMES, p=CAT_P)
        _, med, sd, hour, hsd, rnd = CATEGORIES[cat]
        self.next_payee += 1
        return dict(id=f"{cat}-{self.next_payee}", cat=cat,
                    med=med * self.spend * r.lognormal(0, 0.4), sd=sd * 0.7,
                    hour=hour + self.shift + r.normal(0, 1.5), hsd=hsd, rnd=rnd)

    def add(self, day, hour, amount, payee, rnd=1, kind="routine", label=0, atype="", ep=-1):
        amount = float(np.clip(round(amount / rnd) * rnd, 1, UPI_LIMIT))
        t = int((day * 24 + hour) * 3600)
        if 0 <= t < self.cfg.n_days * 86400:
            self.rows.append((self.id, t, amount, payee, kind, label, atype, ep))

    def pay(self, day, payee, hour=None, mult=1.0, kind="routine"):
        r = self.rng
        h = r.normal(payee["hour"], payee["hsd"]) if hour is None else hour
        if hour is None and not 6 <= h <= 24.5:  # mostly awake hours, thin night tail
            h = r.uniform(0, 24) if r.random() < 0.06 else r.uniform(8, 23)
        growth = 1 + self.drift * day / self.cfg.n_days
        self.add(day, h, payee["med"] * growth * mult * r.lognormal(0, payee["sd"]),
                 payee["id"], payee["rnd"], kind)
        # Forgot an item, second round of tea, split payment. Without this, any
        # quick repeat would be an anomaly and one feature would give it away.
        if r.random() < 0.05:
            for _ in range(r.integers(1, 4)):
                h += r.exponential(0.2)
                self.add(day, h, payee["med"] * growth * mult * r.lognormal(0, payee["sd"] + 0.2),
                         payee["id"], payee["rnd"], "quick_repeat")

    # ---- normal life -------------------------------------------------------
    def routine(self):
        r, cfg = self.rng, self.cfg
        move_day = r.integers(40, cfg.n_days) if r.random() < 0.15 else None
        bills = [("rent", 7500 * self.spend, 0.0, r.integers(1, 6))] if r.random() < 0.5 else []
        bills += [("electricity", 1100 * self.spend, 0.3, r.integers(5, 20)),
                  ("recharge", 299, 0.0, r.integers(1, 28))]
        autopay_hour = r.uniform(0, 6) if r.random() < 0.4 else None
        for day in range(cfg.n_days):
            date = START + pd.Timedelta(days=day)
            if day == move_day:  # moved house: most regular payees change
                for i in range(len(self.regulars)):
                    if r.random() < 0.6:
                        self.regulars[i] = self.make_payee()
            lam = self.rate * (1.25 if date.day_of_week >= 5 else 1.0)
            lam *= 1.6 if day in FESTIVAL_DAYS else 1.0
            lam *= 1.2 if date.day <= 5 else 1.0
            for _ in range(r.poisson(lam)):
                if r.random() < self.p_new:
                    p = self.make_payee()
                    if r.random() < 0.12:
                        self.regulars[r.integers(len(self.regulars))] = p
                else:
                    p = self.regulars[r.choice(len(self.regulars), p=self.weights / self.weights.sum())]
                self.pay(day, p)
            for name, amt, sd, dom in bills:
                if date.day == dom:
                    self.add(day + r.integers(0, 3), r.uniform(8, 22), amt * r.lognormal(0, sd), name)
            if autopay_hour is not None and date.day == 12:
                self.add(day, autopay_hour + r.uniform(0, 0.2), 199, "autopay", kind="autopay")

    def oddities(self):
        """Legitimate but unusual. Labelled normal on purpose."""
        r, cfg = self.rng, self.cfg
        for _ in range(r.poisson(cfg.oddities_per_30d * cfg.n_days / 30)):
            day = r.integers(0, cfg.n_days)
            kind = r.choice(["big_purchase", "night_out", "travel_day", "medical", "help_friend", "market_visit"],
                            p=[0.27, 0.18, 0.15, 0.10, 0.15, 0.15])
            if kind == "big_purchase":
                p = self.make_payee("shopping") if r.random() < 0.6 else self.regulars[0]
                self.add(day, r.uniform(10, 22), 2500 * self.spend * r.lognormal(0.5, 0.8), p["id"], 1, kind)
            elif kind == "night_out":
                h = r.uniform(21, 24.5)
                for _ in range(r.integers(2, 6)):
                    p = self.make_payee("food_delivery") if r.random() < 0.6 else self.regulars[r.integers(len(self.regulars))]
                    self.pay(day, p, h, 1.3, kind)
                    h += r.exponential(0.6)
            elif kind == "travel_day":
                h = r.uniform(4, 11)
                for _ in range(r.integers(4, 11)):
                    self.pay(day, self.make_payee(r.choice(["transport", "tea_snacks", "shopping", "food_delivery"])),
                             h, 1.4, kind)
                    h += r.exponential(0.9)
            elif kind == "market_visit":  # a fair or bazaar: many quick payments, few stalls
                stalls = [self.make_payee(r.choice(["shopping", "tea_snacks", "groceries"])) for _ in range(r.integers(1, 5))]
                h = r.uniform(10, 21)
                for _ in range(r.integers(4, 10)):
                    self.pay(day, stalls[r.integers(len(stalls))], h, 1.2, kind)
                    h += r.exponential(0.12)
            elif kind == "medical":
                h = r.uniform(0, 24)
                for _ in range(r.integers(1, 5)):
                    self.pay(day, self.make_payee("pharmacy"), h, r.uniform(2, 12), kind)
                    h += r.exponential(0.7)
            else:
                known = [p for p in self.regulars if p["cat"] == "person"]
                p = known[r.integers(len(known))] if known and r.random() < 0.7 else self.make_payee("person")
                self.add(day, r.uniform(8, 23.5), 3000 * self.spend * r.lognormal(0, 0.7), p["id"], 100, kind)

    # ---- injected anomalies ------------------------------------------------
    def inject(self):
        r, cfg = self.rng, self.cfg
        if len(self.rows) < 30:
            return
        amounts = np.array([x[2] for x in self.rows])
        med, p95 = np.median(amounts), np.quantile(amounts, 0.95)
        hours = np.bincount([x[1] // 3600 % 24 for x in self.rows], minlength=24) + 0.0
        quiet = np.argsort(hours + np.roll(hours, 1) + np.roll(hours, -1))[:6]
        k = cfg.intensity
        for ep in range(r.poisson(cfg.episodes_per_30d * cfg.n_days / 30)):
            day = int(r.integers(15, cfg.n_days))
            hour = r.normal(15 + self.shift, 3.5) % 24
            kind = r.choice(cfg.anomaly_types)
            new = self.make_payee()["id"]
            known = self.regulars[r.integers(len(self.regulars))]["id"]
            tag = dict(kind="injected", label=1, atype=kind, ep=ep)
            if kind == "unusual_amount":
                self.add(day, hour, k * p95 * r.uniform(1.5, 7), known if r.random() < 0.6 else new, 1, **tag)
            elif kind == "odd_hour":
                h = r.choice(quiet) + r.random()
                for _ in range(r.integers(1, 3)):
                    self.add(day, h, k * med * r.uniform(1, 9), new if r.random() < 0.6 else known, 1, **tag)
                    h += r.uniform(0.02, 0.4)
            elif kind == "new_payee":
                self.add(day, hour, k * max(med * 4, p95 * 0.6) * r.uniform(1, 5), new, r.choice([1, 100, 500]), **tag)
            elif kind == "burst":
                payees = [new, self.make_payee()["id"], known][: r.integers(1, 4)]
                base = k * med * r.uniform(0.8, 6)
                for _ in range(r.integers(4, 11)):
                    self.add(day, hour, base * r.lognormal(0, 0.3), payees[r.integers(len(payees))], 1, **tag)
                    hour += r.exponential(4 / 60)
            elif kind == "mixed":
                # at least two of: large, quiet hour, new payee, repeated (within 2 days)
                traits = set(r.choice(["large", "quiet", "new", "repeat"], r.integers(2, 5), replace=False))
                n = r.integers(2, 7) if "repeat" in traits else 1
                gap = np.exp(r.uniform(np.log(0.03), np.log(48 / n)))  # hours between payments
                h = r.choice(quiet) + r.random() if "quiet" in traits else hour
                base = k * (p95 * r.uniform(1, 5) if "large" in traits else med * r.uniform(1, 4))
                for _ in range(n):
                    self.add(day, h, base * r.lognormal(0, 0.3), new if "new" in traits else known, 1, **tag)
                    h += gap * r.uniform(0.5, 1.5)
            elif kind == "probe_then_drain":
                self.add(day, hour, r.integers(1, 11), new, 1, **tag)
                for _ in range(r.integers(1, 4)):
                    hour += r.uniform(0.03, 1.0)
                    self.add(day, hour, k * p95 * r.uniform(0.7, 4), new, 100, **tag)
            elif kind == "slow_drain":
                for d in range(r.integers(4, 9)):
                    self.add(day + d, (hour + r.normal(0, 2)) % 24, k * p95 * r.uniform(0.5, 1.5), new, 100, **tag)


def _one(uid, cfg):
    u = _User(uid, cfg)
    u.routine()
    u.oddities()
    u.inject()
    return u.rows


def simulate(cfg=Config(), n_jobs=-1):
    parts = Parallel(n_jobs=n_jobs)(delayed(_one)(i, cfg) for i in range(cfg.n_users))
    df = pd.DataFrame([row for p in parts for row in p],
                      columns=["user", "t", "amount", "payee", "kind", "label", "anomaly_type", "episode"])
    df = df.sort_values(["user", "t"], kind="stable").reset_index(drop=True)
    df["timestamp"] = START + pd.to_timedelta(df["t"], unit="s")
    df["day"] = df["t"] // 86400
    return df.drop(columns="t")
