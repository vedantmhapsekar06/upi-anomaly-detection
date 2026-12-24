from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from upi import statement as S
from upi.features import WARMUP
from upi.model import ALL
from upi.score import GROUPS, LEARNING, NORMAL, Scorer, rupees

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def scorer():
    return Scorer()


@pytest.fixture(scope="module")
def sample():
    t = S.read_table((ROOT / "sample_data/sample_statement.csv").read_bytes(), "s.csv")
    return S.from_table(t, S.guess_columns(t.columns))


def test_every_feature_has_an_explanation_group():
    grouped = sum(GROUPS.values(), [])
    assert sorted(grouped) == sorted(ALL["full"])


def test_sample_flags_come_with_reasons(scorer, sample):
    df = scorer.score(sample)
    assert (df.status[:WARMUP] == LEARNING).all()
    flagged = df[~df.status.isin([NORMAL, LEARNING])]
    assert "QuickPrize Rewards" in set(flagged.payee)
    assert flagged.reasons.map(len).min() >= 1
    assert len(flagged) < 0.08 * len(df)


def test_shap_groups_add_up_to_the_score(scorer, sample):
    df = scorer.score(sample).iloc[WARMUP:]
    total = df["shap"].map(lambda d: sum(d.values()))
    gap = np.log(df.risk / (1 - df.risk)) - total  # the constant base value
    assert gap.std() < 1e-6


def test_higher_sensitivity_never_flags_less(scorer, sample):
    n = [(scorer.score(sample, s).status == "Suspicious").sum() for s in ("balanced", "sensitive")]
    assert n == sorted(n)


def test_statement_without_times(scorer, sample):
    d = sample.assign(timestamp=sample.timestamp.dt.normalize())
    d.attrs = {"has_time": False}
    df = scorer.score(d)
    text = " ".join(sum(df.reasons, []))
    assert df.attrs["mode"] == "date_only" and "hour" not in text and "around" not in text
    assert text


def test_short_statement_is_not_scored(scorer, sample):
    assert (scorer.score(sample.head(10)).status == LEARNING).all()


def test_rupee_grouping():
    assert [rupees(x) for x in (5, 1234, 123456, 12345678)] == ["₹5", "₹1,234", "₹1,23,456", "₹1,23,45,678"]


def test_slow_drain_is_flagged(scorer, sample):
    drain = pd.DataFrame({"timestamp": [pd.Timestamp("2026-08-20 14:00") + pd.Timedelta(days=d) for d in range(6)],
                          "amount": 3000.0, "payee": "Invest Helper"})
    d = pd.concat([sample, drain]).sort_values("timestamp", kind="stable").reset_index(drop=True)
    d.attrs = {"has_time": True}
    out = scorer.score(d)
    assert (out[out.payee == "Invest Helper"].status != NORMAL).any()
