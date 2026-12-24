import numpy as np
import pandas as pd
import pytest

from upi.features import build_features
from upi.simulate import Config, simulate


@pytest.fixture(scope="module")
def df():
    return simulate(Config(n_users=6, n_days=90, seed=3, episodes_per_30d=2), n_jobs=1)


@pytest.mark.parametrize("mode", ["full", "date_only"])
def test_features_never_see_the_future(df, mode):
    """Deleting everything after a cut-off must not change any earlier feature."""
    full = build_features(df, mode)
    early = df["day"] < 60
    pd.testing.assert_frame_equal(full[early], build_features(df[early], mode))


def test_features_ignore_labels(df):
    flipped = df.assign(label=1 - df.label, kind="x", anomaly_type="y")
    pd.testing.assert_frame_equal(build_features(df), build_features(flipped))


def test_date_only_never_uses_clock_time(df):
    shifted = df.assign(timestamp=df.timestamp.dt.normalize())
    pd.testing.assert_frame_equal(build_features(df, "date_only"), build_features(shifted, "date_only"))


def test_known_values():
    ts = pd.date_range("2026-01-01 10:00", periods=30, freq="D").tolist()
    ts += [ts[-1] + pd.Timedelta(minutes=m) for m in (5, 7)]
    d = pd.DataFrame({"user": "a", "timestamp": ts, "amount": [100.0] * 30 + [5000.0, 5000.0],
                      "payee": ["shop"] * 30 + ["stranger"] * 2})
    f = build_features(d)
    a, b = f.iloc[30], f.iloc[31]
    assert a.usual_amount == pytest.approx(100)
    assert (a.new_payee, b.new_payee) == (1, 0)
    assert (a.cnt_10m, b.cnt_10m) == (1, 2)
    assert a.amt_vs_median == pytest.approx(np.log(5001 / 101))
    assert b.same_payee_day == 1


def test_unsorted_input_is_rejected(df):
    with pytest.raises(ValueError):
        build_features(df.iloc[::-1])


def test_simulation_is_reproducible():
    cfg = Config(n_users=3, n_days=40)
    pd.testing.assert_frame_equal(simulate(cfg, n_jobs=1), simulate(cfg, n_jobs=1))
