import numpy as np
import pandas as pd
import pytest

from upi.hindsight import HINDSIGHT, hindsight_features
from upi.simulate import Config, simulate


def frame(rows):
    d = pd.DataFrame(rows, columns=["timestamp", "amount", "payee"])
    return d.assign(user="a", timestamp=pd.to_datetime(d.timestamp), amount=d.amount.astype(float))


ROWS = [("2026-01-01 10:00", 100, "shop"), ("2026-01-05 10:00", 100, "shop"), ("2026-01-05 10:05", 900, "x"),
        ("2026-01-05 10:09", 900, "x"), ("2026-01-05 10:50", 900, "x"), ("2026-02-20 23:00", 100, "shop")]


def test_known_values_with_times():
    f = hindsight_features(frame(ROWS))
    x = f.iloc[2]  # first payment of the burst already knows it is one
    assert (x.cnt_next_10m, x.cnt_next_1h, x.around_1h_cnt, x.payee_around_1h) == (2, 3, 4, 3)
    assert x.mins_to_next == pytest.approx(np.log1p(4))
    assert x.share_larger == 0 and f.share_larger[0] == pytest.approx(0.5)
    assert x.payee_total == pytest.approx(np.log1p(3))
    assert f.payee_later_30d.tolist() == [1, 0, 0, 0, 0, 0]
    assert np.isnan(f.amt_vs_first_payments[1]) and not np.isnan(f.amt_vs_first_payments[2])


def test_date_only_counts_the_calendar_day():
    f = hindsight_features(frame(ROWS), "date_only")
    assert f.day_total_cnt.tolist() == [1, 4, 4, 4, 4, 1]
    assert f.payee_day_cnt.tolist() == [1, 1, 3, 3, 3, 1]
    assert list(f.columns) == HINDSIGHT["date_only"]


def test_labels_are_not_used_and_parallel_matches():
    df = simulate(Config(n_users=4, n_days=60, seed=5, episodes_per_30d=2), n_jobs=1)
    a = hindsight_features(df)
    pd.testing.assert_frame_equal(a, hindsight_features(df.assign(label=1 - df.label, kind="z"), n_jobs=2))
    assert np.isfinite(a.drop(columns=["amt_vs_first_payments", "payee_others_ratio"])).all().all()
