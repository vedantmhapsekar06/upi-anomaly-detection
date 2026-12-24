"""Simulate the main, shifted and novel-attack datasets and build features.

Pass --features to rebuild features only, from the payments already saved.
Pass dataset names (main extra shifted novel) to limit which ones are built.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pandas as pd
from upi.features import build_features
from upi.hindsight import hindsight_features
from upi.model import THRESH_END, TRAIN_END, TUNE_END
from upi.simulate import EXTRA, NOVEL, SHIFTED, Config, simulate


def whole_statement(name, df, mode):
    """In the main data, each period only sees payments up to its own last day."""
    if name != "main":
        return hindsight_features(df, mode, n_jobs=-1)
    parts, start = [], 0
    for end in (TRAIN_END, TUNE_END, THRESH_END, int(df.day.max()) + 1):
        seen = df[df.day < end]
        parts.append(hindsight_features(seen, mode, n_jobs=-1)[seen.day >= start])
        start = end
    return pd.concat(parts).sort_index()

if __name__ == "__main__":
    (ROOT / "data").mkdir(exist_ok=True)
    for name, cfg in {"main": Config(), "extra": EXTRA, "shifted": SHIFTED, "novel": NOVEL}.items():
        if (wanted := set(sys.argv[1:]) - {"--features"}) and name not in wanted:
            continue
        path = ROOT / f"data/{name}.parquet"
        if "--features" in sys.argv:
            df = pd.read_parquet(path)
        else:
            df = simulate(cfg)
            df.to_parquet(path)
        for mode in ("full", "date_only"):
            build_features(df, mode, n_jobs=-1).to_parquet(ROOT / f"data/{name}_{mode}.parquet")
            whole_statement(name, df, mode).to_parquet(ROOT / f"data/{name}_{mode}_whole.parquet")
        print(f"{name}: {len(df):,} payments, {df.user.nunique()} users, {df.label.mean():.2%} anomalous")
        print(df[df.label == 1].anomaly_type.value_counts().to_string())
        if name == "main":
            print(df.kind.value_counts().to_string())
