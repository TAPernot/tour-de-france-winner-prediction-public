"""Step 4: train and validate the random forest on data/clean/tour_features.csv.

    python train_model.py                   # tune on 2012-2021, test on 2022 onwards
    python train_model.py --test-from 2024  # lock away fewer Tours
Writes data/model/: report.md, test_predictions.csv, validation_by_year.csv, model.joblib
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import joblib
import pandas as pd

from tof_pipeline import model


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default="data/clean/tour_features.csv")
    ap.add_argument("--out-dir", default="data/model")
    ap.add_argument("--test-from", type=int, default=2022, help="first test year (never used for training or tuning)")
    ap.add_argument("--val-from", type=int, default=2012, help="first validation year")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    df = pd.read_csv(a.features)
    r = model.run(df, a.test_from, a.val_from, a.seed)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(model.report(r), encoding="utf-8")
    r["pred"].to_csv(out / "test_predictions.csv", index=False)
    pd.concat([r["val"].assign(split="validation"), r["test"].assign(split="test")]).to_csv(out / "scores_by_year.csv", index=False)
    r["importance"].rename("importance").to_csv(out / "feature_importance.csv")
    joblib.dump({"model": r["model"], "features": model.FEATURES, "params": r["best"], "trained_before": a.test_from}, out / "model.joblib")
    print(model.report(r))
    print(f"\nWritten to {out}/")


if __name__ == "__main__":
    main()
