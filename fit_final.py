"""Fit the frozen recipe on every usable Tour (test years included) and save it for predictions.

    python fit_final.py        # writes data/model/final_model.joblib
Run after score_test.py. Predictions for a new Tour use this file.
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd

from tof_pipeline import final as Fn


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default="data/clean/tour_features.csv")
    ap.add_argument("--out-dir", default="data/model")
    a = ap.parse_args()
    recipe = Fn.load_recipe()
    train = Fn.training_rows(pd.read_csv(a.features))
    primary, forests = Fn.fit_primary(recipe, train), Fn.fit_forests(recipe, train)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump({"recipe": recipe, "primary": primary, "forests": forests, "trained_on_years": [int(train.year.min()), int(train.year.max())],
                 "n_rows": len(train), "n_winners": int(train.y_winner.sum())}, out / "final_model.joblib")
    print(f"fitted on {len(train)} rows, {int(train.y_winner.sum())} Tours ({int(train.year.min())}-{int(train.year.max())}) -> {out / 'final_model.joblib'}")


if __name__ == "__main__":
    main()
