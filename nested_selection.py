"""Honest validation of "select features, then fit", and a forest + boosting blend.

    python nested_selection.py     # about 15 minutes; validation years 2008-2021 only
Writes data/model/nested_selection.md and nested_scores.csv. The recipe is not frozen by this script.
"""
import argparse
import logging
from pathlib import Path

import pandas as pd

from tof_pipeline import model as M
from tof_pipeline import nested as N

NEW = ["dauphine_rank", "suisse_rank", "prep_race_best_rank", "prep_race_win", "points_90d",
       "points_90d_share_of_field_best", "stage_races_margin"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default="data/clean/tour_features.csv")
    ap.add_argument("--out-dir", default="data/model")
    ap.add_argument("--val-from", type=int, default=2008)
    ap.add_argument("--test-from", type=int, default=2022)
    ap.add_argument("--inner-years", type=int, default=4)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    out = Path(a.out_dir)
    df = pd.read_csv(a.features)
    d = M.usable(df)
    years = sorted(y for y in d.year.unique() if a.val_from <= y < a.test_from)
    c50 = pd.read_csv(out / "permutation_reduced.csv", index_col=0).index.tolist()
    c22 = (out / "final_features.txt").read_text().split()
    fixed = {"fixed 22 (chosen on these years: flattered)": c22, f"fixed {len(c50) + len(NEW)} (cluster + new)": c50 + NEW}
    res = N.run(df, years, inner_years=a.inner_years, fixed_sets=fixed)
    s = N.summary(res)
    stab = N.feature_stability(res.attrs["chosen"])
    text = "\n".join([
        "# Nested feature selection and blend", "",
        f"Validation {years[0]}-{years[-1]} ({len(years)} Tours). 'nested' rows redo the clustering and the importance-based "
        f"choice inside every year, using only earlier Tours (importance measured on the {a.inner_years} Tours before it). "
        "Forest = average of 3 seeds; seed_sd = spread of log-loss across the 3 seeds (a noise gauge). "
        "Boosting uses depth 2, learning rate 0.1, 150 trees, leaf 20, L2 10. Blend = average of the forest and boosting probabilities.", "",
        "```", s.round(3).to_string(index=False), "```", "",
        "Rows marked 'chosen on these years' reuse the 22 selected on the validation years, so they are optimistic. "
        "The 'nested' rows are the honest score of the whole procedure.", "",
        "## How often each feature was selected (share of validation years)", "", "```", stab.head(30).to_string(), "```", "",
        "With 14 winners, differences under about 0.1 in log-loss are noise. The test years are untouched and the recipe is not frozen."])
    (out / "nested_selection.md").write_text(text, encoding="utf-8")
    res.to_csv(out / "nested_scores.csv", index=False)
    print(text)


if __name__ == "__main__":
    main()
