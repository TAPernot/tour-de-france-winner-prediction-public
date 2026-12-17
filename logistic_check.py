"""Logistic regression on the frozen feature list, as a comparison. Validation first, then the test years.

    python logistic_check.py
The test years were already scored for the frozen boosting model (score_test.py), so this is a labelled
after-the-fact comparison: it does not change model_recipe.json. Setting: C = 0.1, the best of the three tried earlier
on validation (0.01, 0.1, 1); no new settings were tried here.
Writes data/model/logistic_check.md.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from tof_pipeline import final as Fn
from tof_pipeline import model as M


def fit_logistic(train, cols, C=0.1):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=C, class_weight="balanced", max_iter=3000)).fit(train[cols].astype(float), train[M.TARGET])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default="data/clean/tour_features.csv")
    ap.add_argument("--out-dir", default="data/model")
    a = ap.parse_args()
    import warnings
    warnings.filterwarnings("ignore")
    recipe = Fn.load_recipe()
    cols = recipe["features"]
    df = pd.read_csv(a.features)
    tours = Fn.training_rows(df)
    first = recipe["test_years_from"]
    val_years = [y for y in sorted(tours.year.unique()) if 2008 <= y < first]
    test_years = [y for y in sorted(tours.year.unique()) if y >= first]
    rows = []
    for split, years in (("validation", val_years), ("test", test_years)):
        for y in years:
            te = tours[tours.year == y].reset_index(drop=True)
            tr = tours[tours.year < (first if split == "test" else y)]
            lg = fit_logistic(tr, cols).predict_proba(te[cols].astype(float))[:, 1]
            bo = Fn.fit_primary(recipe, tr).predict_proba(te[cols].astype(float))[:, 1]
            for name, p in (("logistic", lg), ("boosting", bo), ("blend", (lg / lg.sum() + bo / bo.sum()) / 2)):
                rows.append({"split": split, "year": int(y), "model": name, **M.tour_scores(te, p)})
    res = pd.DataFrame(rows)
    tab = []
    for split in ("validation", "test"):
        for m in ("boosting", "logistic", "blend"):
            s = M.summarise(res[(res.split == split) & (res.model == m)])
            tab.append({"split": split, "model": m, "tours": s["tours"], "top1": s["top1"], "top3": s["top3"],
                        "mean_winner_rank": s["mean_winner_rank"], "logloss": s["logloss"]})
    wide = res[res.split == "test"].pivot(index="year", columns="model", values="winner_rank").astype(int)
    text = "\n".join([
        "# Logistic regression vs the frozen boosting model", "",
        f"Same {len(cols)} features. Logistic: median imputation, standardised inputs, balanced class weights, C = 0.1. "
        "Validation: each Tour predicted from earlier Tours (2008-2021). Test: trained before 2022, scored on 2022-2026.", "",
        "```", pd.DataFrame(tab).round(3).to_string(index=False), "```", "",
        "Test: where the real winner ranked (1 = predicted winner):", "", "```", wide.to_string(), "```", "",
        "The test years were already scored for boosting (the frozen primary model), so the test rows here are a comparison "
        "added afterwards, not a new test. model_recipe.json is unchanged."])
    (Path(a.out_dir) / "logistic_check.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
