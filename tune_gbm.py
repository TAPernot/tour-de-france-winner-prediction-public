"""Tune the gradient boosting model on the validation years (2008-2021). Test years untouched.

    python tune_gbm.py
Grid: depth x learning rate x trees x leaf size x L2 (144 settings per feature set). Each setting is scored by expanding-window
validation (every Tour predicted from earlier Tours only). The report lists the best settings and how
spread out the scores are: with 14 winners a lone best setting is mostly luck, so a flat region is
preferred over a sharp peak.
"""
import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from tof_pipeline import model as M

# Round 1 (lr 0.03/0.1, 60/150 trees) put the best settings on the grid's edge, so round 2 extends it.
GRID = {"max_depth": [2, 3, 4], "learning_rate": [0.03, 0.1, 0.2, 0.3], "max_iter": [60, 150, 300],
        "min_samples_leaf": [20, 60], "l2_regularization": [1.0, 10.0]}


def score(df, years, cols, params):
    d = M.usable(df)
    rows = []
    for y in years:
        tr, te = d[d.year < y], d[d.year == y]
        m = HistGradientBoostingClassifier(random_state=0, **params).fit(tr[cols].astype(float), tr[M.TARGET])
        rows.append(M.tour_scores(te, m.predict_proba(te[cols].astype(float))[:, 1]))
    return M.summarise(pd.DataFrame(rows))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default="data/clean/tour_features.csv")
    ap.add_argument("--out-dir", default="data/model")
    ap.add_argument("--val-from", type=int, default=2008)
    ap.add_argument("--test-from", type=int, default=2022)
    a = ap.parse_args()
    out = Path(a.out_dir)
    df = pd.read_csv(a.features)
    d = M.usable(df)
    years = sorted(y for y in d.year.unique() if a.val_from <= y < a.test_from)
    new = ["dauphine_rank", "suisse_rank", "prep_race_best_rank", "prep_race_win", "points_90d",
           "points_90d_share_of_field_best", "stage_races_margin"]
    c50 = pd.read_csv(out / "permutation_reduced.csv", index_col=0).index.tolist()
    sets = {"50": c50, "50 + new": c50 + new}
    rows = []
    for name, cols in sets.items():
        for vals in itertools.product(*GRID.values()):
            p = dict(zip(GRID, vals))
            s = score(df, years, cols, p)
            rows.append({"feature_set": name, **p, **{k: s[k] for k in ("top1", "top3", "mean_winner_rank", "logloss")}})
            print(name, p, round(s["logloss"], 3), flush=True)
    res = pd.DataFrame(rows).sort_values(["feature_set", "logloss"])
    res.to_csv(out / "gbm_tuning.csv", index=False)
    lines = ["# Gradient boosting tuning (validation 2008-2021)", ""]
    for name in sets:
        r = res[res.feature_set == name]
        lines += [f"## {name} features ({len(sets[name])})", "",
                  f"log-loss over {len(r)} settings: best {r.logloss.min():.3f}, median {r.logloss.median():.3f}, worst {r.logloss.max():.3f}", "",
                  "Best 8:", "```", r.head(8).drop(columns="feature_set").round(3).to_string(index=False), "```", ""]
        for k in GRID:
            g = r.groupby(k).logloss.mean().round(3)
            lines.append(f"- mean log-loss by `{k}`: " + ", ".join(f"{i} -> {v}" for i, v in g.items()))
        lines.append("")
    text = "\n".join(lines)
    (out / "gbm_tuning.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
