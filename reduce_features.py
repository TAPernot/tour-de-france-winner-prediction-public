"""Cluster overlapping features, keep one per cluster, and check the reduced set.

    python reduce_features.py     # correlations from Tours before 2008; scores on validation 2008-2021
Writes data/model/feature_clusters.csv and data/model/reduced_features.md.
"""
import argparse
from pathlib import Path

import pandas as pd

from tof_pipeline import clusters as K
from tof_pipeline import compare as C
from tof_pipeline import importance as I
from tof_pipeline import model as M

MODELS = ["forest", "gbm", "logreg_C0.1"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default="data/clean/tour_features.csv")
    ap.add_argument("--out-dir", default="data/model")
    ap.add_argument("--val-from", type=int, default=2008)
    ap.add_argument("--test-from", type=int, default=2022)
    ap.add_argument("--threshold", type=float, default=0.25)
    a = ap.parse_args()
    df = pd.read_csv(a.features)
    d = M.usable(df)
    years = sorted(y for y in d.year.unique() if a.val_from <= y < a.test_from)
    cl = K.cluster_features(df, a.val_from, a.threshold)
    cols = K.kept(cl)
    rows = []
    for name, c in (("all features", None), ("one per cluster", cols)):
        t = C.table(C.evaluate(df, years, MODELS, cols=c))
        t = t.drop(index="baseline")
        rows.append(t.assign(feature_set=f"{name} ({len(c or M.FEATURES)})")[["feature_set", "top1", "top3", "mean_winner_rank", "logloss"]])
    cmp_ = pd.concat(rows).reset_index(names="model").sort_values(["model", "feature_set"])
    pf, _ = I.permutation(df, years, features=cols, repeats=3, group_repeats=0)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cl.to_csv(out / "feature_clusters.csv", index=False)
    pf.to_csv(out / "permutation_reduced.csv")
    text = "\n".join([
        "# Reduced feature set", "",
        f"Features clustered on Tours before {a.val_from} (|Spearman| > {1 - a.threshold:.2f} on average, average linkage), "
        f"one representative kept per cluster: {len(M.FEATURES)} -> {len(cols)} features.", "",
        "## Clusters with more than one feature", "", K.describe(cl), "",
        f"## Validation {years[0]}-{years[-1]}: all features vs one per cluster", "", "```",
        cmp_.round(3).to_string(index=False), "```", "",
        "## Permutation importance on the reduced set (log-loss worse by, when shuffled)", "", "```",
        pf[["group", "d_logloss", "d_rank"]].round(3).to_string(), "```", "",
        "With 14 winners, differences under about 0.1 in log-loss are noise."])
    (out / "reduced_features.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
