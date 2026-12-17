"""Three experiments on the validation years (2008-2021). The test years are not touched.

    python improve_model.py
 1. new features (Dauphine, Tour de Suisse, 90-day points, margin) on top of the one-per-cluster set;
 2. softmax-per-Tour models vs per-rider classifiers;
 3. temperature calibration of the within-Tour probabilities (fitted on earlier validation years only).
Needs data/model/permutation_reduced.csv and final_features.txt (from reduce_features.py / final_features.py).
"""
import argparse
from pathlib import Path

import pandas as pd

from tof_pipeline import calibrate as K
from tof_pipeline import compare as C
from tof_pipeline import model as M

NEW = ["dauphine_rank", "suisse_rank", "prep_race_best_rank", "prep_race_win", "points_90d",
       "points_90d_share_of_field_best", "stage_races_margin"]
MODELS = ["forest", "gbm", "clogit_a100", "softmax_boost"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default="data/clean/tour_features.csv")
    ap.add_argument("--out-dir", default="data/model")
    ap.add_argument("--val-from", type=int, default=2008)
    ap.add_argument("--test-from", type=int, default=2022)
    ap.add_argument("--burn-in", type=int, default=4, help="validation years kept at T=1 before calibration starts")
    a = ap.parse_args()
    out = Path(a.out_dir)
    df = pd.read_csv(a.features)
    d = M.usable(df)
    years = sorted(y for y in d.year.unique() if a.val_from <= y < a.test_from)
    c50 = pd.read_csv(out / "permutation_reduced.csv", index_col=0).index.tolist()
    c22 = (out / "final_features.txt").read_text().split()
    sets = {"final (22)": c22, "one per cluster (50)": c50, f"50 + new ({len(c50) + len(NEW)})": c50 + NEW}
    rows = []
    for name, cols in sets.items():
        t = C.table(C.evaluate(df, years, MODELS, cols=cols)).drop(index="baseline")
        rows.append(t.assign(feature_set=name)[["feature_set", "top1", "top3", "mean_winner_rank", "logloss"]])
    cmp_ = pd.concat(rows).reset_index(names="model").sort_values(["model", "feature_set"])

    cal_rows = []
    for name in ("forest", "gbm", "clogit_a100"):
        r = K.calibrated_scores(K.out_of_time_probs(df, years, name, c50 + NEW), a.burn_in)
        r = r[r.index >= a.burn_in]
        cal_rows.append({"model": name, "years": f"{int(r.year.min())}-{int(r.year.max())}", "T_last": r["T"].iloc[-1],
                         "logloss_raw": r.logloss_raw.mean(), "logloss_calibrated": r.logloss_cal.mean()})
    cal = pd.DataFrame(cal_rows)
    text = "\n".join([
        "# Better features, softmax per Tour, calibration", "",
        f"Validation {years[0]}-{years[-1]}, each Tour predicted from earlier Tours only. Test years untouched.", "",
        "## Feature sets x models", "", "```", cmp_.round(3).to_string(index=False), "```", "",
        "'final (22)' was chosen with importance measured on these same years, so it is flattered; compare the "
        "50 with the 50 + new rows for the fair read on the new features.", "",
        "## Temperature calibration (log-loss before and after, years after the burn-in)", "", "```",
        cal.round(3).to_string(index=False), "```", "",
        "T < 1 sharpens the probabilities, T > 1 flattens them. Rank order, and so top-1 / top-3, is unchanged.", "",
        "With 14 winners, differences under about 0.1 in log-loss are noise."])
    (out / "improve_model.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
