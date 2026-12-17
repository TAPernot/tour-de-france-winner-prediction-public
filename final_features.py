"""Drop features with zero permutation importance, then validate again.

    python final_features.py   # needs data/model/permutation_reduced.csv from reduce_features.py
Writes data/model/final_features.txt and data/model/final_features.md.

Caution: the features are chosen with importance measured on the validation years, so the
validation score of the shortlist is a little optimistic. Only the test years are a clean check.
"""
import argparse
from pathlib import Path

import pandas as pd

from tof_pipeline import clusters as K
from tof_pipeline import compare as C
from tof_pipeline import model as M

MODELS = ["forest", "gbm", "logreg_C0.1"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default="data/clean/tour_features.csv")
    ap.add_argument("--out-dir", default="data/model")
    ap.add_argument("--val-from", type=int, default=2008)
    ap.add_argument("--test-from", type=int, default=2022)
    ap.add_argument("--min-importance", type=float, default=0.001, help="keep features whose log-loss rise when shuffled exceeds this")
    a = ap.parse_args()
    out = Path(a.out_dir)
    df = pd.read_csv(a.features)
    d = M.usable(df)
    years = sorted(y for y in d.year.unique() if a.val_from <= y < a.test_from)
    imp = pd.read_csv(out / "permutation_reduced.csv", index_col=0)
    kept50 = list(imp.index)
    final = imp.index[imp.d_logloss > a.min_importance].tolist()
    dropped = [c for c in kept50 if c not in final]
    rows = []
    for name, cols in (("all (70)", None), (f"one per cluster ({len(kept50)})", kept50), (f"final ({len(final)})", final)):
        t = C.table(C.evaluate(df, years, MODELS, cols=cols)).drop(index="baseline")
        rows.append(t.assign(feature_set=name)[["feature_set", "top1", "top3", "mean_winner_rank", "logloss"]])
    res = pd.concat(rows).reset_index(names="model").sort_values(["model", "feature_set"], key=lambda s: s if s.name == "model" else s.str.extract(r"\((\d+)\)")[0].astype(int), ascending=[True, False])
    (out / "final_features.txt").write_text("\n".join(final) + "\n", encoding="utf-8")
    text = "\n".join([
        "# Final feature set", "",
        f"Kept {len(final)} of {len(kept50)} cluster representatives: dropped those whose shuffling changed log-loss by "
        f"{a.min_importance} or less ({len(dropped)}).", "",
        "## Dropped", "", ", ".join(f"`{c}`" for c in dropped), "",
        "## Kept", "", ", ".join(f"`{c}`" for c in final), "",
        f"## Validation {years[0]}-{years[-1]}", "", "```", res.round(3).to_string(index=False), "```", "",
        "Caution: the shortlist was chosen with importance measured on these same years, so its score here is "
        "somewhat optimistic. The 2022+ test years have not been used for any of this."])
    (out / "final_features.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
