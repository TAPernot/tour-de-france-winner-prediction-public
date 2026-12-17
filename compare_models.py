"""Compare random forest, logistic regression and gradient boosting by year.

    python compare_models.py            # validate 2008-2021, choose, then score 2022+ once
Writes data/model/model_comparison.md and scores_compared.csv
"""
import argparse
import logging
from pathlib import Path

import pandas as pd

from tof_pipeline import compare


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default="data/clean/tour_features.csv")
    ap.add_argument("--out-dir", default="data/model")
    ap.add_argument("--val-from", type=int, default=2008)
    ap.add_argument("--test-from", type=int, default=2022)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    r = compare.run(pd.read_csv(a.features), a.val_from, a.test_from, a.seed)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    text = compare.report(r)
    (out / "model_comparison.md").write_text(text, encoding="utf-8")
    pd.concat([r["val"].assign(split="validation"), r["test"].assign(split="test")]).to_csv(out / "scores_compared.csv", index=False)
    print(text)


if __name__ == "__main__":
    main()
