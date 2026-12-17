"""Permutation importance and drop-one-group checks on the validation years.

    python importance_checks.py            # validation 2008-2021 (test years untouched)
Writes data/model/importance_checks.md plus CSVs.
"""
import argparse
import logging
from pathlib import Path

import pandas as pd

from tof_pipeline import importance as I
from tof_pipeline import model as M


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default="data/clean/tour_features.csv")
    ap.add_argument("--out-dir", default="data/model")
    ap.add_argument("--val-from", type=int, default=2008)
    ap.add_argument("--test-from", type=int, default=2022)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    df = pd.read_csv(a.features)
    d = M.usable(df)
    years = sorted(y for y in d.year.unique() if a.val_from <= y < a.test_from)
    pf, pg = I.permutation(df, years)
    dg, per_year = I.drop_group(df, years)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    text = I.report(pf, pg, dg, years)
    (out / "importance_checks.md").write_text(text, encoding="utf-8")
    pf.to_csv(out / "permutation_by_feature.csv")
    pg.to_csv(out / "permutation_by_group.csv")
    dg.to_csv(out / "drop_group.csv")
    print(text)


if __name__ == "__main__":
    main()
