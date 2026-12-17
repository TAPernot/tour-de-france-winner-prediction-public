#!/usr/bin/env python3
"""Forecast a Tour de France winner with the frozen model.

  python predict.py --year 2027                 # upcoming Tour: needs its start list in tour_features.csv
  python predict.py --year 2024 --backtest      # replay a past Tour: model refitted on earlier Tours only

Before an upcoming Tour:  collect_data.py --upcoming 2027 -> build_db.py -> tour_features.py -> fit_final.py -> predict.py
Writes data/predictions/tour_<year>.csv and tour_<year>.md and prints the top of the table.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

from tof_pipeline import predict as P

PROJECT_DIR = Path(__file__).resolve().parent


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--backtest", action="store_true", help="replay a Tour that has been raced, using only earlier Tours")
    ap.add_argument("--features", type=Path, default=PROJECT_DIR / "data" / "clean" / "tour_features.csv")
    ap.add_argument("--model", type=Path, default=PROJECT_DIR / "data" / "model" / "final_model.joblib")
    ap.add_argument("--out-dir", type=Path, default=PROJECT_DIR / "data" / "predictions")
    ap.add_argument("--top", type=int, default=15)
    a = ap.parse_args(argv)
    if not a.features.exists():
        print(f"{a.features} not found: run tour_features.py first", file=sys.stderr)
        return 1
    df = pd.read_csv(a.features)
    bundle = None
    if not a.backtest:
        if not a.model.exists():
            print(f"{a.model} not found: run fit_final.py first", file=sys.stderr)
            return 1
        bundle = joblib.load(a.model)
    try:
        table, info = P.predict_year(df, a.year, bundle, a.backtest)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    a.out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_backtest" if a.backtest else ""
    table.to_csv(a.out_dir / f"tour_{a.year}{suffix}.csv", index=False)
    text = P.report(table, info, a.top)
    (a.out_dir / f"tour_{a.year}{suffix}.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
