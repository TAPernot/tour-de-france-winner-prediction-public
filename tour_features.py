#!/usr/bin/env python3
"""Step 3: build the feature table `tour_features` from the database.

One row per rider per Tour, with features built only from information dated
before that Tour started, and the target (y_winner, y_top3, y_top10,
y_gc_rank) in separate columns. Before anything is written, the leakage check
deletes everything dated from a Tour's start onwards for a few Tours,
rebuilds their features, and requires identical values.

Run order:  collect_data.py  ->  build_db.py  ->  tour_features.py

Examples
--------
  python tour_features.py                        # data/tof.db -> data/clean/tour_features.csv
  python tour_features.py --check-years 2010 2024
  python tour_features.py --skip-leakage-check   # quicker, not recommended
  python tour_features.py --no-db-table          # CSV and report only
  python tour_features.py --all-grand-tours      # plus grand_tour_features.csv with the Giro and Vuelta

Outputs: data/clean/tour_features.csv, the table `tour_features` inside
data/tof.db, and data/clean/_feature_report.md (coverage and signal per feature).
"""
from __future__ import annotations

import argparse
import logging
import sqlite3
import sys
from pathlib import Path

from tof_pipeline import features

PROJECT_DIR = Path(__file__).resolve().parent
log = logging.getLogger("tof.features")


def pick_check_races(t, years: list[int] | None) -> list[str]:
    races = t["races"]
    tours = races[races["is_target_race"] & races["race_id"].isin(set(t["startlists"]["race_id"]))]
    tours = tours.sort_values("year")
    if years:
        return [r for r in tours["race_id"] if int(tours.set_index("race_id").loc[r, "year"]) in years]
    n = len(tours)
    idx = sorted({n // 4, n // 2, (3 * n) // 4, n - 1}) if n else []
    return [tours["race_id"].iloc[i] for i in idx]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db", type=Path, default=PROJECT_DIR / "data" / "tof.db")
    p.add_argument("--out-dir", type=Path, default=PROJECT_DIR / "data" / "clean")
    p.add_argument("--check-years", type=int, nargs="*", help="Tours for the leakage check (default: four spread over the data)")
    p.add_argument("--skip-leakage-check", action="store_true")
    p.add_argument("--all-grand-tours", action="store_true",
                   help="also build grand_tour_features: the same rows for the Giro and Vuelta (extra training races)")
    p.add_argument("--no-db-table", action="store_true", help="do not write the table into the database")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    if not args.db.exists():
        log.error("%s not found: run `python build_db.py` first", args.db)
        return 1

    t = features.load_tables(args.db)
    if not args.skip_leakage_check:
        ids = pick_check_races(t, args.check_years)
        if args.all_grand_tours:
            races = t["races"].set_index("race_id")
            for slug in features.OTHER_GRAND_TOURS:
                have = [r for r in races.index[races["race_slug"] == slug] if r in set(t["startlists"]["race_id"])
                        and races.loc[r, "start_date"] == races.loc[r, "start_date"]]
                ids += [have[len(have) // 3], have[(2 * len(have)) // 3]] if len(have) > 2 else []
        log.info("leakage check on %s", ", ".join(ids))
        problems = features.check_leakage(t, ids)
        if problems:
            for m in problems:
                log.error("%s", m)
            log.error("LEAKAGE: nothing written")
            return 1
        log.info("leakage check passed: features do not change when everything dated from the start onwards is removed")
    df = features.build_features(t)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv = args.out_dir / "tour_features.csv"
    df.to_csv(csv, index=False)
    log.info("wrote %s: %d rows, %d features", csv, len(df), len(features.FEATURE_COLUMNS))
    if not args.no_db_table:
        with sqlite3.connect(args.db) as con:
            df.to_sql("tour_features", con, if_exists="replace", index=False)
            con.execute("CREATE UNIQUE INDEX uq_tour_features ON tour_features (race_id, rider_id)")
        log.info("wrote table tour_features in %s", args.db)
    if args.all_grand_tours:
        gt = features.build_features(t, slugs=["tour-de-france", *features.OTHER_GRAND_TOURS])
        gt.to_csv(args.out_dir / "grand_tour_features.csv", index=False)
        log.info("wrote grand_tour_features.csv: %d rows in %d races", len(gt), gt["race_id"].nunique())
        if not args.no_db_table:
            with sqlite3.connect(args.db) as con:
                gt.to_sql("grand_tour_features", con, if_exists="replace", index=False)
                con.execute("CREATE UNIQUE INDEX uq_grand_tour_features ON grand_tour_features (race_id, rider_id)")
    (args.out_dir / "_feature_report.md").write_text(features.report(df), encoding="utf-8")
    tr = df[df["train_ok"]]
    log.info("training rows: %d in %d Tours, %d winners | report: %s", len(tr), tr["year"].nunique(),
             int(tr["y_winner"].sum()), args.out_dir / "_feature_report.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
