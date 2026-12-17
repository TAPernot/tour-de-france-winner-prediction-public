"""Does training on the Giro and Vuelta winners too, and the trend features, improve Tour predictions?

    python pooled_training.py     # needs grand_tour_features.csv (tour_features.py --all-grand-tours)
Validation years 2008-2021, predicting only the Tour. For each Tour, only races finished before it starts are used
for training. Writes data/model/pooled_training.md.
"""
import argparse
import sqlite3
from pathlib import Path

import pandas as pd

from tof_pipeline import model as M
from tof_pipeline import pooled as P

NEW = ["dauphine_rank", "suisse_rank", "prep_race_best_rank", "prep_race_win", "points_90d",
       "points_90d_share_of_field_best", "stage_races_margin"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", default="data/clean/grand_tour_features.csv")
    ap.add_argument("--db", default="data/tof.db")
    ap.add_argument("--out-dir", default="data/model")
    ap.add_argument("--val-from", type=int, default=2008)
    ap.add_argument("--test-from", type=int, default=2022)
    a = ap.parse_args()
    out = Path(a.out_dir)
    pool = pd.read_csv(a.pool, parse_dates=["tour_start"])
    with sqlite3.connect(a.db) as con:
        races = pd.read_sql("SELECT race_id, start_date, end_date FROM races", con, parse_dates=["start_date", "end_date"])
    race_end = races.set_index("race_id")["end_date"].fillna(races.set_index("race_id")["start_date"])
    tour = pool[(pool.race_slug == "tour-de-france") & pool.train_ok]
    years = sorted(y for y in tour.year.unique() if a.val_from <= y < a.test_from)
    base = pd.read_csv(out / "permutation_reduced.csv", index_col=0).index.tolist() + NEW
    variants = [("Tour only", False, False, 1.0), ("Tour only + trend features", True, False, 1.0),
                ("All Grand Tours", False, True, 1.0), ("All Grand Tours + trend", True, True, 1.0),
                ("All Grand Tours + trend, Giro/Vuelta weight 0.5", True, True, 0.5)]
    other = pool[pool.race_slug != "tour-de-france"]
    missing = [c for c in base if other[c].isna().mean() > 0.9]          # e.g. route and bib columns: Giro/Vuelta rows have none
    common = [c for c in base if c not in missing]
    variants.append(("All Grand Tours + trend, only features all three races have", True, True, 1.0))
    rows = []
    for model in ("gbm", "forest"):
        for name, trend, pooled, w in variants:
            cols = common if "only features" in name else base
            r = P.run(pool, race_end, years, cols, trend, pooled, w, model)
            s = M.summarise(r)
            rows.append({"model": model, "training": name, "train_winners_2021": int(r.n_train_winners.iloc[-1]),
                         "top1": s["top1"], "top3": s["top3"], "mean_winner_rank": s["mean_winner_rank"], "logloss": s["logloss"]})
            print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    text = "\n".join([
        "# Training on all Grand Tours, and trend features", "",
        f"Predicting the Tour only, validation {years[0]}-{years[-1]} ({len(years)} Tours). A Giro/Vuelta counts as training "
        "data for a Tour only if it finished before that Tour started. Features: the 57 cluster + warm-up features "
        "(+10 trend features where stated, + is_giro / is_vuelta when pooled). Boosting = depth 2, learning rate 0.1, 150 trees, "
        "leaf 20, L2 10; forest = average of 3 seeds.", "",
        "```", df.round(3).to_string(index=False), "```", "",
        f"Features dropped in the last variant because they are empty for over 90% of Giro and Vuelta rows: {', '.join(missing)}.", "",
        "With 14 winners, differences under about 0.1 in log-loss are noise. Test years untouched."])
    (out / "pooled_training.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
