"""Do time gaps (warm-up races, last Grand Tour) and team-leader features improve Tour predictions?

    python gap_team_features.py     # needs grand_tour_features.csv (tour_features.py --all-grand-tours)
Validation years 2008-2021, Tour-only training, boosting and forest. Test years untouched.
Writes data/model/gap_team_features.md.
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
    sets = {"current best (cluster + warm-up + trend)": base, "+ time gaps": base + P.GAPS,
            "+ team leader": base + P.TEAM, "+ both": base + P.GAPS + P.TEAM}
    rows = []
    for model in ("gbm", "forest"):
        for name, cols in sets.items():
            r = P.run(pool, race_end, years, cols, trend=True, pooled=False, model=model)
            s = M.summarise(r)
            rows.append({"model": model, "features": name, "n_features": len(cols) + len(P.TREND), "top1": s["top1"],
                         "top3": s["top3"], "mean_winner_rank": s["mean_winner_rank"], "logloss": s["logloss"]})
            print(rows[-1], flush=True)
    text = "\n".join([
        "# Time gaps and team-leader features", "",
        f"Tour only, validation {years[0]}-{years[-1]} ({len(years)} Tours), each Tour predicted from earlier Tours. "
        f"Time gaps: {', '.join(P.GAPS)}. Team leader: {', '.join(P.TEAM)}.", "",
        "```", pd.DataFrame(rows).round(3).to_string(index=False), "```", "",
        "With 14 winners, differences under about 0.1 in log-loss are noise. Test years untouched."])
    (out / "gap_team_features.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
