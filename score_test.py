"""Score the frozen recipe (model_recipe.json) on the test years. Run once.

    python score_test.py
Trains on Tours before the first test year, predicts each test Tour, writes data/model/test_result.md/.csv.
Refuses to run a second time (use --again only to reproduce the same numbers).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tof_pipeline import final as Fn
from tof_pipeline import model as M


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", default="data/clean/tour_features.csv")
    ap.add_argument("--out-dir", default="data/model")
    ap.add_argument("--again", action="store_true", help="re-run to reproduce; the recipe must not have changed")
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lock = out / "test_result.json"
    if lock.exists() and not a.again:
        raise SystemExit(f"{lock} exists: the test years were already scored once with this recipe. Use --again only to reproduce.")
    recipe = Fn.load_recipe()
    df = pd.read_csv(a.features)
    first = recipe["test_years_from"]
    train = Fn.training_rows(df, first)
    primary, forests = Fn.fit_primary(recipe, train), Fn.fit_forests(recipe, train)
    rows, tops = [], []
    for y in sorted(df.loc[(df.race_slug == "tour-de-france") & df.train_ok.astype(bool) & (df.year >= first), "year"].unique()):
        te = df[(df.race_slug == "tour-de-france") & (df.year == y) & df.train_ok.astype(bool)].reset_index(drop=True)
        p = Fn.predict_tour(recipe, primary, forests, te).set_index("rider_id")
        te = te.set_index("rider_id")
        win = te.index[te[M.TARGET] == 1][0]
        baseline = -te["stage_races_rank_in_field"].fillna(te["stage_races_rank_in_field"].max() + 1)
        for name, score in (("boosting", p["p_win"]), ("forest", p["p_win_forest"]), ("baseline", baseline)):
            s = M.tour_scores(te.reset_index(), score.reindex(te.index).to_numpy())
            if name == "baseline":
                s.update(logloss=np.nan, winner_prob=np.nan)
            rows.append({"year": int(y), "model": name, "winner": te.loc[win, "rider_name"], **s})
        for r in p.head(5).itertuples():
            tops.append({"year": int(y), "rank": r.predicted_rank, "rider": r.rider_name, "p_win": round(r.p_win, 3), "won": r.Index == win})
    res = pd.DataFrame(rows)
    summ = res.groupby("model").apply(lambda g: pd.Series(M.summarise(g)), include_groups=False).loc[["boosting", "forest", "baseline"]]
    res.to_csv(out / "test_result.csv", index=False)
    wide = res.pivot(index="year", columns="model", values="winner_rank").astype(int)
    text = "\n".join([
        "# Test result (frozen recipe, scored once)", "",
        f"Recipe: model_recipe.json. Trained on Tours before {first}; test Tours {int(res.year.min())}-{int(res.year.max())} "
        f"({res.year.nunique()} Tours, one winner each).", "",
        "```", summ[["tours", "top1", "top3", "top10", "mean_winner_rank", "median_winner_rank", "logloss", "podium_overlap"]].round(3).to_string(), "```", "",
        "Where the real winner finished in each model's ranking (1 = predicted winner):", "", "```", wide.to_string(), "```", "",
        "Top 5 predicted by the boosting model each year:", "", "```", pd.DataFrame(tops).to_string(index=False), "```", "",
        "Baseline = rank by stage-race points among the starters (no model). 5 Tours cannot separate models that differ by "
        "a few percentage points; the validation years (14 Tours) say the same."])
    (out / "test_result.md").write_text(text, encoding="utf-8")
    lock.write_text(json.dumps({"scored": True, "recipe": str(Fn.RECIPE_PATH.name), "years": [int(res.year.min()), int(res.year.max())]}))
    print(text)


if __name__ == "__main__":
    main()
