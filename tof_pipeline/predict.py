"""Forecast one Tour with the frozen recipe.

Upcoming Tour (no result yet): uses the model fitted on every usable Tour (fit_final.py).
Past Tour: refuses by default, because the saved model has seen it. With backtest=True the recipe is refitted on Tours
before that year only, which is what the forecast would have been at the time (the features are already as of the start).
"""
from __future__ import annotations

import pandas as pd

from . import final as Fn
from . import model as M

SHOW = ["predicted_rank", "rider_name", "team_name", "win_probability", "stage_races_rank_in_field", "points_rank_in_field",
        "last_tour_rank", "best_rank_prev", "age_at_start"]


def tour_rows(df: pd.DataFrame, year: int) -> pd.DataFrame:
    t = df[(df["race_slug"] == "tour-de-france") & (df["year"] == year)]
    if t.empty:
        raise ValueError(f"no Tour de France start list for {year} in the features table: run collect_data.py --upcoming {year}, "
                         "build_db.py and tour_features.py first")
    return t.reset_index(drop=True)


def predict_year(df: pd.DataFrame, year: int, bundle: dict | None, backtest: bool = False) -> tuple[pd.DataFrame, dict]:
    """Returns (ranked table, info). bundle is the saved final model (not needed for backtest)."""
    recipe = bundle["recipe"] if bundle else Fn.load_recipe()
    te = tour_rows(df, year)
    raced = bool(te["gc_available"].astype(bool).any())
    if raced and not backtest:
        raise ValueError(f"the {year} Tour has already been raced, so the saved model has seen it: use backtest=True "
                         "(--backtest) to refit on Tours before it")
    if backtest:
        train = Fn.training_rows(df, year)
        primary, forests = Fn.fit_primary(recipe, train), []
        how = f"refitted on {len(train)} rows from Tours before {year}"
    else:
        primary, forests = bundle["primary"], []
        how = f"saved model trained on {bundle['n_rows']} rows, Tours {bundle['trained_on_years'][0]}-{bundle['trained_on_years'][1]}"
    p = Fn.predict_tour(recipe, primary, forests, te).rename(columns={"p_win": "win_probability"})
    extra = [c for c in SHOW if c in te.columns and c not in ("predicted_rank", "win_probability")]
    out = p[["predicted_rank", "rider_id", "win_probability"]].merge(te[["rider_id", *extra]], on="rider_id", how="left")
    out = out.sort_values("predicted_rank").reset_index(drop=True)
    if raced:
        out = out.merge(te[["rider_id", "y_gc_rank"]].rename(columns={"y_gc_rank": "actual_gc_rank"}), on="rider_id", how="left")
    info = {"year": year, "n_riders": len(out), "raced": raced, "how": how, "tour_start": str(te["tour_start"].iloc[0])[:10],
            "winner": out.loc[out["actual_gc_rank"] == 1, "rider_name"].iloc[0] if raced and (out["actual_gc_rank"] == 1).any() else None}
    return out, info


def report(table: pd.DataFrame, info: dict, top: int = 15) -> str:
    t = table.head(top).copy()
    t["win_probability"] = (t["win_probability"] * 100).round(1).astype(str) + "%"
    cols = [c for c in ["predicted_rank", "rider_name", "team_name", "win_probability", "actual_gc_rank", "stage_races_rank_in_field",
                        "last_tour_rank", "age_at_start"] if c in t.columns]
    lines = [f"# Tour de France {info['year']}: win probabilities", "",
             f"Start date {info['tour_start']}, {info['n_riders']} riders. Model: {info['how']}.", ""]
    if info["raced"]:
        lines += [f"This is a replay: the model saw only Tours before {info['year']}. Real winner: **{info['winner']}**.", ""]
    else:
        lines += ["Forecast made before the race. Probabilities sum to 100% over the start list; a changed start list (injuries, "
                  "late entries) changes them, so rerun when it is final.", ""]
    lines += ["```", t[cols].to_string(index=False), "```", "",
              "Win probability only: the recipe was built and tested for the winner, so there is no podium or top-10 forecast. "
              "Treat the probabilities as rough: 14 validation and 5 test winners are too few to show how well calibrated they are."]
    return "\n".join(lines)
