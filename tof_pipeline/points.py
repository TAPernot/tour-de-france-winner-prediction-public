"""Our own UCI-style points, computed from the results we collect.

Two steps:
  race_points_table  one row per scored result: a top-10 place in a race's
                     final result, or a stage win (Tour, Giro, Vuelta, week races)
  tour_form_table    per Tour starter: points from races that ended in the
                     365 days before that Tour's first stage, and the rank
                     those points give among every rider who scored

The scale lives in config.py (POINTS_TOP10, STAGE_WIN_POINTS). Only races in
config.RACE_CATEGORY count, and only their top 10, so these are a reduced
version of the official ranking: compare with uci_rankings_official.
"""
from __future__ import annotations

import pandas as pd

from . import config

POINT_COLS = ["race_id", "race_slug", "year", "date", "category", "source", "stage_id",
              "rank", "rider_id", "rider_name", "points"]


def _points_for(category: str, rank) -> float:
    scale = config.POINTS_TOP10.get(category, [])
    try:
        r = int(rank)
    except (TypeError, ValueError):
        return 0.0
    return float(scale[r - 1]) if 1 <= r <= len(scale) else 0.0


def race_points_table(results: pd.DataFrame, races: pd.DataFrame,
                      stage_wins: pd.DataFrame | None = None) -> pd.DataFrame:
    if races is None or races.empty:
        return pd.DataFrame(columns=POINT_COLS)
    r = races[["race_id", "start_date", "end_date"]].copy()
    r["race_date"] = pd.to_datetime(r["end_date"].fillna(r["start_date"]), errors="coerce")
    parts = []
    if results is not None and not results.empty:
        res = results[results["rank"].notna() & (results["rank"] <= 10)].copy()
        res["category"] = res["race_slug"].map(config.RACE_CATEGORY)
        res = res[res["category"].notna()]
        res["points"] = [_points_for(c, k) for c, k in zip(res["category"], res["rank"])]
        res = res.merge(r[["race_id", "race_date"]], on="race_id", how="left")
        res["date"] = res["race_date"]
        res["source"] = "result"
        res["stage_id"] = None
        parts.append(res)
    if stage_wins is not None and not stage_wins.empty:
        sw = stage_wins.copy()
        sw["category"] = sw["race_slug"].map(config.RACE_CATEGORY)
        sw["points"] = sw["category"].map(config.STAGE_WIN_POINTS)
        sw = sw[sw["points"].notna() & sw["rider_id"].notna()]
        sw = sw.merge(r[["race_id", "race_date"]], on="race_id", how="left")
        sw["date"] = pd.to_datetime(sw["date"], errors="coerce").fillna(sw["race_date"])
        sw["source"] = "stage_win"
        sw["rank"] = 1
        parts.append(sw)
    if not parts:
        return pd.DataFrame(columns=POINT_COLS)
    out = pd.concat([p[POINT_COLS] for p in parts], ignore_index=True)
    out = out[out["points"] > 0]
    out["date"] = pd.to_datetime(out["date"], errors="coerce").dt.date
    out["rank"] = pd.to_numeric(out["rank"], errors="coerce").astype("Int64")
    return out.sort_values(["date", "race_id", "source", "rank"]).reset_index(drop=True)


def tour_form_table(race_points: pd.DataFrame, races: pd.DataFrame,
                    startlists: pd.DataFrame) -> pd.DataFrame:
    """One row per Tour starter: rolling points before the Tour's first stage."""
    cols = ["race_id", "year", "rider_id", "points_12m", "points_rank_12m", "points_rank_in_field",
            "points_stage_races_12m", "points_one_day_12m", "points_stage_wins_12m",
            "n_scoring_results_12m", "window_start", "window_end"]
    if startlists is None or startlists.empty or races is None or races.empty:
        return pd.DataFrame(columns=cols)
    tours = races[races["is_target_race"]].copy()
    tours["start"] = pd.to_datetime(tours["start_date"], errors="coerce")
    rp = race_points.copy()
    rp["date"] = pd.to_datetime(rp["date"], errors="coerce")
    one_day = rp["category"].isin(["monument", "classic"])
    rp["bucket"] = "stage_races"
    rp.loc[one_day, "bucket"] = "one_day"
    rp.loc[rp["source"] == "stage_win", "bucket"] = "stage_wins"
    frames = []
    for t in tours.itertuples():
        field = startlists[startlists["race_id"] == t.race_id][["race_id", "year", "rider_id"]].copy()
        if field.empty or pd.isna(t.start):
            continue
        lo = t.start - pd.Timedelta(days=config.POINTS_WINDOW_DAYS)
        w = rp[(rp["date"] >= lo) & (rp["date"] < t.start)]
        tot = w.groupby("rider_id")["points"].sum()
        rank = tot.rank(ascending=False, method="min")
        by = w.pivot_table(index="rider_id", columns="bucket", values="points", aggfunc="sum")
        n = w.groupby("rider_id").size()
        f = field.copy()
        f["points_12m"] = f["rider_id"].map(tot).fillna(0.0)
        f["points_rank_12m"] = f["rider_id"].map(rank).astype("Int64")
        f["points_rank_in_field"] = f["points_12m"].rank(ascending=False, method="min").astype("Int64")
        for b in ("stage_races", "one_day", "stage_wins"):
            s = by[b] if b in by else pd.Series(dtype=float)
            f[f"points_{b}_12m"] = f["rider_id"].map(s).fillna(0.0)
        f["n_scoring_results_12m"] = f["rider_id"].map(n).fillna(0).astype(int)
        f["window_start"] = lo.date()
        f["window_end"] = (t.start - pd.Timedelta(days=1)).date()
        frames.append(f)
    if not frames:
        return pd.DataFrame(columns=cols)
    return pd.concat(frames, ignore_index=True)[cols].sort_values(
        ["year", "points_rank_in_field", "rider_id"]).reset_index(drop=True)


def season_points(race_points: pd.DataFrame) -> pd.DataFrame:
    """Calendar-year totals (for the comparison with the official ranking)."""
    if race_points.empty:
        return pd.DataFrame(columns=["year", "rider_id", "points", "rank"])
    s = race_points.groupby(["year", "rider_id"], as_index=False)["points"].sum()
    s["rank"] = s.groupby("year")["points"].rank(ascending=False, method="min")
    return s


def compare_with_official(race_points: pd.DataFrame, official: pd.DataFrame) -> pd.DataFrame:
    """Per season: how well our season points reproduce the official ranking.

    spearman: rank correlation between official points and ours, over the
    riders in Wikipedia's official table (10-25 per season).
    top10_overlap: how many of the official top 10 are in our top 10."""
    if official is None or official.empty or race_points.empty:
        return pd.DataFrame(columns=["year", "n_official", "spearman", "top10_overlap"])
    ours = season_points(race_points)
    rows = []
    for y, off in official.groupby("year"):
        mine = ours[ours["year"] == y].set_index("rider_id")
        if mine.empty:
            continue
        o = off.dropna(subset=["rider_id"]).copy()
        o["ours"] = o["rider_id"].map(mine["points"]).fillna(0.0)
        rho = o["points"].rank().corr(o["ours"].rank()) if len(o) > 2 else None
        top_off = set(o.nsmallest(10, "rank")["rider_id"])
        top_ours = set(mine.nsmallest(10, "rank").index)
        rows.append({"year": int(y), "n_official": len(o),
                     "spearman": round(float(rho), 3) if rho is not None and pd.notna(rho) else None,
                     "top10_overlap": len(top_off & top_ours)})
    return pd.DataFrame(rows)
