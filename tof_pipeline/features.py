"""Feature engineering: one row per Tour starter, built only from what was known
before that Tour started.

Input: the tables in data/tof.db (see db/schema.sql). Output: `tour_features`,
one row per rider per Tour, with the target next to the features.

Rule that keeps it honest ("as of" the Tour's first day): a feature for the
Tour of year Y may use
  - earlier Tours (year < Y) from tour_participation,
  - races and stage wins dated before the Tour's start_date and within the 365
    days before it,
  - the start list, route and climate normals (published before the race),
  - last season's official UCI ranking (year Y-1).
It never reads the outcome of its own Tour or anything dated on or after the
start. `check_leakage` proves that: it deletes everything dated from the start
onwards, rebuilds the features, and requires identical values.
"""
from __future__ import annotations

import logging
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, points

log = logging.getLogger("tof.features")

WINDOW = pd.Timedelta(days=config.POINTS_WINDOW_DAYS)
GRAND_TOURS = {"tour", "grand-tour"}
BASE_TABLES = ["races", "riders", "stages", "stage_weather", "startlists", "results",
               "tour_participation", "stage_wins", "uci_rankings_official"]
OUTCOME_COLS = ["gc_rank", "status", "left_on_stage", "gc_gap_s", "finished",
                "is_winner", "is_top3", "is_top10"]
KEYS = ["race_id", "rider_id"]

# ---------------------------------------------------------------------------
# Column catalogue: (column, type, group, description, how calculated, relation to the question)
# The data dictionary is generated from this, and a test checks it covers every column.
# ---------------------------------------------------------------------------
C = [
    ("race_id", "string", "key", "Tour edition", "", "Join key"),
    ("year", "int", "key", "Season", "", "Split train and test by year"),
    ("race_slug", "string", "key", "Race: tour-de-france, giro-d-italia or vuelta-a-espana", "races.race_slug", "Which Grand Tour the row is from (the default build has only the Tour)"),
    ("rider_id", "string", "key", "Rider", "", "Join key"),
    ("rider_name", "string", "key", "Rider's name as written", "", "Reading results"),
    ("tour_start", "date", "control", "First day of the Tour: the 'as of' date for every feature", "races.start_date", "Defines before the race"),
    ("gc_available", "bool", "control", "True when the Tour has been raced and its result is known (False for an upcoming Tour)", "tour_participation.gc_available", "Rows with False have no target"),
    ("title_annulled", "bool", "control", "True for the rank-1 rider of 1999-2005 (Armstrong's annulled wins)", "tour_participation.title_annulled", "Those labels are not official"),
    ("train_ok", "bool", "control", "True when the row has a usable target: the Tour is finished and the year is not 1999-2005", "gc_available and year not in 1999-2005", "Filter training rows with this"),
    ("y_winner", "bool", "target", "Won the Tour", "tour_participation.is_winner", "The question: who wins"),
    ("y_top3", "bool", "target", "Finished on the podium", "tour_participation.is_top3", "Softer target; 3x more positives"),
    ("y_top10", "bool", "target", "Finished in the top 10", "tour_participation.is_top10", "Softer target; 10x more positives"),
    ("y_gc_rank", "int", "target", "Final GC rank; empty for non-finishers", "tour_participation.gc_rank", "Regression or ranking target"),
    ("is_giro", "bool", "race", "The row is from the Giro d'Italia", "race_slug == giro-d-italia", "Lets a model trained on all Grand Tours tell them apart"),
    ("is_vuelta", "bool", "race", "The row is from the Vuelta a Espana", "race_slug == vuelta-a-espana", "Lets a model trained on all Grand Tours tell them apart"),
    # --- history of earlier Tours
    ("tours_prev", "int", "history", "Tours the rider started in earlier years (data starts 1990)", "Count of earlier tour_participation rows", "Experience; the first Tours in the data have no history"),
    ("is_tour_debutant", "bool", "history", "No earlier Tour in the data", "tours_prev == 0", "Debutants rarely win; empty history columns are not 'bad results'"),
    ("tours_finished_prev", "int", "history", "Earlier Tours finished", "Count of finished = true", "Durability"),
    ("tours_abandoned_prev", "int", "history", "Earlier Tours not finished (DNF, DNS, OTL, DSQ)", "Count of finished = false", "Durability, crash and illness history"),
    ("abandon_rate_prev", "float", "history", "Share of earlier Tours not finished", "tours_abandoned_prev / tours_prev", "Durability"),
    ("best_rank_prev", "float", "history", "Best GC rank in an earlier Tour", "min(gc_rank), earlier Tours", "Strongest history feature"),
    ("mean_rank_prev", "float", "history", "Mean GC rank over earlier Tours finished", "mean(gc_rank), earlier Tours", "Typical level"),
    ("last_tour_rank", "float", "history", "GC rank in the most recent earlier Tour (empty if not finished)", "gc_rank of the latest earlier Tour", "Current level"),
    ("years_since_last_tour", "float", "history", "Years since the most recent earlier Tour", "year - latest earlier year", "Comeback after a gap"),
    ("podiums_prev", "int", "history", "Earlier podium finishes", "count(gc_rank <= 3)", "Proven GC contender"),
    ("top10s_prev", "int", "history", "Earlier top-10 finishes", "count(gc_rank <= 10)", "Proven GC contender"),
    ("wins_prev", "int", "history", "Earlier wins (1999-2005 wins by Armstrong count: they were raced)", "count(gc_rank == 1)", "Proven winner"),
    ("best_gap_s_prev", "float", "history", "Smallest gap to the winner in an earlier Tour, seconds (top 10 only before 2012)", "min(gc_gap_s)", "How close the rider came"),
    ("is_defending_champion", "bool", "history", "Won the previous year's Tour", "gc_rank == 1 in year - 1", "Defending champions are favourites"),
    # --- form: our UCI-style points
    ("points_12m", "float", "form", "UCI-style points from races in the 365 days before the Tour", "points.tour_form_table", "Recent all-round form"),
    ("points_rank_12m", "float", "form", "Rank of points_12m among every rider who scored (empty = no points)", "points.tour_form_table", "Stand-in for the UCI ranking position"),
    ("points_rank_in_field", "int", "form", "Rank of points_12m among this Tour's starters", "points.tour_form_table", "Who the favourites are in this field"),
    ("points_share_of_field_best", "float", "form", "points_12m as a share of the best starter's points", "points_12m / max in the field", "Comparable across years, unlike raw points"),
    ("points_stage_races_12m", "float", "form", "Points from Tour, Giro, Vuelta and week-race classifications", "points.tour_form_table", "GC ability"),
    ("stage_races_rank_in_field", "float", "form", "Rank of points_stage_races_12m among this Tour's starters", "rank, descending, ties share the best", "GC favourites in this field"),
    ("stage_races_share_of_field_best", "float", "form", "points_stage_races_12m as a share of the best starter's", "points_stage_races_12m / max in the field", "Comparable across years"),
    ("points_one_day_12m", "float", "form", "Points from monuments and classics", "points.tour_form_table", "Puncheur / classics profile"),
    ("points_stage_wins_12m", "float", "form", "Points from stage wins", "points.tour_form_table", "Stage hunter or GC rider"),
    ("n_scoring_results_12m", "int", "form", "Number of scored results", "points.tour_form_table", "Consistency"),
    ("points_90d", "float", "form", "UCI-style points from races in the 90 days before the Tour", "sum of race_points dated in [start - 90 days, start)", "Form right before the start (the Dauphine / Suisse period)"),
    ("points_90d_share_of_field_best", "float", "form", "points_90d as a share of the best starter's", "points_90d / max in the field", "Comparable across years"),
    ("stage_races_margin", "float", "form", "Own stage-race points minus the best other starter's, divided by the field's best", "(own - best of the others) / best", "Positive = clear favourite on points, negative = chasing; says how dominant the leader is"),
    ("stage_races_points_prev_year", "float", "trend", "Stage-race points from the year before the 12-month window (days 365-730 before the start)", "sum of race_points, stage-race buckets, in [start - 730, start - 365)", "Level a year ago, to see direction"),
    ("stage_races_points_change", "float", "trend", "stage_races points now minus a year earlier", "points_stage_races_12m - stage_races_points_prev_year", "Rising rider: positive; declining: negative"),
    ("stage_races_share_prev_year", "float", "trend", "Last year's stage-race points as a share of the best starter's last-year points", "prev-year points / max over this field", "Comparable across years"),
    ("stage_races_share_change", "float", "trend", "stage_races_share_of_field_best now minus a year earlier", "difference of the two shares", "Breakout: a rider moving up the field"),
    ("gt_starts_career", "int", "trend", "Grand Tours (Tour, Giro, Vuelta) started before this race (data starts 1989-90)", "count of results rows, earlier GTs", "Experience; breakout riders have few"),
    ("is_gt_debutant", "bool", "trend", "No earlier Grand Tour in the data", "gt_starts_career == 0", "A first Grand Tour is rarely won"),
    ("best_gt_rank_career", "float", "trend", "Best final rank in any earlier Grand Tour", "min(rank)", "Proven three-week ability"),
    ("n_gt_top10_career", "int", "trend", "Top-10 finishes in earlier Grand Tours", "count", "Proven GC contender"),
    ("best_gt_rank_prev_year", "float", "trend", "Best Grand Tour rank in the year before the 12-month window", "min(rank), days 365-730 before", "Level a year ago"),
    ("gt_rank_improvement", "float", "trend", "Best Grand Tour rank a year ago minus now (positive = moved up)", "best_gt_rank_prev_year - best_gt_rank_12m", "Rising GC rider"),
    # --- recent results
    ("gt_entries_12m", "int", "results", "Grand Tours (Tour, Giro, Vuelta) entered in the 365 days before", "count of results rows", "Racing load and experience"),
    ("gt_abandons_12m", "int", "results", "Of those, not finished (DNF, DNS, OTL)", "count", "Injury / illness proxy: recent abandon"),
    ("best_gt_rank_12m", "float", "results", "Best Grand Tour GC rank in the window", "min(rank)", "Recent 3-week racing level"),
    ("best_giro_rank_12m", "float", "results", "Rank in the Giro in the window (empty if not ridden or not finished)", "min(rank), giro", "Giro-Tour double"),
    ("best_vuelta_rank_12m", "float", "results", "Rank in the Vuelta in the window", "min(rank), vuelta", "Late-season form"),
    ("best_week_race_rank_12m", "float", "results", "Best rank in a week-long stage race (top 10 only)", "min(rank)", "Pre-Tour form"),
    ("week_race_podiums_12m", "int", "results", "Podiums in week-long stage races", "count(rank <= 3)", "Pre-Tour form"),
    ("week_race_wins_12m", "int", "results", "Wins in week-long stage races", "count(rank == 1)", "Pre-Tour form"),
    ("best_classic_rank_12m", "float", "results", "Best rank in a monument or classic (top 10 only)", "min(rank)", "One-day ability"),
    ("n_classic_top10_12m", "int", "results", "Top-10 finishes in monuments and classics", "count", "One-day ability"),
    ("n_monument_top10_12m", "int", "results", "Top-10 finishes in the five monuments", "count", "One-day ability"),
    ("dauphine_rank", "float", "results", "Final rank in this season's Criterium du Dauphine (top 10 only; empty = not top 10 or not ridden)", "min(rank), dauphine, in the window", "The main Tour warm-up: climbers' form in June"),
    ("suisse_rank", "float", "results", "Final rank in this season's Tour de Suisse (top 10 only)", "min(rank), tour-de-suisse, in the window", "The second Tour warm-up"),
    ("prep_race_best_rank", "float", "results", "Better of dauphine_rank and suisse_rank", "min of the two", "Rode a warm-up race well"),
    ("prep_race_win", "bool", "results", "Won the Dauphine or the Tour de Suisse", "prep_race_best_rank == 1", "A warm-up win is a strong signal of peak form"),
    ("dauphine_gap_s", "float", "results", "Time gap in this season's Dauphine, seconds: behind the winner, or minus the winning margin for the winner (top 10 only)", "gap_s; for rank 1: minus the second's gap", "How strong the warm-up form was, not just the rank"),
    ("suisse_gap_s", "float", "results", "Same for the Tour de Suisse", "as dauphine_gap_s", "How strong the warm-up form was"),
    ("week_race_best_gap_s_12m", "float", "results", "Best signed time gap over all week-long stage races in the window (lower = better, negative = won by that margin)", "min over week races", "Time-based form in stage races, not just rank"),
    ("best_gt_gap_s_12m", "float", "results", "Best signed time gap in a Grand Tour in the window (negative = won by that margin)", "min over Tour, Giro, Vuelta", "How close the rider got to the best, not just the rank"),
    ("wins_stage_12m", "int", "results", "Stage wins in the window (Tour, Giro, Vuelta, week races)", "count of stage_wins", "Winning ability"),
    ("wins_mountain_12m", "int", "results", "Stage wins on mountain stages", "count", "Climbing ability"),
    ("wins_itt_12m", "int", "results", "Stage wins in individual time trials", "count", "Time-trial ability"),
    ("wins_hilly_12m", "int", "results", "Stage wins on hilly stages", "count", "Punch"),
    ("wins_flat_12m", "int", "results", "Stage wins on flat stages", "count", "Sprinter marker: sprinters rarely win the Tour"),
    ("wins_gt_stage_12m", "int", "results", "Stage wins in Grand Tours (Tour, Giro, Vuelta)", "count", "Quality of stage wins"),
    # --- official ranking
    ("uci_rank_prev_season", "float", "official", "Official season-end UCI rank of the previous season (published top 10-25, 2005-2018)", "uci_rankings_official, year - 1", "Official view of who is good"),
    ("uci_table_published", "bool", "official", "An official table exists for the previous season", "year - 1 in uci_rankings_official.year", "Tells 'unranked' from 'no data'; false for 2005 and 2020+"),
    # --- rider profile
    ("age_at_start", "float", "profile", "Age in years on the Tour's first day", "(tour_start - birthdate) / 365.25; start-list age if no birth date", "Winners peak around 25-32"),
    ("height_m", "float", "profile", "Height (today's value)", "riders.height_m", "Climber vs time-triallist build"),
    ("weight_kg", "float", "profile", "Weight (today's value)", "riders.weight_kg", "Climbing ability"),
    ("bmi", "float", "profile", "Body mass index", "weight_kg / height_m^2", "Climbing ability"),
    ("body_data_known", "bool", "profile", "Both height and weight are known", "", "Missing body data is not random: it is sparse for lesser-known riders"),
    ("is_team_leader_bib", "bool", "profile", "Bib number ends in 1 (the team's designated leader)", "bib_number % 10 == 1", "Team works for this rider"),
    # --- team strength
    ("team_n_riders", "int", "team", "Starters from the rider's team in this Tour", "count by race and team", "Team size"),
    ("team_points_12m_teammates", "float", "team", "Sum of teammates' points_12m", "team sum - own", "Support quality"),
    ("team_best_teammate_points", "float", "team", "Points of the best teammate (empty if no teammates)", "max over teammates", "A stronger co-leader takes the team's focus"),
    ("rider_rank_in_team", "float", "team", "Rank of own points_12m within the team (1 = best)", "rank, descending, ties share the best", "Who the team leader probably is"),
    ("is_team_top_scorer", "bool", "team", "Highest points_12m in the team, with points", "rider_rank_in_team == 1 and points_12m > 0", "Leader marker that does not depend on bib numbers"),
    ("share_of_team_points", "float", "team", "Own points_12m as a share of the team's total", "own / team sum (0 if the team has none)", "Leader marker"),
    ("team_n_teammates_prev_top10", "int", "team", "Teammates with an earlier Tour top-10 finish", "count over teammates of top10s_prev > 0", "Support in the mountains"),
    ("rider_rank_in_team_stage_races", "float", "team", "Rank of own stage-race points within the team (1 = best)", "rank, descending, ties share the best", "Leader by GC points, not all points"),
    ("team_lead_margin", "float", "team", "(own stage-race points - best teammate's) / the field's best; no teammates: own / field best", "see description", "Positive: the team's clear leader; near zero: co-leaders; negative: a helper"),
    ("team_n_co_leaders", "int", "team", "Teammates whose stage-race points are at least half the field's best", "count over teammates of stage_races_share_of_field_best >= 0.5", "Several leaders share the team's work"),
    ("team_n_gt_top10_teammates", "int", "team", "Teammates with a Grand Tour top-10 in their career", "count over teammates of n_gt_top10_career > 0", "Depth of GC talent in the team"),
    ("team_n_gt_winner_teammates", "int", "team", "Teammates who won a Grand Tour before", "count over teammates of best_gt_rank_career == 1", "A former winner on the team"),
    ("team_rank_gt_career", "float", "team", "Rank of own best career Grand Tour rank within the team (1 = best)", "rank, ascending, ties share the best", "Team hierarchy by track record"),
    ("bib_rank_in_team", "float", "team", "Rank of the bib number within the team (1 = lowest number)", "rank of bib_number within the team; Tour only", "Teams give the leader the first number"),
    # --- route and climate (same for every rider in a Tour)
    ("n_starters", "int", "route", "Riders on the start list", "count", "Field size"),
    ("route_n_stages", "int", "route", "Stages including prologue", "count of stages", "Route"),
    ("route_total_km", "float", "route", "Total distance", "sum of distance_km", "Route"),
    ("route_n_mountain_stages", "int", "route", "Mountain stages", "count stage_type = mountain", "Climbers' Tours"),
    ("route_n_hilly_stages", "int", "route", "Hilly stages", "count", "Route"),
    ("route_n_flat_stages", "int", "route", "Flat stages", "count", "Sprinters' Tours"),
    ("route_itt_km", "float", "route", "Individual time trial distance", "sum", "Time-triallists' Tours"),
    ("route_ttt_km", "float", "route", "Team time trial distance", "sum", "Team strength matters more"),
    ("route_n_hot_stages", "int", "route", "Stages whose finish normally reaches 30 C or more that month", "count clim_t_max_c >= 30", "Heat: some riders cope badly, abandon risk"),
    ("route_mean_clim_t_max_c", "float", "route", "Mean normal maximum temperature over the finishes, deg C", "mean", "Heat"),
    ("route_mean_clim_precip_mm_day", "float", "route", "Mean normal daily rainfall over the finishes", "mean", "Wet descents and crashes"),
    ("route_flat_stage_clim_wind_max_kmh", "float", "route", "Mean normal maximum wind on flat-stage finishes, km/h", "mean", "Crosswinds split the field"),
    # --- rider x route
    ("fit_mountain", "float", "fit", "Mountain stage wins in the window x mountain stages in this Tour", "wins_mountain_12m * route_n_mountain_stages", "Climber on a climbers' Tour"),
    ("fit_itt", "float", "fit", "Time-trial wins in the window x time-trial km in this Tour", "wins_itt_12m * route_itt_km", "Time-triallist on a time-trial Tour"),
]
COLUMNS = [c[0] for c in C]
GROUP = {c[0]: c[2] for c in C}
FEATURE_COLUMNS = [c[0] for c in C if c[2] not in ("key", "control", "target")]
TARGET_COLUMNS = [c[0] for c in C if c[2] == "target"]
AVAILABILITY = {"key": "key", "control": "metadata", "target": "target"}   # everything else: pre-race


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------
def load_tables(db_path: Path) -> dict[str, pd.DataFrame]:
    """The base tables from data/tof.db, with dates parsed."""
    con = sqlite3.connect(db_path)
    try:
        t = {name: pd.read_sql(f"SELECT * FROM {name}", con) for name in BASE_TABLES}
    finally:
        con.close()
    return _prepare(t)


OTHER_GRAND_TOURS = ["giro-d-italia", "vuelta-a-espana"]


def add_other_grand_tours(t: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Start lists and participation rows for the Giro and Vuelta, built from their full results
    (every starter is listed, abandons included). The Tour's own tables are not touched.
    Everything here is published before the race except the outcome columns, which truncate_to_before blanks."""
    res, races = t["results"], t["races"]
    ok = races[races["race_slug"].isin(OTHER_GRAND_TOURS) & (races["results_coverage"] == "full")]["race_id"]
    need = ["race_id", "year", "rider_id", "rider_name", "name_key", "nationality", "team_name", "rank", "status",
            "left_on_stage", "gap_s"]
    r = res[res["race_id"].isin(set(ok))].reindex(columns=need)
    if r.empty:
        return t
    sl = r[["race_id", "year", "rider_id", "rider_name", "name_key", "nationality", "team_name"]].copy()
    sl["is_team_leader_bib"] = np.nan
    sl["bib_number"] = np.nan
    sl["age"] = np.nan
    tp = pd.DataFrame({
        "race_id": r["race_id"], "year": r["year"], "rider_id": r["rider_id"], "rider_name": r["rider_name"],
        "name_key": r["name_key"], "team_name": r["team_name"], "gc_rank": r["rank"], "status": r["status"],
        "left_on_stage": r["left_on_stage"], "gc_gap_s": r["gap_s"], "gc_available": 1,
        "finished": (r["status"] == "finished").astype(int), "is_winner": (r["rank"] == 1).astype(int),
        "is_top3": (r["rank"] <= 3).astype(int), "is_top10": (r["rank"] <= 10).astype(int), "title_annulled": 0})
    t = dict(t)
    t["startlists"] = pd.concat([t["startlists"], sl], ignore_index=True)
    t["tour_participation"] = pd.concat([t["tour_participation"], tp], ignore_index=True)
    return t


def _prepare(t: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    t = {k: v.copy() for k, v in t.items()}
    t = add_other_grand_tours(t)
    t["races"]["is_target_race"] = t["races"]["is_target_race"].astype(bool)
    for table, cols in {"races": ["start_date", "end_date"], "stage_wins": ["date"],
                        "riders": ["birthdate"], "stages": ["date"]}.items():
        for c in cols:
            t[table][c] = pd.to_datetime(t[table][c], errors="coerce")
    return t


# ---------------------------------------------------------------------------
# the builder
# ---------------------------------------------------------------------------
def _history(cur: pd.DataFrame, tp: pd.DataFrame) -> pd.DataFrame:
    """Earlier editions of the same race (the Tour for a Tour row, the Giro for a Giro row)."""
    prev = tp[["rider_id", "race_slug", "year", "gc_rank", "gc_gap_s", "finished"]].rename(
        columns={"year": "py", "gc_rank": "p_rank", "gc_gap_s": "p_gap", "finished": "p_fin"})
    h = cur[KEYS + ["year", "race_slug"]].merge(prev, on=["rider_id", "race_slug"])
    h = h[h["py"] < h["year"]].copy()
    h["fin"] = h["p_fin"] == 1
    h["aband"] = h["p_fin"] == 0
    h["podium"] = h["p_rank"] <= 3
    h["top10"] = h["p_rank"] <= 10
    h["win"] = h["p_rank"] == 1
    g = h.groupby(KEYS)
    out = g.agg(tours_prev=("py", "size"), tours_finished_prev=("fin", "sum"),
                tours_abandoned_prev=("aband", "sum"), best_rank_prev=("p_rank", "min"),
                mean_rank_prev=("p_rank", "mean"), podiums_prev=("podium", "sum"),
                top10s_prev=("top10", "sum"), wins_prev=("win", "sum"),
                best_gap_s_prev=("p_gap", "min"), last_year=("py", "max"))
    last = h.sort_values("py").groupby(KEYS).tail(1).set_index(KEYS)["p_rank"].rename("last_tour_rank")
    defending = h[(h["py"] == h["year"] - 1) & (h["p_rank"] == 1)].groupby(KEYS).size().rename("defending")
    return out.join(last).join(defending).reset_index()


def _window(cur: pd.DataFrame, other: pd.DataFrame, date_col: str) -> pd.DataFrame:
    """Rows of `other` (by rider) dated before the Tour's start and within the window."""
    w = cur[KEYS + ["tour_start"]].merge(other, on="rider_id")
    return w[(w[date_col] < w["tour_start"]) & (w[date_col] >= w["tour_start"] - WINDOW)].copy()


def signed_gaps(results: pd.DataFrame) -> pd.Series:
    """Time gap in seconds behind the winner; for the winner, minus the second place's gap (the winning margin)."""
    gap = results["gap_s"] if "gap_s" in results.columns else pd.Series(np.nan, index=results.index)
    second = results[results["rank"] == 2].groupby("race_id")["gap_s"].min() if "gap_s" in results.columns else pd.Series(dtype=float)
    margin = -results["race_id"].map(second).fillna(0.0) + 0.0         # + 0.0 turns -0.0 into 0.0
    return gap.where(results["rank"] != 1, margin)


def _recent_results(cur: pd.DataFrame, results: pd.DataFrame, races: pd.DataFrame) -> pd.DataFrame:
    results = results.assign(sgap=signed_gaps(results))
    rs = results.merge(races[["race_id", "race_category", "start_date", "end_date"]], on="race_id", how="left")
    rs["rdate"] = rs["end_date"].fillna(rs["start_date"])
    w = _window(cur, rs[["rider_id", "race_slug", "race_category", "rank", "status", "sgap", "rdate"]], "rdate")
    cat, slug, rank = w["race_category"], w["race_slug"], w["rank"]
    is_gt = cat.isin(GRAND_TOURS)
    week = cat == "week-race"
    classic = cat.isin(["monument", "classic"])
    w["gt_entry"] = is_gt
    w["gt_abandon"] = is_gt & w["status"].isin(["DNF", "DNS", "OTL"])
    w["gt_rank"] = rank.where(is_gt)
    w["giro_rank"] = rank.where(slug == "giro-d-italia")
    w["vuelta_rank"] = rank.where(slug == "vuelta-a-espana")
    w["week_rank"] = rank.where(week)
    w["week_podium"] = week & (rank <= 3)
    w["week_win"] = week & (rank == 1)
    w["classic_rank"] = rank.where(classic)
    w["classic_top10"] = classic & (rank <= 10)
    w["monument_top10"] = (cat == "monument") & (rank <= 10)
    w["dauphine_gap"] = w["sgap"].where(slug == "dauphine")
    w["suisse_gap"] = w["sgap"].where(slug == "tour-de-suisse")
    w["week_gap"] = w["sgap"].where(week)
    w["gt_gap"] = w["sgap"].where(is_gt)
    w["dauphine_rank"] = rank.where(slug == "dauphine")
    w["suisse_rank"] = rank.where(slug == "tour-de-suisse")
    return w.groupby(KEYS).agg(
        dauphine_rank=("dauphine_rank", "min"), suisse_rank=("suisse_rank", "min"),
        dauphine_gap_s=("dauphine_gap", "min"), suisse_gap_s=("suisse_gap", "min"),
        week_race_best_gap_s_12m=("week_gap", "min"), best_gt_gap_s_12m=("gt_gap", "min"),
        gt_entries_12m=("gt_entry", "sum"), gt_abandons_12m=("gt_abandon", "sum"),
        best_gt_rank_12m=("gt_rank", "min"), best_giro_rank_12m=("giro_rank", "min"),
        best_vuelta_rank_12m=("vuelta_rank", "min"), best_week_race_rank_12m=("week_rank", "min"),
        week_race_podiums_12m=("week_podium", "sum"), week_race_wins_12m=("week_win", "sum"),
        best_classic_rank_12m=("classic_rank", "min"), n_classic_top10_12m=("classic_top10", "sum"),
        n_monument_top10_12m=("monument_top10", "sum")).reset_index()


def _recent_points(cur: pd.DataFrame, rp: pd.DataFrame, days: int = 90) -> pd.DataFrame:
    """UCI-style points dated in the `days` before each Tour's start."""
    r = rp[["rider_id", "date", "points"]].copy()
    r["date"] = pd.to_datetime(r["date"], errors="coerce")
    w = cur[KEYS + ["tour_start"]].merge(r, on="rider_id")
    w = w[(w["date"] < w["tour_start"]) & (w["date"] >= w["tour_start"] - pd.Timedelta(days=days))]
    return w.groupby(KEYS)["points"].sum().rename(f"points_{days}d").reset_index()


def _gt_career(cur: pd.DataFrame, results: pd.DataFrame, races: pd.DataFrame) -> pd.DataFrame:
    """Grand Tour record before the start: whole career in the data, and the year before the 12-month window."""
    gt = races[races["race_category"].isin(GRAND_TOURS)][["race_id", "start_date", "end_date"]]
    r = results[["race_id", "rider_id", "rank"]].merge(gt, on="race_id")
    r["rdate"] = r["end_date"].fillna(r["start_date"])
    w = cur[KEYS + ["tour_start"]].merge(r[["rider_id", "rank", "rdate"]], on="rider_id")
    w = w[w["rdate"] < w["tour_start"]]
    w["top10"] = w["rank"] <= 10
    career = w.groupby(KEYS).agg(gt_starts_career=("rdate", "size"), best_gt_rank_career=("rank", "min"),
                                 n_gt_top10_career=("top10", "sum")).reset_index()
    old = w[(w["rdate"] < w["tour_start"] - WINDOW) & (w["rdate"] >= w["tour_start"] - 2 * WINDOW)]
    prev = old.groupby(KEYS)["rank"].min().rename("best_gt_rank_prev_year").reset_index()
    return career.merge(prev, on=KEYS, how="outer")


def _prev_year_points(cur: pd.DataFrame, rp: pd.DataFrame) -> pd.DataFrame:
    """Stage-race points from the year before the 12-month window (a year earlier, for direction)."""
    r = rp[~rp["category"].isin(["monument", "classic"]) & (rp["source"] != "stage_win")][["rider_id", "date", "points"]].copy()
    r["date"] = pd.to_datetime(r["date"], errors="coerce")
    w = cur[KEYS + ["tour_start"]].merge(r, on="rider_id")
    w = w[(w["date"] < w["tour_start"] - WINDOW) & (w["date"] >= w["tour_start"] - 2 * WINDOW)]
    return w.groupby(KEYS)["points"].sum().rename("stage_races_points_prev_year").reset_index()


def _recent_stage_wins(cur: pd.DataFrame, sw: pd.DataFrame, race_end: pd.Series) -> pd.DataFrame:
    sw = sw[["rider_id", "race_slug", "date", "race_id", "stage_type"]].copy()
    sw["sdate"] = sw["date"].fillna(sw["race_id"].map(race_end))
    w = _window(cur, sw[["rider_id", "race_slug", "stage_type", "sdate"]], "sdate")
    w["win"] = True
    w["mountain"] = w["stage_type"] == "mountain"
    w["itt"] = w["stage_type"] == "individual_time_trial"
    w["hilly"] = w["stage_type"] == "hilly"
    w["flat"] = w["stage_type"] == "flat"
    w["gt"] = w["race_slug"].map(config.RACE_CATEGORY).isin(GRAND_TOURS)
    return w.groupby(KEYS).agg(wins_stage_12m=("win", "sum"), wins_mountain_12m=("mountain", "sum"),
                               wins_itt_12m=("itt", "sum"), wins_hilly_12m=("hilly", "sum"),
                               wins_flat_12m=("flat", "sum"), wins_gt_stage_12m=("gt", "sum")).reset_index()


def _route(stages: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    s = stages.merge(weather[["stage_id", "clim_t_max_c", "clim_precip_mm_day", "clim_wind_max_kmh"]],
                     on="stage_id", how="left")
    st = s["stage_type"]
    s["mtn"] = st == "mountain"
    s["hilly"] = st == "hilly"
    s["flat"] = st == "flat"
    s["itt_km"] = s["distance_km"].where(st == "individual_time_trial", 0.0)
    s["ttt_km"] = s["distance_km"].where(st == "team_time_trial", 0.0)
    s["hot"] = s["clim_t_max_c"] >= 30
    s["flat_wind"] = s["clim_wind_max_kmh"].where(s["flat"])
    return s.groupby("race_id").agg(
        route_n_stages=("stage_id", "size"), route_total_km=("distance_km", "sum"),
        route_n_mountain_stages=("mtn", "sum"), route_n_hilly_stages=("hilly", "sum"),
        route_n_flat_stages=("flat", "sum"), route_itt_km=("itt_km", "sum"), route_ttt_km=("ttt_km", "sum"),
        route_n_hot_stages=("hot", "sum"), route_mean_clim_t_max_c=("clim_t_max_c", "mean"),
        route_mean_clim_precip_mm_day=("clim_precip_mm_day", "mean"),
        route_flat_stage_clim_wind_max_kmh=("flat_wind", "mean")).reset_index()


def build_features(t: dict[str, pd.DataFrame], race_ids: list[str] | None = None,
                   slugs: list[str] | None = None) -> pd.DataFrame:
    """One row per starter for every Tour (default), or for the races in `slugs` (e.g. all three Grand Tours),
    or for just `race_ids`. t: the base tables, see load_tables. Races without a start date are skipped."""
    races = t["races"]
    if race_ids is not None:
        ids = set(race_ids)
    elif slugs is not None:
        ids = set(races[races["race_slug"].isin(slugs)]["race_id"])
    else:
        ids = set(races[races["is_target_race"]]["race_id"])
    ids = ids & set(races.loc[races["start_date"].notna(), "race_id"])
    races_t = races.assign(is_target_race=races["race_id"].isin(ids))      # which races the points table covers
    slug_of = races.set_index("race_id")["race_slug"]
    start = races.set_index("race_id")["start_date"]
    end = races.set_index("race_id")["end_date"].fillna(start)

    sl = t["startlists"]
    sl = sl[sl["race_id"].isin(ids)]
    cur = sl[["race_id", "year", "rider_id", "rider_name", "team_name", "bib_number",
              "is_team_leader_bib", "age"]].copy()
    cur["tour_start"] = cur["race_id"].map(start)
    cur["race_slug"] = cur["race_id"].map(slug_of)
    tp = t["tour_participation"].assign(race_slug=lambda d: d["race_id"].map(slug_of))
    cur = cur.merge(tp[KEYS + ["gc_available", "title_annulled", "gc_rank", "is_winner", "is_top3", "is_top10"]],
                    on=KEYS, how="left")

    # 1. earlier Tours
    cur = cur.merge(_history(cur, tp), on=KEYS, how="left")
    for c in ("tours_prev", "tours_finished_prev", "tours_abandoned_prev", "podiums_prev", "top10s_prev", "wins_prev"):
        cur[c] = cur[c].fillna(0).astype(int)
    cur["is_tour_debutant"] = cur["tours_prev"] == 0
    cur["abandon_rate_prev"] = (cur["tours_abandoned_prev"] / cur["tours_prev"]).where(cur["tours_prev"] > 0)
    cur["years_since_last_tour"] = cur["year"] - cur["last_year"]
    cur["is_defending_champion"] = cur["defending"].notna()

    # 2. form: our UCI-style points over the 365 days before the start
    rp = points.race_points_table(t["results"], races, t["stage_wins"])
    form = points.tour_form_table(rp, races_t, sl)
    keep = ["points_12m", "points_rank_12m", "points_rank_in_field", "points_stage_races_12m",
            "points_one_day_12m", "points_stage_wins_12m", "n_scoring_results_12m"]
    cur = cur.merge(form[KEYS + keep], on=KEYS, how="left")
    by_race = cur.groupby("race_id")
    cur["n_starters"] = by_race["rider_id"].transform("size")
    for col, share, rank_col in (("points_12m", "points_share_of_field_best", None),
                                 ("points_stage_races_12m", "stage_races_share_of_field_best",
                                  "stage_races_rank_in_field")):
        best = by_race[col].transform("max")
        cur[share] = (cur[col] / best).where(best > 0, 0.0)
        if rank_col:
            cur[rank_col] = by_race[col].rank(ascending=False, method="min")

    cur = cur.merge(_recent_points(cur, rp, 90), on=KEYS, how="left")
    cur["points_90d"] = cur["points_90d"].fillna(0.0)
    by_race = cur.groupby("race_id")
    best90 = by_race["points_90d"].transform("max")
    cur["points_90d_share_of_field_best"] = (cur["points_90d"] / best90).where(best90 > 0, 0.0)
    sr = cur["points_stage_races_12m"]
    top1 = sr.groupby(cur["race_id"]).transform("max")
    top2 = sr.groupby(cur["race_id"]).transform(lambda x: x.nlargest(2).iloc[-1] if len(x) > 1 else 0.0)
    best_other = top1.where(sr < top1, top2)               # best of the others
    cur["stage_races_margin"] = ((sr - best_other) / top1).where(top1 > 0, 0.0)

    # 2b. direction: a year ago vs now, and the Grand Tour record
    cur = cur.merge(_prev_year_points(cur, rp), on=KEYS, how="left")
    cur["stage_races_points_prev_year"] = cur["stage_races_points_prev_year"].fillna(0.0)
    cur["stage_races_points_change"] = cur["points_stage_races_12m"] - cur["stage_races_points_prev_year"]
    best_prev = cur.groupby("race_id")["stage_races_points_prev_year"].transform("max")
    cur["stage_races_share_prev_year"] = (cur["stage_races_points_prev_year"] / best_prev).where(best_prev > 0, 0.0)
    cur["stage_races_share_change"] = cur["stage_races_share_of_field_best"] - cur["stage_races_share_prev_year"]
    cur = cur.merge(_gt_career(cur, t["results"], races), on=KEYS, how="left")
    cur["gt_starts_career"] = cur["gt_starts_career"].fillna(0).astype(int)
    cur["n_gt_top10_career"] = cur["n_gt_top10_career"].fillna(0).astype(int)
    cur["is_gt_debutant"] = cur["gt_starts_career"] == 0

    # 3. recent results and stage wins
    cur = cur.merge(_recent_results(cur, t["results"], races), on=KEYS, how="left")
    cur = cur.merge(_recent_stage_wins(cur, t["stage_wins"], end), on=KEYS, how="left")
    cur["gt_rank_improvement"] = cur["best_gt_rank_prev_year"] - cur["best_gt_rank_12m"]
    cur["prep_race_best_rank"] = cur[["dauphine_rank", "suisse_rank"]].min(axis=1)
    cur["prep_race_win"] = cur["prep_race_best_rank"] == 1
    counts = ["gt_entries_12m", "gt_abandons_12m", "week_race_podiums_12m", "week_race_wins_12m",
              "n_classic_top10_12m", "n_monument_top10_12m", "wins_stage_12m", "wins_mountain_12m",
              "wins_itt_12m", "wins_hilly_12m", "wins_flat_12m", "wins_gt_stage_12m"]
    for c in counts:
        cur[c] = cur[c].fillna(0).astype(int)

    # 4. last season's official UCI ranking
    uci = t["uci_rankings_official"]
    cur["_prev_year"] = cur["year"] - 1
    cur = cur.merge(uci[["year", "rider_id", "rank"]].rename(columns={"year": "_prev_year", "rank": "uci_rank_prev_season"}),
                    on=["_prev_year", "rider_id"], how="left")
    cur["uci_table_published"] = cur["_prev_year"].isin(set(uci["year"]))

    # 5. rider profile
    cur = cur.merge(t["riders"][["rider_id", "birthdate", "height_m", "weight_kg"]], on="rider_id", how="left")
    age = (cur["tour_start"] - cur["birthdate"]).dt.days / 365.25
    cur["age_at_start"] = age.round(2).fillna(cur["age"])
    cur["bmi"] = (cur["weight_kg"] / cur["height_m"] ** 2).round(2)
    cur["body_data_known"] = cur["height_m"].notna() & cur["weight_kg"].notna()
    cur["is_team_leader_bib"] = cur["is_team_leader_bib"].astype("float")

    # 6. team strength (teammates in the same Tour)
    cur["_team"] = cur["team_name"].fillna("")
    g = cur.groupby(["race_id", "_team"])
    cur["team_n_riders"] = g["rider_id"].transform("size")
    tsum = g["points_12m"].transform("sum")
    cur["team_points_12m_teammates"] = tsum - cur["points_12m"]
    m1 = g["points_12m"].transform("max")
    m2 = g["points_12m"].transform(lambda s: s.nlargest(2).iloc[-1] if len(s) > 1 else np.nan)
    cur["team_best_teammate_points"] = m1.where(cur["points_12m"] < m1, m2)
    cur["rider_rank_in_team"] = g["points_12m"].rank(ascending=False, method="min")
    cur["is_team_top_scorer"] = (cur["rider_rank_in_team"] == 1) & (cur["points_12m"] > 0)
    cur["share_of_team_points"] = (cur["points_12m"] / tsum).where(tsum > 0, 0.0)
    flag = (cur["top10s_prev"] > 0).astype(int)
    cur["team_n_teammates_prev_top10"] = flag.groupby([cur["race_id"], cur["_team"]]).transform("sum") - flag

    # 6b. who leads the team: by stage-race points, co-leaders, depth and track record
    has_team = cur["_team"] != ""
    gt2 = cur[has_team].groupby(["race_id", "_team"])
    sr = cur["points_stage_races_12m"]
    fbest = sr.groupby(cur["race_id"]).transform("max")
    cur["rider_rank_in_team_stage_races"] = gt2["points_stage_races_12m"].rank(ascending=False, method="min")
    tm = gt2["points_stage_races_12m"].transform("max").reindex(cur.index)           # riders without a team stay empty
    tm2 = gt2["points_stage_races_12m"].transform(lambda x: x.nlargest(2).iloc[-1] if len(x) > 1 else np.nan).reindex(cur.index)
    best_mate = tm.where(sr < tm, tm2).fillna(0.0)
    cur["team_lead_margin"] = ((sr - best_mate) / fbest).where(has_team & (fbest > 0))
    key = [cur["race_id"], cur["_team"]]
    co = (cur["stage_races_share_of_field_best"] >= 0.5).astype(int)
    cur["team_n_co_leaders"] = (co.groupby(key).transform("sum") - co).where(has_team).astype(float)
    t10 = (cur["n_gt_top10_career"] > 0).astype(int)
    cur["team_n_gt_top10_teammates"] = (t10.groupby(key).transform("sum") - t10).where(has_team).astype(float)
    win = (cur["best_gt_rank_career"] == 1).astype(int)
    cur["team_n_gt_winner_teammates"] = (win.groupby(key).transform("sum") - win).where(has_team).astype(float)
    cur["team_rank_gt_career"] = gt2["best_gt_rank_career"].rank(ascending=True, method="min")
    cur["bib_rank_in_team"] = gt2["bib_number"].rank(ascending=True, method="min")
    cur = cur.copy()

    # 7. route and climate, and rider x route fit
    cur = cur.merge(_route(t["stages"], t["stage_weather"]), on="race_id", how="left")
    cur["fit_mountain"] = cur["wins_mountain_12m"] * cur["route_n_mountain_stages"]
    cur["fit_itt"] = cur["wins_itt_12m"] * cur["route_itt_km"]

    cur = cur.copy()
    # targets and controls
    cur["gc_available"] = cur["gc_available"].fillna(0).astype(bool)
    cur["title_annulled"] = cur["title_annulled"].fillna(0).astype(bool)
    cur["is_giro"] = cur["race_slug"] == "giro-d-italia"
    cur["is_vuelta"] = cur["race_slug"] == "vuelta-a-espana"
    annulled_year = (cur["race_slug"] == "tour-de-france") & cur["year"].isin(config.ANNULLED_WIN_YEARS)
    cur["train_ok"] = cur["gc_available"] & ~annulled_year
    cur = cur.copy()
    for y, col in (("y_winner", "is_winner"), ("y_top3", "is_top3"), ("y_top10", "is_top10")):
        cur[y] = cur[col]
    cur["y_gc_rank"] = cur["gc_rank"]
    for c in ("is_tour_debutant", "is_defending_champion", "uci_table_published", "body_data_known",
              "is_team_top_scorer", "prep_race_win", "is_giro", "is_vuelta", "is_gt_debutant"):
        cur[c] = cur[c].astype(bool)
    out = cur[COLUMNS].sort_values(["year", "race_id", "points_rank_in_field", "rider_id"]).reset_index(drop=True)
    for c in out.columns[out.dtypes.astype(str).str.startswith("Int")]:
        out[c] = out[c].astype(float)               # plain float with NaN: what scikit-learn expects
    return out


# ---------------------------------------------------------------------------
# leakage check
# ---------------------------------------------------------------------------
def truncate_to_before(t: dict[str, pd.DataFrame], race_id: str) -> dict[str, pd.DataFrame]:
    """The world as it was on the Tour's first day: everything dated on or after
    that day is removed or blanked. Start lists, the route and the race
    calendar stay, because they are published before the race."""
    races = t["races"]
    start_by = races.set_index("race_id")["start_date"]
    end = races.set_index("race_id")["end_date"].fillna(start_by)
    start, year = start_by[race_id], int(races.set_index("race_id").loc[race_id, "year"])
    out = {k: v.copy() for k, v in t.items()}

    res = out["results"]
    out["results"] = res[~(res["race_id"].map(end) >= start)]
    sw = out["stage_wins"]
    sdate = sw["date"].fillna(sw["race_id"].map(end))
    out["stage_wins"] = sw[~(sdate >= start)]

    tp = out["tour_participation"]
    later = tp["year"] >= year
    for c in OUTCOME_COLS:
        tp.loc[later, c] = np.nan
    tp.loc[later, "gc_available"] = 0
    out["uci_rankings_official"] = out["uci_rankings_official"].query("year < @year")
    out["stages"]["stage_winner"] = np.nan
    w = out["stage_weather"]
    for c in [c for c in w.columns if c.startswith("act_")]:
        w[c] = np.nan
    return out


def _differences(a: pd.DataFrame, b: pd.DataFrame) -> list[str]:
    bad = []
    if len(a) != len(b) or set(a.index) != set(b.index):
        return ["rows differ"]
    b = b.loc[a.index]
    for c in a.columns:
        x, y = a[c], b[c]
        if pd.api.types.is_numeric_dtype(x) or pd.api.types.is_bool_dtype(x):
            same = np.allclose(x.astype(float), y.astype(float), equal_nan=True)
        else:
            same = ((x == y) | (x.isna() & y.isna())).all()
        if not same:
            bad.append(c)
    return bad


def check_leakage(t: dict[str, pd.DataFrame], race_ids: list[str]) -> list[str]:
    """For each Tour: rebuild the features from data truncated to before the
    start and compare with the full build. Returns one message per problem."""
    problems = []
    for rid in race_ids:
        full = build_features(t, [rid]).set_index("rider_id")[FEATURE_COLUMNS]
        before = build_features(truncate_to_before(t, rid), [rid]).set_index("rider_id")[FEATURE_COLUMNS]
        bad = _differences(full, before)
        if bad:
            problems.append(f"{rid}: features change when later data is removed: {bad}")
    return problems


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------
def within_tour_auc(df: pd.DataFrame, col: str, target: str) -> float | None:
    """Mean over Tours of the AUC of `col` for `target`: the chance a random
    positive has a higher value than a random negative (0.5 = no signal;
    below 0.5 means lower values go with the target)."""
    aucs = []
    for _, d in df.groupby("year"):
        d = d[d[col].notna() & d[target].notna()]
        y = d[target].astype(bool)
        n1, n0 = int(y.sum()), int((~y).sum())
        if n1 == 0 or n0 == 0 or d[col].nunique() < 2:
            continue
        r = d[col].astype(float).rank()
        aucs.append((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    return float(np.mean(aucs)) if aucs else None


def report(df: pd.DataFrame) -> str:
    tr = df[df["train_ok"]]
    lines = ["# Feature report", "",
             f"- rows: {len(df):,} starters in {df['year'].nunique()} Tours ({int(df['year'].min())}-{int(df['year'].max())})",
             f"- usable for training (`train_ok`): {len(tr):,} rows in {tr['year'].nunique()} Tours, "
             f"{int(tr['y_winner'].sum())} winners, {int(tr['y_top10'].sum())} top-10 finishers",
             f"- features: {len(FEATURE_COLUMNS)}", "",
             "## Each feature: coverage and signal", "",
             "Coverage = share of training rows with a value. AUC = how well the feature alone separates "
             "the target, averaged over Tours (0.5 = nothing; above 0.5 higher values go with the target, "
             "below 0.5 lower values do, e.g. a better rank is a smaller number).", "",
             "| feature | group | coverage | AUC top 10 | AUC podium | AUC winner |", "|---|---|---|---|---|---|"]
    rows = []
    for c in FEATURE_COLUMNS:
        a10, a3, a1 = (within_tour_auc(tr, c, y) for y in ("y_top10", "y_top3", "y_winner"))
        rows.append((abs((a10 or 0.5) - 0.5), c, a10, a3, a1))
    f = lambda v: "" if v is None else f"{v:.2f}"  # noqa: E731
    for _, c, a10, a3, a1 in sorted(rows, reverse=True):
        lines.append(f"| `{c}` | {GROUP[c]} | {tr[c].notna().mean():.0%} | {f(a10)} | {f(a3)} | {f(a1)} |")
    return "\n".join(lines) + "\n"
