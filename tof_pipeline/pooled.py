"""Train on all three Grand Tours, test on the Tour.

The Tour has about 30 usable winners. The Giro and Vuelta are also three-week races with one overall winner
each, so adding them gives about 100. The catch is time: to predict the Tour of year Y, only races that had
finished before that Tour started may be used for training. So the training set for year Y is
  - earlier Tours (year < Y),
  - every Giro or Vuelta whose last stage was before the Tour's first day (this year's Giro, last year's Vuelta, ...).
Features are the same as for the Tour, measured at each race's own start; is_giro / is_vuelta tell the races apart.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from . import model as M
from .nested import GBM_PARAMS

TREND = ["stage_races_points_prev_year", "stage_races_points_change", "stage_races_share_prev_year",
         "stage_races_share_change", "gt_starts_career", "is_gt_debutant", "best_gt_rank_career",
         "n_gt_top10_career", "best_gt_rank_prev_year", "gt_rank_improvement"]
RACE = ["is_giro", "is_vuelta"]
GAPS = ["dauphine_gap_s", "suisse_gap_s", "week_race_best_gap_s_12m", "best_gt_gap_s_12m"]
TEAM = ["rider_rank_in_team_stage_races", "team_lead_margin", "team_n_co_leaders", "team_n_gt_top10_teammates",
        "team_n_gt_winner_teammates", "team_rank_gt_career", "bib_rank_in_team"]


def training_rows(pool: pd.DataFrame, race_end: pd.Series, tour_start: pd.Timestamp, year: int,
                  other_weight: float = 1.0) -> tuple[pd.DataFrame, np.ndarray]:
    """Usable rows finished before `tour_start`; Giro/Vuelta rows optionally down-weighted."""
    p = pool[pool["train_ok"]]
    ended = p["race_id"].map(race_end)
    keep = (p["race_slug"] == "tour-de-france") & (p["year"] < year) | (p["race_slug"] != "tour-de-france") & (ended < tour_start)
    tr = p[keep]
    w = np.where(tr["race_slug"] == "tour-de-france", 1.0, other_weight)
    return tr, w


def run(pool: pd.DataFrame, race_end: pd.Series, years: list[int], base_cols: list[str], trend: bool,
        pooled: bool, other_weight: float = 1.0, model: str = "gbm", seeds=(0, 1, 2)) -> pd.DataFrame:
    cols = base_cols + (TREND if trend else []) + (RACE if pooled else [])
    tour = pool[pool["race_slug"] == "tour-de-france"]
    rows = []
    for y in years:
        te = tour[tour["year"] == y]
        start = te["tour_start"].iloc[0]
        if pooled:
            tr, w = training_rows(pool, race_end, start, y, other_weight)
        else:
            tr = tour[tour["train_ok"] & (tour["year"] < y)]
            w = np.ones(len(tr))
        X, Xt = tr[cols].astype(float), te[cols].astype(float)
        if model == "gbm":
            p = HistGradientBoostingClassifier(random_state=0, **GBM_PARAMS).fit(X, tr[M.TARGET], sample_weight=w).predict_proba(Xt)[:, 1]
            p = p / p.sum()
        else:
            ps = [M.make_forest(s, min_samples_leaf=5, max_features="sqrt").fit(X, tr[M.TARGET], sample_weight=w).predict_proba(Xt)[:, 1] for s in seeds]
            p = np.mean([q / q.sum() for q in ps], axis=0)
        rows.append({"year": y, "n_train_rows": len(tr), "n_train_winners": int(tr[M.TARGET].sum()),
                     **M.tour_scores(te.reset_index(drop=True), p)})
    return pd.DataFrame(rows)
