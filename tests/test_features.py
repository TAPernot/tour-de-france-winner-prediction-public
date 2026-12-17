"""Feature engineering: hand-checked values on a made-up world, and the leakage guarantee."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from world import feature_world  # noqa: E402

from tof_pipeline import config, features  # noqa: E402

RID = "tour-de-france_2024"


@pytest.fixture(scope="module")
def world():
    return features._prepare(feature_world())


@pytest.fixture(scope="module")
def f24(world):
    df = features.build_features(world, [RID])
    return df.set_index("rider_id")


def test_one_row_per_starter_and_every_column(world):
    df = features.build_features(world)
    assert list(df.columns) == features.COLUMNS
    assert df.duplicated(["race_id", "rider_id"]).sum() == 0
    assert df.groupby("year").size().to_dict() == {2022: 3, 2023: 3, 2024: 4}


def test_history_uses_only_earlier_tours(f24):
    a, b, c, d = (f24.loc[r] for r in "ABCD")
    assert (a.tours_prev, a.wins_prev, a.best_rank_prev, a.last_tour_rank) == (2, 1, 1, 2)
    assert (a.podiums_prev, a.top10s_prev, a.years_since_last_tour) == (2, 2, 1)
    assert not a.is_defending_champion and b.is_defending_champion       # B won 2023
    assert (b.tours_prev, b.podiums_prev, b.mean_rank_prev, b.best_rank_prev) == (2, 1, 3.0, 1)
    assert (c.tours_finished_prev, c.tours_abandoned_prev, c.abandon_rate_prev) == (1, 1, 0.5)
    assert c.best_rank_prev == 20 and c.top10s_prev == 0
    assert d.is_tour_debutant and d.tours_prev == 0 and np.isnan(d.best_rank_prev) and np.isnan(d.years_since_last_tour)


def test_recent_results_window(f24):
    a, b = f24.loc["A"], f24.loc["B"]
    # A: Tour 2023 (in), Giro 2024 (in); Giro 2023 too old, Vuelta 2024 after the start
    assert (a.gt_entries_12m, a.best_giro_rank_12m, a.best_gt_rank_12m) == (2, 2, 2)
    assert np.isnan(a.best_vuelta_rank_12m)
    assert (a.best_week_race_rank_12m, a.week_race_podiums_12m, a.week_race_wins_12m) == (1, 1, 1)
    # B: Tour 2023, Vuelta 2023 (in); abandoned the Giro 2024
    assert (b.gt_entries_12m, b.gt_abandons_12m, b.best_gt_rank_12m, b.best_vuelta_rank_12m) == (3, 1, 1, 3)
    assert np.isnan(b.best_giro_rank_12m)
    assert (b.best_classic_rank_12m, b.n_classic_top10_12m, b.n_monument_top10_12m) == (2, 1, 1)
    assert (b.best_week_race_rank_12m, b.week_race_podiums_12m) == (4, 0)


def test_warmup_race_and_late_form_features(f24):
    P, S = config.POINTS_TOP10, config.STAGE_WIN_POINTS
    a, b, c = f24.loc["A"], f24.loc["B"], f24.loc["C"]
    assert (a.dauphine_rank, b.dauphine_rank) == (1, 4) and np.isnan(c.dauphine_rank)
    assert np.isnan(a.suisse_rank) and (a.prep_race_best_rank, b.prep_race_best_rank) == (1, 4)
    assert bool(a.prep_race_win) and not bool(b.prep_race_win) and not bool(c.prep_race_win)
    assert a.points_90d >= P["week-race"][0] + S["week-race"]            # the Dauphine alone (20 days before the start)
    assert c.points_90d == 0 and f24.points_90d_share_of_field_best.max() == 1.0
    assert a.points_90d <= a.points_12m
    # margin: the points leader is ahead of the best other starter, everyone else is behind the leader
    lead = f24.stage_races_margin.idxmax()
    assert f24.loc[lead, "stage_races_margin"] > 0 and (f24.stage_races_margin.drop(lead) <= 0).all()


def test_stage_win_window(f24):
    a, b = f24.loc["A"], f24.loc["B"]
    # A: Dauphiné mountain stage and Giro time trial; the win on the Tour's first day does not count
    assert (a.wins_stage_12m, a.wins_mountain_12m, a.wins_itt_12m, a.wins_gt_stage_12m, a.wins_flat_12m) == (2, 1, 1, 1, 0)
    assert b.wins_stage_12m == 0                                            # B's win is 399 days old


def test_points_and_field_features(f24):
    P, S = config.POINTS_TOP10, config.STAGE_WIN_POINTS
    a_pts = P["tour"][1] + P["grand-tour"][1] + P["week-race"][0] + S["week-race"] + S["grand-tour"]
    b_pts = P["tour"][0] + P["grand-tour"][2] + P["monument"][1] + P["week-race"][3]
    a, b, c = f24.loc["A"], f24.loc["B"], f24.loc["C"]
    assert (a.points_12m, b.points_12m, c.points_12m) == (a_pts, b_pts, 0)
    assert b_pts > a_pts and (b.points_rank_in_field, a.points_rank_in_field) == (1, 2)
    assert b.points_share_of_field_best == 1.0 and a.points_share_of_field_best == pytest.approx(a_pts / b_pts)
    assert c.points_share_of_field_best == 0 and np.isnan(c.points_rank_12m)
    assert f24["n_starters"].eq(4).all()


def test_official_ranking_feature(world):
    df = features.build_features(world).set_index(["year", "rider_id"])
    assert df.loc[(2024, "A"), "uci_rank_prev_season"] == 3 and df.loc[(2024, "A"), "uci_table_published"]
    assert np.isnan(df.loc[(2024, "B"), "uci_rank_prev_season"]) and df.loc[(2024, "B"), "uci_table_published"]
    assert not df.loc[(2022, "A"), "uci_table_published"]                  # no 2021 table


def test_profile_features(f24):
    a, c = f24.loc["A"], f24.loc["C"]
    assert a.age_at_start == pytest.approx(25.77) and a.bmi == pytest.approx(21.31)
    assert a.body_data_known and not c.body_data_known and np.isnan(c.bmi)
    assert c.age_at_start == 30                                            # no birth date: start-list age
    assert a.is_team_leader_bib == 1 and c.is_team_leader_bib == 0


def test_team_features(f24):
    a, d, b = f24.loc["A"], f24.loc["D"], f24.loc["B"]
    assert (a.team_n_riders, a.team_points_12m_teammates, a.rider_rank_in_team) == (2, 0, 1)
    assert a.is_team_top_scorer and not d.is_team_top_scorer and a.share_of_team_points == 1.0
    assert d.team_best_teammate_points == a.points_12m and a.team_best_teammate_points == 0
    assert d.team_n_teammates_prev_top10 == 1 and a.team_n_teammates_prev_top10 == 0   # D's mate A has top-10s
    assert b.team_points_12m_teammates == 0


def test_route_and_fit_features(f24):
    r = f24.loc["A"]
    assert (r.route_n_stages, r.route_total_km, r.route_n_mountain_stages, r.route_n_flat_stages) == (4, 400.0, 2, 1)
    assert (r.route_itt_km, r.route_ttt_km, r.route_n_hot_stages) == (30.0, 0.0, 2)
    assert r.route_mean_clim_t_max_c == pytest.approx(29.5)
    assert r.route_flat_stage_clim_wind_max_kmh == 30.0
    assert r.fit_mountain == 1 * 2 and r.fit_itt == 1 * 30.0
    assert f24["route_n_stages"].nunique() == 1                            # same for every rider


def test_targets_and_training_flag(world):
    df = features.build_features(world).set_index(["year", "rider_id"])
    assert df.loc[(2024, "A"), "y_winner"] == 1 and df.loc[(2024, "B"), "y_top3"] == 1
    assert df.loc[(2024, "C"), "y_top10"] == 0 and np.isnan(df.loc[(2024, "C"), "y_gc_rank"])
    assert df["train_ok"].all()
    assert not set(features.FEATURE_COLUMNS) & set(features.TARGET_COLUMNS)
    assert not [c for c in features.FEATURE_COLUMNS if c.startswith("y_")]
    # 1999-2005 are never used for training; an unraced Tour has no target
    w = features._prepare(feature_world())
    w["tour_participation"].loc[w["tour_participation"]["year"] == 2024, "gc_available"] = 0
    assert not features.build_features(w, [RID])["train_ok"].any()


# ---- the leakage guarantee ------------------------------------------------------
def test_features_do_not_change_when_later_data_is_removed(world):
    assert features.check_leakage(world, [RID, "tour-de-france_2023"]) == []


def test_features_ignore_the_tours_own_outcome(world):
    """Scramble the 2024 Tour's results and stage winners: features must not move."""
    base = features.build_features(world, [RID]).set_index("rider_id")[features.FEATURE_COLUMNS]
    w = features._prepare(feature_world())
    tp = w["tour_participation"]
    m = tp["year"] == 2024
    tp.loc[m, "gc_rank"] = tp.loc[m, "gc_rank"].iloc[::-1].to_numpy()
    tp.loc[m, ["is_winner", "is_top3", "is_top10", "finished"]] = tp.loc[m, ["is_winner", "is_top3", "is_top10", "finished"]].iloc[::-1].to_numpy()
    w["results"].loc[w["results"]["race_id"] == RID, "rank"] = [4, 3, 2, 1]
    w["stages"]["stage_winner"] = "someone else"
    w["stage_weather"]["act_t_max_c"] = 99.0
    again = features.build_features(w, [RID]).set_index("rider_id")[features.FEATURE_COLUMNS]
    assert features._differences(base, again) == []


def test_leakage_check_catches_a_leaky_feature(world, monkeypatch):
    """The check must fail if a feature reads the Tour's own result."""
    original = features._history

    def leaky(cur, tp):
        out = original(cur, tp)
        own = tp[["race_id", "rider_id", "gc_rank"]].rename(columns={"gc_rank": "last_tour_rank"})
        return out.drop(columns="last_tour_rank").merge(own, on=["race_id", "rider_id"], how="outer")

    monkeypatch.setattr(features, "_history", leaky)
    problems = features.check_leakage(world, [RID])
    assert problems and "last_tour_rank" in problems[0]


def test_truncation_removes_everything_from_the_start_onwards(world):
    t = features.truncate_to_before(world, RID)
    start = world["races"].set_index("race_id").loc[RID, "start_date"]
    end = world["races"].set_index("race_id")["end_date"]
    assert not (t["results"]["race_id"].map(end) >= start).any()
    assert not (t["stage_wins"]["date"] >= start).any()
    assert t["tour_participation"].query("year >= 2024")["gc_rank"].isna().all()
    assert t["stage_weather"]["act_t_max_c"].isna().all()
    assert len(t["startlists"]) == len(world["startlists"])               # start lists are public beforehand
    assert world["tour_participation"].query("year == 2024")["gc_rank"].notna().any()   # input untouched


# ---- report ------------------------------------------------------------------------
def test_within_tour_auc():
    df = pd.DataFrame({"year": [1, 1, 1, 1, 2, 2, 2, 2], "x": [4, 3, 2, 1, 1, 2, 3, 4],
                       "y": [True, False, False, False, False, False, False, True]})
    assert features.within_tour_auc(df, "x", "y") == pytest.approx(1.0)
    assert features.within_tour_auc(df.assign(x=-df["x"]), "x", "y") == pytest.approx(0.0)
    assert features.within_tour_auc(df.assign(y=False), "x", "y") is None


def test_report_runs(world):
    df = features.build_features(world)
    text = features.report(df)
    assert "# Feature report" in text and "`points_12m`" in text


def test_trend_and_career_features(f24):
    a, b, c = f24.loc["A"], f24.loc["B"], f24.loc["C"]
    # Grand Tours before 2024-06-29: A has the Tour 2022 (rank 3? from the fixture), 2023 and Giro 2023/2024; B has Tour, Vuelta 2023, Giro 2024
    assert a.gt_starts_career >= 3 and b.gt_starts_career >= 3 and c.gt_starts_career >= 0
    assert bool(c.is_gt_debutant) == (c.gt_starts_career == 0)
    assert a.best_gt_rank_career <= a.best_gt_rank_12m or np.isnan(a.best_gt_rank_12m)
    # prior-year points come from days 365-730 before the start; change = now - then
    assert a.stage_races_points_change == pytest.approx(a.points_stage_races_12m - a.stage_races_points_prev_year)
    assert 0 <= f24.stage_races_share_prev_year.min() and f24.stage_races_share_prev_year.max() <= 1.0
    assert (a.gt_rank_improvement == a.best_gt_rank_prev_year - a.best_gt_rank_12m) or np.isnan(a.gt_rank_improvement)


def test_giro_and_vuelta_rows(world):
    allgt = features.build_features(world, slugs=["tour-de-france", "giro-d-italia", "vuelta-a-espana"])
    tour = features.build_features(world)
    assert set(allgt.race_slug) >= {"tour-de-france", "giro-d-italia"}
    g = allgt[allgt.race_id == "giro-d-italia_2024"].set_index("rider_id")
    assert set(g.index) == {"A", "B"} and bool(g.loc["A", "y_winner"]) is False and g.loc["A", "y_gc_rank"] == 2
    assert bool(g["is_giro"].all()) and g["route_n_stages"].isna().all()
    # Tour rows are the same whichever races are built alongside
    cols = features.FEATURE_COLUMNS
    pd.testing.assert_frame_equal(allgt[allgt.race_slug == "tour-de-france"][cols].reset_index(drop=True),
                                  tour[cols].reset_index(drop=True))
    # the Giro's own result never leaks into its features
    assert features.check_leakage(world, ["giro-d-italia_2024"]) == []


def test_signed_gaps_give_the_winner_a_negative_margin():
    res = pd.DataFrame({"race_id": ["r"] * 3 + ["q"], "rank": [1, 2, 3, 1], "gap_s": [0.0, 12.0, 40.0, 0.0]})
    assert features.signed_gaps(res).tolist() == [-12.0, 12.0, 40.0, 0.0]       # q has no second place: margin 0


def test_gap_features(f24):
    a, b, c = f24.loc["A"], f24.loc["B"], f24.loc["C"]
    assert (a.dauphine_gap_s, b.dauphine_gap_s) == (0.0, 30.0) and np.isnan(c.dauphine_gap_s) and np.isnan(a.suisse_gap_s)
    assert (a.week_race_best_gap_s_12m, b.week_race_best_gap_s_12m) == (0.0, 30.0)
    assert a.best_gt_gap_s_12m == 45.0                      # A: Giro 2024
    assert b.best_gt_gap_s_12m == 0.0                       # B won the Tour 2023 (margin unknown here, so 0); the Vuelta 2023 gap of 100 is worse


def test_team_leader_features(f24):
    a, b, c, d = (f24.loc[r] for r in "ABCD")
    assert (a.rider_rank_in_team_stage_races, d.rider_rank_in_team_stage_races) == (1, 2)
    assert (b.rider_rank_in_team_stage_races, c.rider_rank_in_team_stage_races) == (1, 2)
    best = f24.points_stage_races_12m.max()
    assert b.team_lead_margin == pytest.approx((b.points_stage_races_12m - c.points_stage_races_12m) / best)
    assert c.team_lead_margin == pytest.approx((c.points_stage_races_12m - b.points_stage_races_12m) / best) and c.team_lead_margin < 0
    assert a.team_lead_margin == pytest.approx((a.points_stage_races_12m - d.points_stage_races_12m) / best)
    assert d.team_n_co_leaders == int(a.stage_races_share_of_field_best >= 0.5)
    assert (a.bib_rank_in_team, d.bib_rank_in_team, b.bib_rank_in_team, c.bib_rank_in_team) == (1, 2, 1, 2)
    assert a.team_rank_gt_career >= 1 and d.team_n_gt_winner_teammates == int(a.best_gt_rank_career == 1)
