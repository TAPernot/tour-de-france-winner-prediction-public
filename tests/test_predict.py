import numpy as np
import pandas as pd
import pytest

from test_model import _tour
from tof_pipeline import final as Fn
from tof_pipeline import predict as P


def _world():
    r = Fn.load_recipe()
    rng = np.random.default_rng(0)
    df = pd.concat([_tour(y, n=30, winner=y % 30) for y in range(2005, 2013)], ignore_index=True)
    df["race_slug"] = "tour-de-france"
    df[r["features"]] = rng.normal(size=(len(df), len(r["features"])))
    df["gc_available"] = df.year < 2012                           # 2012 = the upcoming Tour: no result yet
    df["y_gc_rank"] = np.where(df.y_winner == 1, 1.0, 5.0)
    df.loc[df.year == 2012, ["y_winner", "y_top3", "y_gc_rank"]] = np.nan
    df["tour_start"] = "2012-07-01"
    df["team_name"] = "T"
    small = dict(r, primary_model=dict(r["primary_model"], params=dict(r["primary_model"]["params"], max_iter=10)))
    train = Fn.training_rows(df[df.year < 2012])
    bundle = {"recipe": small, "primary": Fn.fit_primary(small, train), "n_rows": len(train), "trained_on_years": [2005, 2011]}
    return df, bundle


def test_upcoming_tour_is_ranked_and_sums_to_one():
    df, bundle = _world()
    t, info = P.predict_year(df, 2012, bundle)
    assert abs(t.win_probability.sum() - 1) < 1e-9 and t.predicted_rank.tolist() == list(range(1, 31))
    assert not info["raced"] and "Forecast made before the race" in P.report(t, info)


def test_raced_tour_needs_backtest_and_uses_only_earlier_tours():
    df, bundle = _world()
    with pytest.raises(ValueError, match="already been raced"):
        P.predict_year(df, 2010, bundle)
    t, info = P.predict_year(df, 2010, None, backtest=True)
    assert info["raced"] and "before 2010" in info["how"] and "actual_gc_rank" in t.columns
    assert int(t.loc[t.actual_gc_rank == 1].shape[0]) == 1


def test_missing_year_gives_a_clear_message():
    df, bundle = _world()
    with pytest.raises(ValueError, match="collect_data.py --upcoming 2030"):
        P.predict_year(df, 2030, bundle)
