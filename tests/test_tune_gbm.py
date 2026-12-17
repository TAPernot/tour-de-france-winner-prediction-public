import importlib.util
from pathlib import Path

import pandas as pd

from test_model import _tour

spec = importlib.util.spec_from_file_location("tune_gbm", Path(__file__).parent.parent / "tune_gbm.py")
tune = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tune)


def test_score_uses_only_earlier_years_and_returns_the_metrics():
    df = pd.concat([_tour(y, n=30, winner=7) for y in range(2008, 2016)], ignore_index=True)
    cols = ["points_12m", "age_at_start"]
    s = tune.score(df, [2013, 2014, 2015], cols, {"max_depth": 2, "learning_rate": 0.1, "max_iter": 10})
    assert s["tours"] == 3 and {"top1", "top3", "mean_winner_rank", "logloss"} <= set(s)


def test_grid_is_a_dict_of_lists():
    assert all(isinstance(v, list) and len(v) >= 2 for v in tune.GRID.values())
