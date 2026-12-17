import numpy as np
import pandas as pd

from test_model import _tour
from tof_pipeline import features as F
from tof_pipeline import nested as N


def _df():
    rng = np.random.default_rng(3)
    parts = []
    for y in range(2000, 2014):
        t = _tour(y, n=40, winner=int(rng.integers(0, 40)))
        t[F.FEATURE_COLUMNS] = t[F.FEATURE_COLUMNS].astype(float)
        t["points_12m"] = rng.normal(size=40)
        t.loc[t.y_winner == 1, "points_12m"] += 3.0
        t["y_top10"] = ((t.points_12m > 1) | (rng.random(40) < 0.1)).astype(int)
        parts.append(t)
    return pd.concat(parts, ignore_index=True)


def test_selection_keeps_the_informative_feature_and_ignores_the_future():
    df = _df()
    base = N.select_features(df, 2010, inner_years=3, repeats=2)
    assert "points_12m" in base["selected"] and set(base["selected"]) <= set(base["clustered"])
    later = df.year >= 2010
    df.loc[later, F.FEATURE_COLUMNS] = np.random.default_rng(9).normal(size=(int(later.sum()), len(F.FEATURE_COLUMNS)))
    assert N.select_features(df, 2010, inner_years=3, repeats=2) == base       # nothing from 2010 on is used


def test_run_scores_every_variant_and_stability_counts():
    df = _df()
    res = N.run(df, [2012, 2013], seeds=(0,), inner_years=3)
    assert set(res.model) == {"forest", "gbm", "blend"} and len(res) == 2 * 3 * 3
    s = N.feature_stability(res.attrs["chosen"])
    assert s.max() <= 1.0 and "points_12m" in s.index
