import numpy as np
import pandas as pd

from test_model import _tour
from tof_pipeline import calibrate as K
from tof_pipeline import model as M
from tof_pipeline.softmax import BoostedSoftmax, ConditionalLogit, _groups, tour_softmax


def _df(n_years=10, n=25):
    rng = np.random.default_rng(1)
    parts = []
    for y in range(2000, 2000 + n_years):
        t = _tour(y, n=n, winner=int(rng.integers(0, n)))
        t["points_12m"] = rng.normal(size=n)
        t.loc[t.y_winner == 1, "points_12m"] += 3.0          # the winner stands out
        parts.append(t)
    return pd.concat(parts, ignore_index=True)


def test_tour_softmax_sums_to_one_per_tour():
    df = _df(3)
    p = tour_softmax(np.random.default_rng(0).normal(size=len(df)), _groups(df))
    assert np.allclose(pd.Series(p).groupby(df.race_id).sum(), 1.0) and (p > 0).all()


def test_softmax_models_learn_an_informative_feature():
    df = _df()
    tr, te = df[df.year < 2008], df[df.year >= 2008].reset_index(drop=True)
    for m in (ConditionalLogit(10.0, ["points_12m", "age_at_start"]).fit(tr),
              BoostedSoftmax(cols=["points_12m", "age_at_start"]).fit(tr)):
        p = m.predict_tour_proba(te)
        assert np.allclose(pd.Series(p).groupby(te.race_id).sum(), 1.0)
        assert p[te.y_winner == 1].mean() > 2 / 25                 # well above a random guess


def test_temper_and_fit_temperature():
    p = np.array([0.5, 0.3, 0.2])
    assert np.isclose(K.temper(p, 1.0).sum(), 1) and K.temper(p, 0.5)[0] > 0.5 > K.temper(p, 2.0)[0]
    rng = np.random.default_rng(0)
    tours = []
    for _ in range(60):                                          # under-confident forecasts: the favourite wins 90%
        p = np.array([0.4, 0.3, 0.2, 0.1])
        w = 0 if rng.random() < 0.9 else int(rng.integers(1, 4))
        tours.append((p, w))
    assert K.fit_temperature(tours) < 0.8


def test_calibration_burn_in_keeps_temperature_at_one():
    preds = {y: (np.array([0.5, 0.3, 0.2]), 0, None) for y in range(2010, 2018)}
    r = K.calibrated_scores(preds, burn_in=4)
    assert (r["T"][:4] == 1.0).all() and len(r) == 8
