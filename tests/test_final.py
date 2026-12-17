import json

import numpy as np
import pandas as pd

from test_model import _tour
from tof_pipeline import final as Fn
from tof_pipeline import model as M


def test_recipe_is_complete_and_has_no_duplicate_features():
    r = Fn.load_recipe()
    assert r["target"] == "y_winner" and r["test_years_from"] == 2022
    assert len(r["features"]) == len(set(r["features"])) and "year" not in r["features"] and not any(f.startswith("y_") for f in r["features"])
    from tof_pipeline import features as F
    assert set(r["features"]) <= set(F.FEATURE_COLUMNS)


def test_training_rows_are_tours_only_and_before_the_cutoff():
    df = pd.concat([_tour(y) for y in (2019, 2020, 2021, 2022)], ignore_index=True)
    df["race_slug"] = "tour-de-france"
    giro = df[df.year == 2020].assign(race_slug="giro-d-italia")
    df = pd.concat([df, giro])
    tr = Fn.training_rows(df, 2022)
    assert set(tr.year) == {2019, 2020, 2021} and set(tr.race_slug) == {"tour-de-france"}


def test_predict_tour_sums_to_one_and_ranks():
    r = Fn.load_recipe()
    rng = np.random.default_rng(0)
    df = pd.concat([_tour(y, n=30, winner=y % 30) for y in range(2005, 2012)], ignore_index=True)
    df["race_slug"] = "tour-de-france"
    df[r["features"]] = rng.normal(size=(len(df), len(r["features"])))
    small = dict(r, primary_model=dict(r["primary_model"], params=dict(r["primary_model"]["params"], max_iter=10)),
                 comparison_models={"forest": dict(r["comparison_models"]["forest"], params={"n_estimators": 20}, seeds=[0])})
    train, te = df[df.year < 2011], df[df.year == 2011]
    out = Fn.predict_tour(small, Fn.fit_primary(small, train), Fn.fit_forests(small, train), te)
    assert abs(out.p_win.sum() - 1) < 1e-9 and abs(out.p_win_forest.sum() - 1) < 1e-9
    assert out.predicted_rank.tolist() == list(range(1, len(te) + 1))
