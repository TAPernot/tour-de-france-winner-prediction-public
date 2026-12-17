import numpy as np
import pandas as pd

from test_model import _tour
from tof_pipeline import features as F
from tof_pipeline import importance as I


def _df():
    df = pd.concat([_tour(y, n=30, winner=7) for y in range(2008, 2016)], ignore_index=True)
    # one feature that really identifies the winner, so shuffling it must hurt
    df["points_12m"] = np.where(df.y_winner == 1, 5.0, df["points_12m"] * 0.1)
    return df


def test_permutation_flags_the_informative_feature():
    pf, pg = I.permutation(_df(), [2013, 2014, 2015], features=["points_12m", "age_at_start", "height_m"], repeats=2, group_repeats=2)
    assert pf.index[0] == "points_12m" and pf.loc["points_12m", "d_logloss"] > 0
    assert set(pg.index) <= set(I.GROUPS)


def test_drop_group_lists_every_variant():
    dg, res = I.drop_group(_df(), [2014, 2015], seeds=(0,))
    assert "all features" in dg.index and "only form" in dg.index
    assert {f"without {g}" for g in I.GROUPS} <= set(dg.index)
    assert dg.loc["all features", "years_worse_than_all"] == 0
    assert dg.loc["without history", "n_features"] < dg.loc["all features", "n_features"]
