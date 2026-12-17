import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from test_model import _tour
from tof_pipeline import model as M

spec = importlib.util.spec_from_file_location("logistic_check", Path(__file__).parent.parent / "logistic_check.py")
lc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lc)


def test_fit_logistic_handles_missing_values_and_ranks_the_informative_feature():
    rng = np.random.default_rng(0)
    df = pd.concat([_tour(y, n=30, winner=int(rng.integers(0, 30))) for y in range(2000, 2008)], ignore_index=True)
    df["points_12m"] = rng.normal(size=len(df)) + 3.0 * df.y_winner
    df.loc[::7, "age_at_start"] = np.nan
    cols = ["points_12m", "age_at_start"]
    p = lc.fit_logistic(df, cols).predict_proba(df[cols].astype(float))[:, 1]
    assert p[df.y_winner == 1].mean() > p[df.y_winner == 0].mean()
