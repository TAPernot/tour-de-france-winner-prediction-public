import numpy as np
import pandas as pd

from test_model import _tour
from tof_pipeline import clusters as K
from tof_pipeline import features as F


def _df():
    df = pd.concat([_tour(y, n=40, winner=7) for y in range(2000, 2012)], ignore_index=True)
    rng = np.random.default_rng(0)
    df["points_12m"] = rng.normal(size=len(df))
    df["points_rank_12m"] = -df["points_12m"] * 3 + rng.normal(scale=0.01, size=len(df))   # near-copy
    df["y_top10"] = (rng.random(len(df)) < 0.2).astype(int)
    df.loc[df.points_12m > 1, "y_top10"] = 1
    return df


def test_near_copies_share_a_cluster_and_one_is_kept():
    cl = K.cluster_features(_df(), before=2010, threshold=0.25)
    a, b = (cl.set_index("feature").cluster[c] for c in ("points_12m", "points_rank_12m"))
    assert a == b
    assert cl[cl.cluster == a].representative.sum() == 1
    assert len(K.kept(cl)) == cl.cluster.nunique() <= len(F.FEATURE_COLUMNS)


def test_clustering_uses_only_years_before_the_cutoff():
    df = _df()
    df[F.FEATURE_COLUMNS] = df[F.FEATURE_COLUMNS].astype(float)
    base = K.cluster_features(df, before=2008)
    df.loc[df.year >= 2008, F.FEATURE_COLUMNS] = np.random.default_rng(1).normal(size=(int((df.year >= 2008).sum()), len(F.FEATURE_COLUMNS)))
    assert K.cluster_features(df, before=2008)[["feature", "cluster", "representative"]].equals(base[["feature", "cluster", "representative"]])
