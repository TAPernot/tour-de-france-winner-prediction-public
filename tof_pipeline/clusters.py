"""Cluster overlapping features and keep one per cluster.

Points, rank and share of the same quantity say nearly the same thing, so when one is
shuffled the others stand in for it and every one of them looks unimportant. Grouping
them gives each idea a single, honest column.

How: hierarchical clustering (average linkage) on 1 - |Spearman correlation|, cut so that
features in a cluster are on average more than 1 - threshold correlated. Within a cluster the
representative is the feature most correlated with finishing in the top 10. To keep the
validation and test years clean, correlations come from Tours before `before` only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from . import features as F
from . import model as M


def cluster_features(df: pd.DataFrame, before: int = 2008, threshold: float = 0.25) -> pd.DataFrame:
    d = M.usable(df)
    d = d[d.year < before]
    cols = list(F.FEATURE_COLUMNS)
    X = d[cols].astype(float)
    corr = X.fillna(X.median()).corr(method="spearman").abs().fillna(0.0).to_numpy().copy()
    np.fill_diagonal(corr, 1.0)
    dist = squareform(1.0 - corr, checks=False)
    labels = fcluster(linkage(dist, method="average"), t=threshold, criterion="distance")
    rel = X.apply(lambda c: abs(c.corr(d["y_top10"], method="spearman"))).fillna(0.0)
    out = pd.DataFrame({"feature": cols, "cluster": labels, "group": [F.GROUP[c] for c in cols],
                        "relevance": rel.values})
    out["representative"] = out.groupby("cluster").relevance.transform("max") == out.relevance
    # one representative per cluster even on ties
    out["representative"] &= ~out.assign(r=out.representative).groupby("cluster").r.cumsum().gt(1)
    out["cluster_size"] = out.groupby("cluster").feature.transform("size")
    return out.sort_values(["cluster", "relevance"], ascending=[True, False]).reset_index(drop=True)


def kept(clusters: pd.DataFrame) -> list[str]:
    return clusters.loc[clusters.representative, "feature"].tolist()


def describe(clusters: pd.DataFrame) -> str:
    lines = []
    for _, g in clusters.groupby("cluster"):
        if len(g) == 1:
            continue
        rep = g[g.representative].feature.iloc[0]
        lines.append(f"- **{rep}** stands for: " + ", ".join(f"`{f}`" for f in g.feature if f != rep))
    return "\n".join(lines)
