"""Two honest checks of what the forest relies on, on validation years only.

1. Permutation importance. For each validation Tour the forest is trained on earlier Tours;
   then one feature (or a whole group, shuffled together) is shuffled among that Tour's riders
   and the score is recomputed. A big drop = the model needed it. Done on unseen Tours, so it
   does not reward features the model merely memorised.
2. Drop one group. The forest is retrained without a group's columns and every validation
   Tour is re-scored. This is the question "does the model get worse without this?" and, unlike
   permutation, lets the other columns stand in for the missing ones.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import features as F
from . import model as M

PARAMS = dict(min_samples_leaf=5, max_features="sqrt")
GROUPS = [g for g in dict.fromkeys(F.GROUP[c] for c in F.FEATURE_COLUMNS)]


def _fit(tr: pd.DataFrame, cols: list[str], seed: int):
    return M.make_forest(seed, **PARAMS).fit(tr[cols].astype(float), tr[M.TARGET])


def _score(df: pd.DataFrame, p: np.ndarray) -> tuple[float, float]:
    s = M.tour_scores(df, p)
    return s["logloss"], s["winner_rank"]


def permutation(df, val_years, features=None, repeats=3, group_repeats=5, seed=0):
    """Returns (per_feature, per_group): mean increase in log-loss and in winner rank when shuffled."""
    d = M.usable(df)
    feats = list(features or F.FEATURE_COLUMNS)
    rng = np.random.default_rng(seed)
    rows_f, rows_g = [], []
    for y in val_years:
        tr, te = d[d.year < y], d[d.year == y].reset_index(drop=True)
        m = _fit(tr, feats, seed)
        X = te[feats].astype(float)
        base_ll, base_rk = _score(te, m.predict_proba(X)[:, 1])
        for c in feats:
            for _ in range(repeats):
                Xp = X.copy()
                Xp[c] = rng.permutation(Xp[c].to_numpy())
                ll, rk = _score(te, m.predict_proba(Xp)[:, 1])
                rows_f.append({"year": y, "feature": c, "d_logloss": ll - base_ll, "d_rank": rk - base_rk})
        for g in GROUPS:
            cols = [c for c in feats if F.GROUP[c] == g]
            for _ in range(group_repeats):
                Xp = X.copy()
                idx = rng.permutation(len(Xp))
                Xp[cols] = Xp[cols].to_numpy()[idx]          # rows shuffled together: a rider's group stays coherent
                ll, rk = _score(te, m.predict_proba(Xp)[:, 1])
                rows_g.append({"year": y, "group": g, "d_logloss": ll - base_ll, "d_rank": rk - base_rk})
    f = pd.DataFrame(rows_f)
    g = pd.DataFrame(rows_g)
    pf = f.groupby("feature")[["d_logloss", "d_rank"]].mean().sort_values("d_logloss", ascending=False)
    pf["group"] = [F.GROUP[c] for c in pf.index]
    if g.empty:
        return pf, pd.DataFrame(columns=["d_logloss", "d_rank", "share_of_years_worse"])
    pg = g.groupby("group")[["d_logloss", "d_rank"]].mean().sort_values("d_logloss", ascending=False)
    pg["share_of_years_worse"] = g.groupby(["group", "year"]).d_logloss.mean().gt(0).groupby("group").mean()
    return pf, pg


def drop_group(df, val_years, seeds=(0, 1)):
    """Retrain without each group (and with only the form group); mean validation scores."""
    d = M.usable(df)
    variants = {"all features": list(F.FEATURE_COLUMNS)}
    for g in GROUPS:
        variants[f"without {g}"] = [c for c in F.FEATURE_COLUMNS if F.GROUP[c] != g]
    variants["only form"] = [c for c in F.FEATURE_COLUMNS if F.GROUP[c] == "form"]
    rows = []
    for name, cols in variants.items():
        for y in val_years:
            tr, te = d[d.year < y], d[d.year == y]
            p = np.mean([_fit(tr, cols, s).predict_proba(te[cols].astype(float))[:, 1] for s in seeds], axis=0)
            rows.append({"variant": name, "year": y, "n_features": len(cols), **M.tour_scores(te, p)})
    res = pd.DataFrame(rows)
    out = res.groupby("variant", sort=False).agg(n_features=("n_features", "first"), top1=("top1", "mean"),
                                                 top3=("top3", "mean"), mean_winner_rank=("winner_rank", "mean"),
                                                 logloss=("logloss", "mean"))
    base = res[res.variant == "all features"].set_index("year").logloss
    out["years_worse_than_all"] = [int((res[res.variant == v].set_index("year").logloss > base).sum()) for v in out.index]
    return out, res


def report(pf, pg, dg, val_years, top=20) -> str:
    def t(df, cols):
        return df[cols].round(3).to_string()
    return "\n".join([
        "# Feature importance checks (validation years only)", "",
        f"Validation: {val_years[0]}-{val_years[-1]} ({len(val_years)} Tours), each predicted by a forest trained on earlier Tours.", "",
        "## Permutation importance by group", "",
        "Shuffle a whole group among the riders of a Tour and re-score. d_logloss > 0 means the model got worse "
        "(it relied on the group). share_of_years_worse = fraction of Tours where it got worse.", "",
        "```", t(pg, ["d_logloss", "d_rank", "share_of_years_worse"]), "```", "",
        f"## Permutation importance, top {top} features", "", "```", t(pf.head(top), ["group", "d_logloss", "d_rank"]), "```", "",
        "Correlated features (points, rank and share) cover for each other when one is shuffled, so single "
        "features understate themselves; the group table is the fairer read.", "",
        "## Drop one group and retrain", "",
        "Average of 2 forest seeds. 'years_worse_than_all' counts Tours where the variant's log-loss is above the "
        "all-features model's.", "", "```", dg.round(3).to_string(), "```", "",
        "Differences of a few hundredths in log-loss are within noise (14 winners)."])
