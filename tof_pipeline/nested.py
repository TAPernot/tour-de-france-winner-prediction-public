"""Nested feature selection: an honest score for "choose features, then fit".

Choosing features with importance measured on the validation years, then scoring on those same years,
flatters the result. Here the whole choice is repeated inside every validation year Y using only earlier years:

  1. cluster correlated features on Tours before Y, keep one per cluster;
  2. permutation importance of the survivors, measured out-of-time on the `inner_years` Tours just before Y
     (a forest trained on the Tours before each of those years, one feature shuffled at a time);
  3. keep features whose shuffling hurts log-loss by more than `min_importance`;
  4. fit on all Tours before Y with the chosen features, score Y.

Y itself and everything after it never enters steps 1-4. The feature list can differ from year to year.
Also scores a blend (average of forest and boosting probabilities).
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from . import clusters as K
from . import features as F
from . import importance as I
from . import model as M

log = logging.getLogger("tof.nested")
GBM_PARAMS = dict(max_depth=2, learning_rate=0.1, max_iter=150, min_samples_leaf=20, l2_regularization=10.0)


def select_features(df: pd.DataFrame, year: int, inner_years: int = 4, min_importance: float = 0.001,
                    repeats: int = 2, min_features: int = 5, candidates: list[str] | None = None) -> dict:
    d = M.usable(df)
    cl = K.cluster_features(df, before=year)
    cols = K.kept(cl)
    if candidates is not None:
        cols = [c for c in cols if c in candidates]
    avail = sorted(y for y in d.year.unique() if y < year)
    inner = avail[-inner_years:]
    pf, _ = I.permutation(df, inner, features=cols, repeats=repeats, group_repeats=0)
    keep = pf.index[pf.d_logloss > min_importance].tolist()
    if len(keep) < min_features:
        keep = pf.index[:min_features].tolist()
    return {"clustered": cols, "selected": keep}


def _norm(p: np.ndarray) -> np.ndarray:
    return p / p.sum()


def fit_predict_both(tr, te, cols, seeds=(0, 1, 2)):
    """Forest per seed, boosting, and their average (each normalised within the Tour)."""
    pf = [M.make_forest(s, min_samples_leaf=5, max_features="sqrt").fit(tr[cols].astype(float), tr[M.TARGET])
          .predict_proba(te[cols].astype(float))[:, 1] for s in seeds]
    g = HistGradientBoostingClassifier(random_state=0, **GBM_PARAMS).fit(tr[cols].astype(float), tr[M.TARGET])
    pg = g.predict_proba(te[cols].astype(float))[:, 1]
    return pf, pg


def run(df: pd.DataFrame, years: list[int], seeds=(0, 1, 2), inner_years: int = 4, fixed_sets: dict | None = None) -> pd.DataFrame:
    d = M.usable(df)
    all_feats = list(F.FEATURE_COLUMNS)
    rows, chosen = [], {}
    for y in years:
        tr, te = d[d.year < y], d[d.year == y]
        sel = select_features(df, y, inner_years)
        chosen[y] = sel
        variants = {"all features": all_feats, "nested: clusters": sel["clustered"], "nested: clusters + importance": sel["selected"]}
        variants.update(fixed_sets or {})
        for name, cols in variants.items():
            pf, pg = fit_predict_both(tr, te, cols, seeds)
            per_seed = [M.tour_scores(te, _norm(p))["logloss"] for p in pf]
            f_avg = _norm(np.mean([_norm(p) for p in pf], axis=0))
            for model, p in (("forest", f_avg), ("gbm", _norm(pg)), ("blend", _norm((f_avg + _norm(pg)) / 2))):
                rows.append({"year": y, "features": name, "model": model, "n_features": len(cols),
                             "seed_sd_logloss": float(np.std(per_seed)) if model == "forest" else np.nan,
                             **M.tour_scores(te, p)})
        log.info("%d: %d clustered, %d selected", y, len(sel["clustered"]), len(sel["selected"]))
    out = pd.DataFrame(rows)
    out.attrs["chosen"] = chosen
    return out


def summary(res: pd.DataFrame) -> pd.DataFrame:
    g = res.groupby(["features", "model"], sort=False)
    return g.agg(n_features=("n_features", "mean"), top1=("top1", "mean"), top3=("top3", "mean"),
                 mean_winner_rank=("winner_rank", "mean"), logloss=("logloss", "mean"),
                 seed_sd=("seed_sd_logloss", "mean")).reset_index()


def feature_stability(chosen: dict) -> pd.Series:
    """Share of validation years in which each feature was selected."""
    n = len(chosen)
    c = pd.Series([f for s in chosen.values() for f in s["selected"]]).value_counts() / n
    return c.round(2)
