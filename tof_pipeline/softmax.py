"""Softmax-per-Tour models: riders compete inside their own Tour.

A normal classifier asks "does this rider win?" for every row on its own, so two riders of the same
Tour can both get 70%. Here one scoring function gives each rider a score s, and within a Tour

    p(rider wins) = exp(s) / sum of exp(s) over that Tour's riders

so the probabilities add to 1 by construction and the model is trained to put the real winner on
top of *its own* field (loss = -log p(winner)). Two scorers:

  ConditionalLogit   s = w . x (a linear score; "conditional logit", L2-regularised)
  BoostedSoftmax     s = sum of small trees, fitted by gradient boosting on the same loss

Both expose predict_tour_proba(df): win probabilities per row, summing to 1 within each race_id.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.tree import DecisionTreeRegressor

from . import model as M


def _groups(df: pd.DataFrame) -> list[np.ndarray]:
    """Row positions of each Tour."""
    codes, _ = pd.factorize(df["race_id"])
    order = np.argsort(codes, kind="stable")
    bounds = np.flatnonzero(np.diff(codes[order])) + 1
    return np.split(order, bounds)


def tour_softmax(score: np.ndarray, groups: list[np.ndarray]) -> np.ndarray:
    p = np.empty_like(score, dtype=float)
    for g in groups:
        e = np.exp(score[g] - score[g].max())
        p[g] = e / e.sum()
    return p


class ConditionalLogit:
    def __init__(self, alpha: float = 10.0, cols: list[str] | None = None):
        self.alpha, self.cols = alpha, cols

    def fit(self, tr: pd.DataFrame, seed: int = 0):
        X = M._x(tr, self.cols)
        self.med_ = X.median().fillna(0.0)
        X = X.fillna(self.med_)
        self.mu_, self.sd_ = X.mean(), X.std().replace(0, 1.0).fillna(1.0)
        Z = ((X - self.mu_) / self.sd_).to_numpy()
        y = tr[M.TARGET].to_numpy(float)
        groups = _groups(tr)

        def loss(w):
            s = Z @ w
            p = tour_softmax(s, groups)
            ll = -sum(np.log(max(p[g][y[g] == 1].sum(), 1e-12)) for g in groups if y[g].sum() > 0)
            return ll + 0.5 * self.alpha * w @ w, Z.T @ (p - y) + self.alpha * w

        self.w_ = minimize(loss, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 300}).x
        return self

    def score(self, df: pd.DataFrame) -> np.ndarray:
        X = M._x(df, self.cols).fillna(self.med_)
        return (((X - self.mu_) / self.sd_).to_numpy()) @ self.w_

    def predict_tour_proba(self, df: pd.DataFrame) -> np.ndarray:
        return tour_softmax(self.score(df), _groups(df))

    def coefficients(self) -> pd.Series:
        return pd.Series(self.w_, index=M._x(pd.DataFrame(columns=self.cols or M.FEATURES), self.cols).columns).sort_values()


class BoostedSoftmax:
    """Gradient boosting of the softmax-per-Tour loss with small trees and Newton-style leaf values."""

    def __init__(self, n_rounds: int = 50, lr: float = 0.05, depth: int = 2, min_leaf: int = 40,
                 cols: list[str] | None = None):
        self.n_rounds, self.lr, self.depth, self.min_leaf, self.cols = n_rounds, lr, depth, min_leaf, cols

    def fit(self, tr: pd.DataFrame, seed: int = 0):
        X = M._x(tr, self.cols).to_numpy()
        y = tr[M.TARGET].to_numpy(float)
        groups = _groups(tr)
        s = np.zeros(len(tr))
        self.trees_ = []
        for _ in range(self.n_rounds):
            p = tour_softmax(s, groups)
            resid, hess = y - p, p * (1 - p) + 1e-6
            tree = DecisionTreeRegressor(max_depth=self.depth, min_samples_leaf=self.min_leaf,
                                         random_state=seed).fit(X, resid)
            leaf = tree.apply(X)
            val = {}
            for l in np.unique(leaf):
                m = leaf == l
                val[l] = float(np.clip(resid[m].sum() / hess[m].sum(), -2.0, 2.0))
            self.trees_.append((tree, val))
            s += self.lr * np.array([val[l] for l in leaf])
        return self

    def score(self, df: pd.DataFrame) -> np.ndarray:
        X = M._x(df, self.cols).to_numpy()
        s = np.zeros(len(df))
        for tree, val in self.trees_:
            s += self.lr * np.array([val.get(l, 0.0) for l in tree.apply(X)])
        return s

    def predict_tour_proba(self, df: pd.DataFrame) -> np.ndarray:
        return tour_softmax(self.score(df), _groups(df))
