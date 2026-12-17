"""Model interpretability: why the frozen boosting model favours who it does.

SHAP gives, for each rider, how much every feature pushed that rider's score above or below the average rider's. Scores
are in log-odds (the model's raw output, before the win probabilities are normalised over the field), and the
contributions add up exactly: base value + sum of contributions = score. SHAP describes the model, not cause and effect,
and correlated features share credit between them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import features as F


def shap_values(model, X: pd.DataFrame):
    """(contributions, base value) for a fitted tree model; contributions[i, j] is feature j's push on row i."""
    import shap
    ex = shap.TreeExplainer(model)
    sv = ex.shap_values(X)
    base = float(np.ravel(ex.expected_value)[0])
    return np.asarray(sv, dtype=float), base


def global_importance(sv: np.ndarray, X: pd.DataFrame) -> pd.DataFrame:
    """Mean |SHAP| per feature, its feature group, and the direction (correlation of value with contribution)."""
    rows = []
    for j, c in enumerate(X.columns):
        x, s = X[c].to_numpy(float), sv[:, j]
        ok = ~np.isnan(x)
        corr = np.corrcoef(pd.Series(x[ok]).rank(), pd.Series(s[ok]).rank())[0, 1] if ok.sum() > 10 and np.ptp(x[ok]) > 0 and np.ptp(s[ok]) > 0 else np.nan
        rows.append({"feature": c, "group": F.GROUP.get(c, "?"), "mean_abs_shap": float(np.abs(s).mean()), "direction": corr})
    out = pd.DataFrame(rows).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    out["share"] = out["mean_abs_shap"] / out["mean_abs_shap"].sum()
    return out


def direction_word(corr: float) -> str:
    if np.isnan(corr):
        return "unclear"
    return "higher value raises the score" if corr > 0.2 else "higher value lowers the score" if corr < -0.2 else "mixed or non-linear"


def breakdown(sv_row: np.ndarray, x_row: pd.Series, k: int = 6) -> pd.DataFrame:
    """The k biggest pushes up and down for one rider."""
    d = pd.DataFrame({"feature": x_row.index, "value": x_row.to_numpy(), "contribution": sv_row})
    d = d.reindex(d["contribution"].abs().sort_values(ascending=False).index)
    return pd.concat([d[d.contribution > 0].head(k), d[d.contribution < 0].head(k)]).sort_values("contribution", ascending=False)


def compare_riders(sv_a: np.ndarray, sv_b: np.ndarray, cols, k: int = 8) -> pd.DataFrame:
    """Features that explain why rider A scores above rider B (positive = favours A)."""
    d = pd.DataFrame({"feature": cols, "a_minus_b": sv_a - sv_b})
    return d.reindex(d["a_minus_b"].abs().sort_values(ascending=False).index).head(k)
