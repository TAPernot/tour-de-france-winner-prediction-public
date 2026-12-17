"""Within-Tour probability calibration: one temperature per model.

A model's probabilities p for the riders of a Tour are rescaled as  q ~ p ** (1 / T)  and renormalised so they
sum to 1 within the Tour. T > 1 flattens an over-confident model, T < 1 sharpens an under-confident one;
T = 1 leaves it as is. The rank order never changes, so top-1/top-3 are unaffected: only log-loss moves.

To keep it honest, T for validation year Y is fitted only on earlier validation years' out-of-time
predictions (expanding window). The first `burn_in` years keep T = 1.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from . import compare as C
from . import model as M


def temper(p: np.ndarray, T: float) -> np.ndarray:
    q = np.clip(p, 1e-9, None) ** (1.0 / T)
    return q / q.sum()


def _winner_nll(tours: list[tuple[np.ndarray, int]], T: float) -> float:
    return float(np.mean([-np.log(max(temper(p, T)[w], 1e-12)) for p, w in tours]))


def fit_temperature(tours: list[tuple[np.ndarray, int]]) -> float:
    r = minimize_scalar(lambda lt: _winner_nll(tours, float(np.exp(lt))), bounds=(-1.5, 1.8), method="bounded")
    return float(np.exp(r.x))


def out_of_time_probs(df, years, name, cols, seed=0) -> dict[int, tuple[np.ndarray, int, pd.DataFrame]]:
    d = M.usable(df)
    out = {}
    for y in years:
        tr, te = d[d.year < y].copy(), d[d.year == y].reset_index(drop=True)
        p = C.predict(C.CANDIDATES[name](tr, seed, cols), te, cols)
        out[y] = (p, int(te.index[te[M.TARGET] == 1][0]), te)
    return out


def calibrated_scores(preds: dict, burn_in: int = 4) -> pd.DataFrame:
    """Raw (just renormalised) vs calibrated log-loss per validation year."""
    years = sorted(preds)
    rows = []
    for i, y in enumerate(years):
        p, w, te = preds[y]
        past = [(preds[k][0], preds[k][1]) for k in years[:i]]
        T = fit_temperature(past) if i >= burn_in else 1.0
        raw, cal = temper(p, 1.0), temper(p, T)
        rows.append({"year": y, "T": T, "logloss_raw": -np.log(max(raw[w], 1e-12)), "logloss_cal": -np.log(max(cal[w], 1e-12)),
                     "rank": 1 + int((cal > cal[w]).sum())})
    return pd.DataFrame(rows)
