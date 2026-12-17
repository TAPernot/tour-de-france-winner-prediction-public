"""Compare model families on validation years only, then score the chosen one on the test years once.

Same year-based protocol as model.py: every Tour is predicted by a model trained on earlier
Tours only. Candidates:
  forest      random forest, balanced class weights
  logreg_*    logistic regression (median imputation, standardised inputs, balanced weights)
  gbm / gbm_w gradient boosting (sklearn HistGradientBoosting), plain and with winners up-weighted
The choice uses validation years alone (lowest mean log-loss); the test years are scored once
afterwards, for the chosen model and the no-model baseline.
"""
from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import model as M
from .softmax import BoostedSoftmax, ConditionalLogit

log = logging.getLogger("tof.compare")
warnings.filterwarnings("ignore", message=".*'C' was deprecated.*", category=FutureWarning)  # C is right for sklearn < 1.10

WINNER_WEIGHT = 20.0


def _logreg(C):
    def fit(tr, seed, cols=None):
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                          LogisticRegression(C=C, class_weight="balanced", max_iter=2000))
        return m.fit(M._x(tr, cols), tr[M.TARGET])
    return fit


def _gbm(weighted):
    def fit(tr, seed, cols=None):
        m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, l2_regularization=1.0,
                                           min_samples_leaf=20, random_state=seed)
        w = np.where(tr[M.TARGET] == 1, WINNER_WEIGHT, 1.0) if weighted else None
        return m.fit(M._x(tr, cols), tr[M.TARGET], sample_weight=w)
    return fit


def _forest(tr, seed, cols=None):
    return M.make_forest(seed, min_samples_leaf=5, max_features="sqrt").fit(M._x(tr, cols), tr[M.TARGET])


def _clogit(alpha):
    return lambda tr, seed, cols=None: ConditionalLogit(alpha, cols).fit(tr, seed)


def _bsm(tr, seed, cols=None):
    return BoostedSoftmax(cols=cols).fit(tr, seed)


def predict(m, te: pd.DataFrame, cols) -> np.ndarray:
    """Win probability per row. Softmax models know the Tour; the others are per-rider."""
    if hasattr(m, "predict_tour_proba"):
        return m.predict_tour_proba(te)
    return m.predict_proba(M._x(te, cols))[:, 1]


CANDIDATES = {"forest": _forest, "logreg_C0.01": _logreg(0.01), "logreg_C0.1": _logreg(0.1),
              "logreg_C1": _logreg(1.0), "gbm": _gbm(False), "gbm_w": _gbm(True),
              "clogit_a10": _clogit(10.0), "clogit_a100": _clogit(100.0), "softmax_boost": _bsm}


def evaluate(df: pd.DataFrame, years: list[int], names=None, seed: int = 0, train_before: int | None = None, cols: list[str] | None = None) -> pd.DataFrame:
    """Per-year scores. train_before=None: expanding window. Otherwise one fixed training set (years < train_before)."""
    d = M.usable(df)
    rows = []
    for name in names or CANDIDATES:
        for y in years:
            tr = d[d.year < (train_before or y)]
            te = d[d.year == y]
            if tr.empty or te.empty:
                continue
            p = predict(CANDIDATES[name](tr, seed, cols), te, cols)
            rows.append({"year": y, "model": name, **M.tour_scores(te, p)})
    for y in years:
        te = d[d.year == y]
        if not te.empty:
            rows.append({"year": y, "model": "baseline", **M.baseline_scores(te)})
    return pd.DataFrame(rows)


def table(res: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({m: M.summarise(g) for m, g in res.groupby("model")}).T
    return out.sort_values("logloss", na_position="last")


def choose(val_table: pd.DataFrame) -> str:
    return val_table.drop(index="baseline", errors="ignore")["logloss"].astype(float).idxmin()


def paired(res: pd.DataFrame, a: str, b: str) -> tuple[int, int, int]:
    """Years where a's log-loss beats b's / loses / ties."""
    p = res.pivot(index="year", columns="model", values="logloss")
    d = (p[a] - p[b]).dropna()
    return int((d < -1e-9).sum()), int((d > 1e-9).sum()), int((d.abs() <= 1e-9).sum())


def run(df, val_from=2008, test_from=2022, seed=0):
    d = M.usable(df)
    val_years = sorted(y for y in d.year.unique() if val_from <= y < test_from)
    test_years = sorted(y for y in d.year.unique() if y >= test_from)
    val = evaluate(df, val_years, seed=seed)
    vt = table(val)
    best = choose(vt)
    test = evaluate(df, test_years, [best], seed, train_before=test_from)
    return {"val": val, "val_table": vt, "best": best, "test": test, "test_table": table(test),
            "val_years": val_years, "test_years": test_years}


def _fmt(t: pd.DataFrame) -> list[str]:
    rows = ["| model | Tours | winner 1st | top 3 | top 10 | mean rank | median rank | log-loss |", "|---|---|---|---|---|---|---|---|"]
    for m, s in t.iterrows():
        ll = "-" if pd.isna(s["logloss"]) else f"{s['logloss']:.2f}"
        rows.append(f"| {m} | {int(s['tours'])} | {s['top1']:.0%} | {s['top3']:.0%} | {s['top10']:.0%} | "
                    f"{s['mean_winner_rank']:.1f} | {s['median_winner_rank']:.1f} | {ll} |")
    return rows


def report(r: dict) -> str:
    v = r["val"]
    best = r["best"]
    others = [m for m in r["val_table"].index if m not in (best, "baseline")]
    pair = [f"- {best} vs {m}: better log-loss in {w} of {w + l + t} years" for m in others
            for (w, l, t) in [paired(v, best, m)]]
    pw = v.pivot(index="year", columns="model", values="winner_rank")
    cols = [best] + [m for m in ("forest", "baseline") if m != best]
    ly = r["test"].pivot(index="year", columns="model", values="winner_rank")
    return "\n".join([
        "# Model comparison", "",
        f"Validation: expanding window over {r['val_years'][0]}-{r['val_years'][-1]} "
        f"({len(r['val_years'])} Tours), each Tour predicted from earlier Tours only. Test years were not used to choose.", "",
        *_fmt(r["val_table"]), "",
        f"Chosen on validation (lowest mean log-loss): **{best}**.", "",
        "Head to head (paired by year, so a lucky year cannot decide):", *pair, "",
        "Validation winner rank by year (1 = predicted winner):", "",
        "| year | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols),
        *[f"| {y} | " + " | ".join(str(int(pw.loc[y, c])) for c in cols) + " |" for y in pw.index], "",
        f"## Test ({r['test_years'][0]}-{r['test_years'][-1]}), scored once, trained on Tours before {r['test_years'][0]}", "",
        *_fmt(r["test_table"]), "",
        "Winner rank by year: " + ", ".join(f"{y}: {int(ly.loc[y, best])} (baseline {int(ly.loc[y, 'baseline'])})" for y in ly.index), "",
        "Caution: one winner per Tour. Differences of a few percentage points are within noise.",
    ])
