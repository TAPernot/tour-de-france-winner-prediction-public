"""Step 4: random forest for the Tour winner, validated by year.

Rows are riders of one Tour. The split is always by Tour year, never random, so a model
is only ever scored on a Tour later than every Tour it trained on:

  * test years (default 2022 and later): locked away, scored once at the end;
  * validation years (default 2012-2021): expanding window. For each year Y the model is
    trained on every usable Tour before Y and scored on Y. The mean over those years
    chooses the hyperparameters;
  * the final model is trained on every usable Tour before the first test year.

Scores are per Tour (accuracy would say nothing: 1 rider in ~180 wins): where the real
winner lands when the field is sorted by predicted probability.
"""
from __future__ import annotations

import itertools
import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from . import features

log = logging.getLogger("tof.model")

TARGET = "y_winner"
FEATURES = features.FEATURE_COLUMNS
BASELINE = "stage_races_rank_in_field"      # lower = better: our own points rank among starters
GRID = {"min_samples_leaf": [5, 20], "max_features": ["sqrt", 0.3]}


def _x(df: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    return df[cols or FEATURES].astype(float)        # bools -> 0/1; NaN stays (the forest handles it)


def make_forest(seed: int = 0, n_estimators: int = 300, **params) -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=n_estimators, class_weight="balanced_subsample",
                                  n_jobs=-1, random_state=seed, **params)


def oob_scores(train: pd.DataFrame, seed: int = 0, **params) -> dict:
    """Out-of-bag evaluation on the training years, for comparison only.

    Each rider is scored by the trees that did not see that rider. But those trees did see
    the rider's Tour rivals, and the features are relative to the field, so the Tour itself
    is not held out. Treat it as an optimistic upper bound, not as a forecast of a future Tour.
    """
    m = make_forest(seed, oob_score=True, **params).fit(_x(train), train[TARGET])
    p = pd.Series(m.oob_decision_function_[:, 1], index=train.index)
    rows = [tour_scores(g, p[g.index].fillna(0)) for _, g in train.groupby("year")]
    out = summarise(pd.DataFrame(rows))
    out["tours"] = len(rows)
    return out


def fit_predict(train: pd.DataFrame, test: pd.DataFrame, seed: int = 0, **params):
    """Train on `train`, return (fitted model, win probability for each row of test)."""
    m = make_forest(seed, **params).fit(_x(train), train[TARGET])
    return m, m.predict_proba(_x(test))[:, 1]


def tour_scores(df: pd.DataFrame, score: pd.Series) -> dict:
    """Metrics for one Tour. df: that Tour's riders; score: higher = more likely to win."""
    s = pd.Series(np.asarray(score, float), index=df.index)
    win = df[df[TARGET] == 1].index
    out = {"n_riders": len(df)}
    if len(win) != 1:
        return out
    w = win[0]
    rank = int((s >= s[w]).sum())                          # includes the winner; ties count against us
    p = s.clip(lower=1e-6)
    p = p / p.sum()
    top3 = df[df["y_top3"] == 1].index
    pred3 = s.sort_values(ascending=False, kind="stable").index[:3]
    out.update(winner_rank=rank, top1=int(rank == 1), top3=int(rank <= 3), top10=int(rank <= 10),
               winner_prob=float(p[w]), logloss=float(-np.log(p[w])),
               podium_overlap=len(set(top3) & set(pred3)) / 3)
    return out


def baseline_scores(te: pd.DataFrame) -> dict:
    """Rank by the points rank alone. It gives no probabilities, so no log-loss."""
    r = tour_scores(te, -te[BASELINE].fillna(te[BASELINE].max() + 1))
    r.update(logloss=np.nan, winner_prob=np.nan)
    return r


def summarise(per_tour: pd.DataFrame) -> dict:
    d = per_tour.dropna(subset=["winner_rank"])
    return {"tours": len(d), "top1": d.top1.mean(), "top3": d.top3.mean(), "top10": d.top10.mean(),
            "mean_winner_rank": d.winner_rank.mean(), "median_winner_rank": d.winner_rank.median(),
            "logloss": d.logloss.mean(), "podium_overlap": d.podium_overlap.mean()}


def usable(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["train_ok"].astype(bool)]


def walk_forward(df: pd.DataFrame, years: list[int], seed: int = 0, **params) -> pd.DataFrame:
    """Expanding window: for each year, train on usable Tours before it, score on it."""
    d = usable(df)
    rows = []
    for y in years:
        tr, te = d[d.year < y], d[d.year == y]
        if te.empty or tr.empty:
            continue
        _, p = fit_predict(tr, te, seed, **params)
        rows.append({"year": y, "model": "forest", **tour_scores(te, p)})
        rows.append({"year": y, "model": "baseline", **baseline_scores(te)})
    return pd.DataFrame(rows)


def tune(df: pd.DataFrame, val_years: list[int], seed: int = 0) -> tuple[dict, pd.DataFrame]:
    """Try each grid setting on the validation years. Best = lowest mean log-loss."""
    rows = []
    for vals in itertools.product(*GRID.values()):
        params = dict(zip(GRID, vals))
        res = walk_forward(df, val_years, seed, **params)
        s = summarise(res[res.model == "forest"])
        rows.append({**params, **s})
        log.info("validation %s -> log-loss %.3f, top3 %.2f", params, s["logloss"], s["top3"])
    table = pd.DataFrame(rows).sort_values("logloss").reset_index(drop=True)
    best = {k: table.loc[0, k] for k in GRID}
    best["min_samples_leaf"] = int(best["min_samples_leaf"])
    if not isinstance(best["max_features"], str):
        best["max_features"] = float(best["max_features"])
    return best, table


def run(df: pd.DataFrame, test_from: int = 2022, val_from: int = 2012, seed: int = 0):
    """Everything: tune on validation years, final fit before test_from, score the test years."""
    d = usable(df)
    val_years = sorted(y for y in d.year.unique() if val_from <= y < test_from)
    test_years = sorted(y for y in d.year.unique() if y >= test_from)
    best, grid = tune(df, val_years, seed)
    train = d[d.year < test_from]
    rows, preds = [], []
    model = None
    for y in test_years:
        te = d[d.year == y]
        model, p = fit_predict(train, te, seed, **best)   # one fixed training set: nothing from test_from on
        rows.append({"year": y, "model": "forest", **tour_scores(te, p)})
        rows.append({"year": y, "model": "baseline", **baseline_scores(te)})
        preds.append(te[["race_id", "year", "rider_id", "rider_name", TARGET, "y_gc_rank"]].assign(p_win=p))
    test = pd.DataFrame(rows)
    pred = pd.concat(preds)
    pred["p_win_norm"] = pred.p_win / pred.groupby("year").p_win.transform("sum")
    pred["predicted_rank"] = pred.groupby("year").p_win.rank(ascending=False, method="first").astype(int)
    model = make_forest(seed, **best).fit(_x(train), train[TARGET])
    imp = pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False)
    val = walk_forward(df, val_years, seed, **best)
    oob = oob_scores(train, seed, **best)
    return {"oob": oob, "best": best, "grid": grid, "val": val, "test": test, "pred": pred, "importance": imp,
            "model": model, "val_years": val_years, "test_years": test_years}


def report(r: dict) -> str:
    def block(res):
        rows = []
        for m in ("forest", "baseline"):
            s = summarise(res[res.model == m])
            rows.append(f"| {m} | {s['tours']} | {s['top1']:.0%} | {s['top3']:.0%} | {s['top10']:.0%} | "
                        f"{s['mean_winner_rank']:.1f} | {s['median_winner_rank']:.0f} | {'-' if np.isnan(s['logloss']) else format(s['logloss'], '.2f')} |")
        return ["| model | Tours | winner 1st | in top 3 | in top 10 | mean winner rank | median | log-loss |",
                "|---|---|---|---|---|---|---|---|", *rows]
    t = r["test"].pivot(index="year", columns="model", values="winner_rank")
    out = ["# Model report", "",
           f"Random forest on `{TARGET}`, class_weight balanced_subsample, 300 trees. Split by Tour year.",
           f"Hyperparameters chosen on validation years {r['val_years'][0]}-{r['val_years'][-1]} "
           f"(expanding window, lowest mean log-loss): `{r['best']}`.", "",
           "Baseline = rank by our own stage-race points among the starters (no model).",
           "A random guess puts the winner at rank ~90 of ~185; the log-loss of a uniform guess is ~5.2. The baseline gives no probabilities, so no log-loss.", "",
           f"## Validation ({r['val_years'][0]}-{r['val_years'][-1]})", "", *block(r["val"]), "",
           f"## Test ({r['test_years'][0]}-{r['test_years'][-1]}, scored once)", "", *block(r["test"]), "",
           "## Out-of-bag evaluation (for comparison, not used for any decision)", "",
           f"Scored on the {r['oob']['tours']} training Tours with the out-of-bag predictions of the final forest: "
           f"winner ranked 1st in {r['oob']['top1']:.0%}, top 3 in {r['oob']['top3']:.0%}, "
           f"mean winner rank {r['oob']['mean_winner_rank']:.1f} (median {r['oob']['median_winner_rank']:.0f}), log-loss {r['oob']['logloss']:.2f}.", "",
           "Why we do not rely on it: each rider is scored by trees that did not see that rider, but "
           "did see the same Tour's other riders, and the features are measured relative to the field "
           "(rank and share within the Tour). So the Tour is never truly held out, which in principle "
           "flatters the model, and the rows are not independent. It also mishandles rare winners: "
           "a winner that no out-of-bag tree votes for ties with the whole field and counts as last, "
           "which inflates the mean rank (compare the median). The year-based validation and test "
           "above mimic predicting a future Tour, so they are the numbers to trust.", "",
           "Where the real winner finished in our ranking (1 = predicted winner):", "",
           "| year | forest | baseline |", "|---|---|---|",
           *[f"| {y} | {int(t.loc[y,'forest'])} | {int(t.loc[y,'baseline'])} |" for y in t.index], "",
           "## Grid (validation)", "", "```", r["grid"].round(3).to_string(index=False), "```", "",
           "## Top 15 features (impurity importance; a guide, not proof)", "",
           *[f"- `{k}` {v:.3f}" for k, v in r["importance"].head(15).items()], "",
           "Few winners (one per Tour) make every number noisy: read the per-year table, not just the mean."]
    return "\n".join(out)
