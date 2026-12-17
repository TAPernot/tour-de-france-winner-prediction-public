#!/usr/bin/env python3
"""Model interpretability with SHAP, for the frozen boosting model.

    python explain.py                      # global importance, one Tour's riders, why 2022's winner was missed
    python explain.py --year 2026 --miss-years 2022 2023
Writes data/model/interpretability/ (interpretability.md and charts). Needs: pip install -r requirements.txt
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from tof_pipeline import explain as E  # noqa: E402
from tof_pipeline import final as Fn  # noqa: E402
from tof_pipeline import model as M  # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parent
BLUE, ORANGE = "#2a6f97", "#b5651d"


def bar_chart(imp: pd.DataFrame, path: Path, top: int = 20) -> None:
    d = imp.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    ax.barh(d.feature, d.mean_abs_shap, color=BLUE, height=0.65)
    for y, v in enumerate(d.mean_abs_shap):
        ax.text(v + 0.005, y, f"{v:.2f}", va="center", fontsize=8)
    ax.set_title("Average push of each feature on a rider's score (mean |SHAP|, log-odds)", loc="left", fontsize=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=8)
    plt.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def rider_chart(b: pd.DataFrame, title: str, path: Path) -> None:
    d = b.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ax.barh([f"{f} = {v:.3g}" for f, v in zip(d.feature, d.value)], d.contribution,
            color=[BLUE if c > 0 else ORANGE for c in d.contribution], height=0.65)
    ax.axvline(0, color="#555", lw=0.8)
    ax.set_title(title, loc="left", fontsize=10)
    ax.set_xlabel("push on the rider's score (log-odds): blue up, orange down")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=8)
    plt.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None) -> int:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", type=Path, default=PROJECT_DIR / "data" / "clean" / "tour_features.csv")
    ap.add_argument("--model", type=Path, default=PROJECT_DIR / "data" / "model" / "final_model.joblib")
    ap.add_argument("--out-dir", type=Path, default=PROJECT_DIR / "data" / "model" / "interpretability")
    ap.add_argument("--year", type=int, help="Tour whose riders are explained one by one (default: the latest raced)")
    ap.add_argument("--miss-years", type=int, nargs="*", default=[2022], help="Tours where the winner was ranked low: why?")
    a = ap.parse_args(argv)
    try:
        import shap  # noqa: F401
    except ImportError:
        print("shap is not installed: pip install -r requirements.txt", file=sys.stderr)
        return 1
    a.out_dir.mkdir(parents=True, exist_ok=True)
    recipe = Fn.load_recipe()
    cols = recipe["features"]
    df = pd.read_csv(a.features)
    bundle = joblib.load(a.model)
    tours = Fn.training_rows(df)

    # 1. the fitted model on every usable Tour: global importance and direction
    X = tours[cols].astype(float)
    sv, base = E.shap_values(bundle["primary"], X)
    imp = E.global_importance(sv, X)
    imp.to_csv(a.out_dir / "global_importance.csv", index=False)
    bar_chart(imp, a.out_dir / "global_importance.png")
    by_group = imp.groupby("group").mean_abs_shap.sum().sort_values(ascending=False)
    by_group = (by_group / by_group.sum()).round(3)
    top = imp.head(15).assign(reading=lambda d: d.direction.map(E.direction_word))

    # 2. one Tour, rider by rider. A raced Tour is explained with the model refitted on earlier Tours only
    #    (the forecast of the time); an upcoming Tour with the saved model.
    year = a.year or int(tours.year.max())
    te = tours[tours.year == year].reset_index(drop=True)
    if te.empty:
        te = df[(df.race_slug == "tour-de-france") & (df.year == year)].reset_index(drop=True)
        mdl, note = bundle["primary"], "saved model"
    else:
        mdl, note = Fn.fit_primary(recipe, Fn.training_rows(df, year)), f"model refitted on Tours before {year}"
    Xt = te[cols].astype(float)
    svt, _ = E.shap_values(mdl, Xt)
    p = mdl.predict_proba(Xt)[:, 1]
    te = te.assign(score=p / p.sum()).sort_values("score", ascending=False).reset_index()
    sections = []
    for i in range(3):
        r = te.iloc[i]
        b = E.breakdown(svt[int(r["index"])], Xt.iloc[int(r["index"])])
        rider_chart(b, f"{r.rider_name}, Tour {year}: what pushed the score", a.out_dir / f"rider_{year}_{i + 1}.png")
        sections.append(f"**{r.rider_name}** ({r.score:.0%}): " + "; ".join(
            f"{f} = {v:.3g} ({c:+.2f})" for f, v, c in zip(b.feature, b.value, b.contribution)))

    # 3. why was the real winner missed? Model refitted on earlier Tours only, so it is the forecast of the time
    miss_lines = []
    for y in a.miss_years:
        tr, ty = Fn.training_rows(df, y), tours[tours.year == y].reset_index(drop=True)
        if tr.empty or ty.empty or not (ty[M.TARGET] == 1).any():
            continue
        m = Fn.fit_primary(recipe, tr)
        Xy = ty[cols].astype(float)
        sy, _ = E.shap_values(m, Xy)
        pr = m.predict_proba(Xy)[:, 1]
        order = np.argsort(-pr)
        fav, win = int(order[0]), int(np.flatnonzero(ty[M.TARGET].to_numpy() == 1)[0])
        rank = int(np.flatnonzero(order == win)[0]) + 1
        if fav == win:
            miss_lines.append(f"**{y}**: the model ranked the winner, {ty.rider_name[win]}, first.")
            continue
        d = E.compare_riders(sy[fav], sy[win], cols, 6)
        miss_lines.append(f"**{y}**: the model's favourite was {ty.rider_name[fav]}; the winner {ty.rider_name[win]} was ranked {rank}. "
                          "Features that put the favourite ahead of the winner: " + "; ".join(
                              f"{f} ({ty.loc[fav, f]:.3g} vs {ty.loc[win, f]:.3g}, {v:+.2f})" for f, v in zip(d.feature, d.a_minus_b)))

    # 4. plain-language benchmark: standardised logistic coefficients
    from logistic_check import fit_logistic
    lg = fit_logistic(tours, cols)
    coef = pd.Series(lg[-1].coef_[0], index=cols).sort_values(key=np.abs, ascending=False)

    text = "\n".join([
        "# Interpretability", "",
        "SHAP splits each rider's score (log-odds, before the win probabilities are normalised over the field) into pushes from each "
        "feature that add up exactly. It describes the model, not cause and effect, and correlated features share credit.", "",
        "## What the model relies on overall", "",
        "Model fitted on all usable Tours (in-sample, so this describes the model, not how well it forecasts).", "",
        "![global importance](global_importance.png)", "",
        "Share of total importance by feature group:", "", "```", by_group.to_string(), "```", "",
        "Top 15 features, with the direction of the effect (rank correlation between the value and its SHAP push):", "", "```",
        top[["feature", "group", "mean_abs_shap", "reading"]].round(3).to_string(index=False), "```", "",
        f"## Tour {year}: the three highest-scoring riders ({note})", "",
        *[f"- {s}" for s in sections], "",
        "Charts: rider_%d_1.png to rider_%d_3.png. Numbers in brackets are pushes in log-odds; positive raises the score." % (year, year), "",
        "## Why the winner was missed (model refitted on earlier Tours only)", "", *[f"- {s}" for s in miss_lines], "",
        "## Plain-language benchmark: logistic regression", "",
        "Standardised coefficients: how much the log-odds of winning move per one standard deviation of the feature, others held fixed "
        "(positive = higher value, better chance). This model is much less accurate than boosting; it is here to be readable.", "",
        "```", coef.head(15).round(2).to_string(), "```"])
    (a.out_dir / "interpretability.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
