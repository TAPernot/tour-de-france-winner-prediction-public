"""The frozen recipe (model_recipe.json): fit it, score it, and use it."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

from . import model as M

RECIPE_PATH = Path(__file__).resolve().parent.parent / "model_recipe.json"


def load_recipe(path: Path = RECIPE_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def training_rows(df: pd.DataFrame, before_year: int | None = None) -> pd.DataFrame:
    d = df[df["train_ok"].astype(bool) & (df["race_slug"] == "tour-de-france")]
    return d if before_year is None else d[d["year"] < before_year]


def fit_primary(recipe: dict, train: pd.DataFrame) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(**recipe["primary_model"]["params"]).fit(
        train[recipe["features"]].astype(float), train[M.TARGET])


def fit_forests(recipe: dict, train: pd.DataFrame) -> list[RandomForestClassifier]:
    c = recipe["comparison_models"]["forest"]
    return [RandomForestClassifier(random_state=s, n_jobs=-1, **c["params"]).fit(
        train[recipe["features"]].astype(float), train[M.TARGET]) for s in c["seeds"]]


def _norm(p: np.ndarray) -> np.ndarray:
    return p / p.sum()


def predict_tour(recipe: dict, primary, forests, tour: pd.DataFrame) -> pd.DataFrame:
    """Win probabilities for one Tour's riders (sum to 1 within the Tour)."""
    X = tour[recipe["features"]].astype(float)
    out = tour[["race_id", "year", "rider_id", "rider_name"]].copy()
    out["p_win"] = _norm(primary.predict_proba(X)[:, 1])
    if forests:
        out["p_win_forest"] = _norm(np.mean([_norm(f.predict_proba(X)[:, 1]) for f in forests], axis=0))
    out["predicted_rank"] = out["p_win"].rank(ascending=False, method="first").astype(int)
    return out.sort_values("predicted_rank")
