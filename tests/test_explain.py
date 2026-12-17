import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier

pytest.importorskip("shap")
from tof_pipeline import explain as E  # noqa: E402


def _fit():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(400, 4)), columns=["points_12m", "age_at_start", "height_m", "noise"])
    y = (X.points_12m + 0.3 * rng.normal(size=400) > 1.2).astype(int)
    return HistGradientBoostingClassifier(max_depth=2, max_iter=40, random_state=0).fit(X, y), X


def test_shap_contributions_add_up_to_the_model_score():
    m, X = _fit()
    sv, base = E.shap_values(m, X)
    assert np.allclose(sv.sum(axis=1) + base, m.decision_function(X), atol=1e-6)


def test_global_importance_finds_the_driver_and_its_direction():
    m, X = _fit()
    sv, _ = E.shap_values(m, X)
    imp = E.global_importance(sv, X)
    assert imp.feature.iloc[0] == "points_12m" and abs(imp.share.sum() - 1) < 1e-9
    assert E.direction_word(imp.direction.iloc[0]) == "higher value raises the score"


def test_breakdown_and_comparison():
    m, X = _fit()
    sv, _ = E.shap_values(m, X)
    b = E.breakdown(sv[0], X.iloc[0], k=2)
    assert len(b) <= 4 and b.contribution.is_monotonic_decreasing
    d = E.compare_riders(sv[0], sv[1], list(X.columns), 3)
    assert len(d) == 3 and d.a_minus_b.abs().is_monotonic_decreasing
