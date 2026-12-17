import pandas as pd

from test_model import _tour
from tof_pipeline import compare, model


def _df():
    return pd.concat([_tour(y) for y in range(2008, 2016)], ignore_index=True)


def test_every_candidate_trains_and_scores():
    df = _df()
    res = compare.evaluate(df, [2014, 2015], seed=0)
    assert set(res.model) == set(compare.CANDIDATES) | {"baseline"}
    assert len(res) == 2 * (len(compare.CANDIDATES) + 1)


def test_fixed_training_set_never_includes_test_years():
    df = _df()
    seen = []
    orig = compare.CANDIDATES["forest"]
    compare.CANDIDATES["forest"] = lambda tr, seed, cols=None: (seen.append(tr.year.max()), orig(tr, seed, cols))[1]
    try:
        compare.evaluate(df, [2014, 2015], ["forest"], train_before=2014)
    finally:
        compare.CANDIDATES["forest"] = orig
    assert seen == [2013, 2013]


def test_run_chooses_on_validation_and_reports():
    r = compare.run(_df(), val_from=2011, test_from=2014)
    assert r["best"] in compare.CANDIDATES and set(r["test"].model) == {r["best"], "baseline"}
    assert set(r["val"].year) == {2011, 2012, 2013} and set(r["test"].year) == {2014, 2015}
    assert "Model comparison" in compare.report(r)
