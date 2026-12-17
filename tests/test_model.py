import numpy as np
import pandas as pd

from tof_pipeline import model


def _tour(year, n=12, winner=3, seed=0):
    rng = np.random.default_rng(seed + year)
    df = pd.DataFrame({c: rng.normal(size=n) for c in model.FEATURES})
    df[model.BASELINE] = np.arange(1, n + 1)
    df["y_winner"] = 0
    df.loc[winner, "y_winner"] = 1
    df["y_top3"] = 0
    df.loc[[winner, 5, 6], "y_top3"] = 1
    df["year"], df["race_id"], df["rider_id"], df["rider_name"] = year, f"t{year}", df.index.astype(str), "x"
    df["y_gc_rank"], df["train_ok"] = 1, True
    return df


def test_tour_scores_rank_and_ties():
    df = _tour(2020)
    s = pd.Series(np.arange(len(df), 0, -1, dtype=float))     # row 0 best, row 3 4th best
    r = model.tour_scores(df, s)
    assert r["winner_rank"] == 4 and r["top3"] == 0 and r["top10"] == 1


def test_ties_count_against_us():
    df = _tour(2020)
    r = model.tour_scores(df, pd.Series(np.ones(len(df))))
    assert r["winner_rank"] == len(df)    # a full tie is the worst case, not a free win
    s = pd.Series(np.ones(len(df)))
    s[0] = 2
    assert model.tour_scores(df, s)["winner_rank"] == len(df)


def test_walk_forward_never_trains_on_the_future(monkeypatch):
    df = pd.concat([_tour(y) for y in range(2010, 2016)], ignore_index=True)
    seen = []
    real = model.fit_predict

    def spy(train, test, seed=0, **p):
        seen.append((train.year.max(), test.year.min()))
        return real(train, test, seed, **p)
    monkeypatch.setattr(model, "fit_predict", spy)
    res = model.walk_forward(df, [2013, 2014, 2015], min_samples_leaf=2, max_features="sqrt")
    assert seen and all(tr < te for tr, te in seen)
    assert set(res.model) == {"forest", "baseline"} and len(res) == 6


def test_run_keeps_test_years_out_of_training():
    df = pd.concat([_tour(y) for y in range(2008, 2016)], ignore_index=True)
    df.loc[df.year == 2015, model.FEATURES[0]] = 1e6      # would dominate if it leaked into training
    r = model.run(df, test_from=2014, val_from=2011)
    assert r["val_years"] == [2011, 2012, 2013] and r["test_years"] == [2014, 2015]
    assert set(r["pred"].year) == {2014, 2015}
    assert abs(r["pred"].groupby("year").p_win_norm.sum() - 1).max() < 1e-9
    assert "Model report" in model.report(r)


def test_unusable_years_are_excluded():
    df = pd.concat([_tour(2010), _tour(2011)], ignore_index=True)
    df.loc[df.year == 2010, "train_ok"] = False
    assert set(model.usable(df).year) == {2011}


def test_oob_scores_run_and_are_reported():
    df = pd.concat([_tour(y) for y in range(2008, 2016)], ignore_index=True)
    r = model.run(df, test_from=2014, val_from=2011)
    assert r["oob"]["tours"] == 6 and 0 <= r["oob"]["top3"] <= 1
    assert "Out-of-bag" in model.report(r)
