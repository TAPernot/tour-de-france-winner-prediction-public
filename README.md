# Tour de France winner prediction

![Results overview](docs/img/overview.png)

**Results page:** open [`docs/index.html`](docs/index.html) in a browser (one file, no downloads; charts follow light or dark mode).

| | |
|---|---|
| Test Tours 2022-2026 (scored once, recipe frozen first) | winner ranked first in 3 of 5, log-loss 1.35 |
| Validation Tours 2008-2021 | log-loss 2.16, winner first in 5 of 14, top 3 in 9 of 14 |
| Model | boosted trees, 67 features known on the first day of the race |

---

# Tour de France winner prediction: data collection pipeline

Collect the data needed to answer
*"Can historical race performance, rider characteristics and route difficulty be used
to predict the overall winner of the Tour de France before the race begins?"*

The pipeline downloads raw data through official APIs, keeps an untouched copy, and
builds tidy, keyed CSV tables ready to load into the relational database (step 2).
Every table and column is described in [`data_dictionary.md`](data_dictionary.md),
including whether it is known **before** the race (usable as a feature) or only after
(usable only from earlier races).

## Sources

| source | gives |
|---|---|
| **Wikipedia** (MediaWiki API) | For every Tour: all ~180 starters with bib, team, age, birth date, final position or the stage they abandoned on, and time gap; the stage list (date, course, distance, type). Same rider lists for the Giro and Vuelta. Top-10 GC, dates and stage winners of 7 pre-Tour stage races (Dauphiné, Suisse, Paris-Nice, Tirreno, Catalunya, Basque Country, Romandie), plus Giro and Vuelta stage winners. Top 10 of 9 one-day classics (the 5 monuments, Strade Bianche, Amstel, Flèche Wallonne, San Sebastián). Official season-end UCI ranking 2005-2018 (top 10-25). |
| **Wikidata** (API) | Birth date, height, weight per rider; coordinates of stage finish towns |
| **NASA POWER** (climatology API) | Climate normals at each stage finish for that month: mean and max temperature, rainfall, wind speed and direction. Known before the race. |
| **Open-Meteo** (archive + geocoding APIs) | Actual stage-day weather (post-race reference only); coordinates for finish towns Wikidata lacks |
| **TidyTuesday 2020-04-07** (GitHub CSVs) | Winners 1903-2019 with height/weight/age, stage types 1903-2017, per-rider stage placings 1903-2019; also a cross-check of the winners |

Default window: Tours from **1990** to the last finished Tour (2026). Change with `--start-year`.

## Setup

```bash
git clone https://github.com/TAPernot/tour-de-france-winner-prediction-public.git
cd tour-de-france-winner-prediction-public
uv venv --python 3.15                 # creates .venv in the repo folder (only once)
source .venv/bin/activate             # again in every new terminal
uv pip install -r requirements.txt
python -m pytest tests -q             # offline tests, < 1 s
TOF_LIVE=1 python -m pytest tests -q -k live    # 5 real API calls: checks Wikipedia is reachable
```

Before the first real run, create a file `contact.txt` next to `collect_data.py` holding
your email or a project URL (or set `TOF_CONTACT`). Wikimedia asks API users to identify
themselves this way; it is only sent to Wikipedia/Wikidata in the request header, and
`contact.txt` is git-ignored.

## Run

```bash
python collect_data.py --start-year 2022     # quick first run, about 1-2 minutes
python collect_data.py                       # full 1990-2026, about 40-60 minutes the first time
python collect_data.py --upcoming 2027       # also the 2027 route and riders once Wikipedia has them
python collect_data.py --offline             # rebuild tables from the cache, no network
python collect_data.py --help                # all options
```

Every API answer is cached in `data/raw/`, so an interrupted run resumes where it
stopped and later runs only download what is new. Requests are spaced 1 s apart.

## Output

```
data/
  raw/
    wikipedia/ wikidata/ nasa_power/ open_meteo/ tidytuesday/   untouched answers + _manifest.csv
  clean/
    races.csv  stages.csv  stage_weather.csv  startlists.csv  results.csv
    tour_participation.csv      <- one row per rider per Tour, target is_winner
    riders.csv  rider_crosswalk.csv
    stage_wins.csv              stage winners: Tour, Giro, Vuelta, week races
    race_points.csv             our UCI-style points, one row per top-10 place or stage win
    tour_form_points.csv        per Tour starter: points and rank over the 365 days before the start
    uci_rankings_official.csv   official season-end ranking 2005-2018, to check our points
    tt_winners.csv  tt_stages.csv  tt_stage_results.csv
    _validation_report.md       row counts + checks (unique keys, one winner per Tour,
                                Wikipedia vs TidyTuesday winners, coverage)
    _run_info.json              options used + Wikipedia pages that do not exist
```

## Database (step 2)

```bash
python build_db.py                                   # data/clean/*.csv -> data/tof.db (SQLite, ~10 s)
python build_db.py --query db/queries/training_table.sql   # build, then print a query's first rows
sqlite3 data/tof.db                                  # or open it in DB Browser for SQLite
```

`db/schema.sql` defines every table with its primary key, foreign keys and CHECK rules
(allowed statuses, ranks >= 1, plausible heights, ...). The build loads into a temporary
file, checks every key and rule, and only replaces `data/tof.db` when all pass; otherwise
it prints the offending rows. Two views are the starting point for features:
`v_tour_starters` (one row per starter: age at start, height, points, target) and
`v_tour_route` (per Tour: mountain stages, time-trial km, hot stages). `db/queries/` has
example feature queries (previous Tours, pre-Tour form, a first training table), each
using only information from before the Tour starts. The diagram is in the data dictionary.

From Python:

```python
import sqlite3, pandas as pd
con = sqlite3.connect("data/tof.db")
df = pd.read_sql(open("db/queries/training_table.sql").read(), con)
```

## Features (step 3)

```bash
python tour_features.py          # data/tof.db -> table tour_features + data/clean/tour_features.csv
python tour_features.py --help   # --check-years, --skip-leakage-check, --no-db-table, ...
```

One row per rider per Tour: 70 features (rider history, recent form, official rank, profile,
team strength, route, rider-by-route fit), three targets (`y_winner`, `y_top3`, `y_top10`)
and `y_gc_rank`. Counts and points also come as within-Tour ranks and shares, so years are
comparable and nothing needs normalising for a random forest. Train only on rows with
`train_ok = 1` (this drops the annulled 1999-2005 results and unraced Tours).

Every feature is "as of" the Tour's start. Before writing anything the script proves it:
for a few Tours it deletes everything dated on or after the start, rebuilds the features
and requires identical values; a leak stops the run. `data/clean/_feature_report.md` lists
coverage and single-feature strength per column. `build_db.py` rebuilds `tof.db`, so rerun
`tour_features.py` after it. Column meanings are in the data dictionary (table `tour_features`).

## Model (step 4)

```bash
pip install -r requirements.txt   # adds scikit-learn
python train_model.py             # tune on 2012-2021, test on 2022 onwards -> data/model/
```

Random forest (balanced class weights) predicting `y_winner`. The split is always by Tour
year: hyperparameters are chosen by expanding-window validation (train on every usable Tour
before year Y, score Y), then the final model trains on everything before the test years
and is scored once on 2022 onwards. Scores are per Tour (where the real winner lands in the
ranking, and log-loss of the normalised win probability), next to a no-model baseline that
just ranks riders by our stage-race points. Outputs: `report.md`, `test_predictions.csv`,
`scores_by_year.csv`, `feature_importance.csv`, `model.joblib`.

`python compare_models.py` compares the forest with logistic regression and gradient boosting
on the validation years (2008-2021) with the same year-based protocol, picks the best by
log-loss, then scores that model on the test years once (`data/model/model_comparison.md`).

`python importance_checks.py` (about 20 minutes) runs two checks on the validation years only:
permutation importance (shuffle a feature or group among a Tour's riders and re-score) and
drop-one-group (retrain without a group). It writes `data/model/importance_checks.md`.

`python reduce_features.py` clusters features that say nearly the same thing (correlation from
Tours before 2008 only), keeps one per cluster (70 -> 50), and re-scores forest, gradient
boosting and logistic regression on the validation years with each set, plus permutation
importance on the reduced set (`data/model/reduced_features.md`, `feature_clusters.csv`).

`python final_features.py` then drops the cluster representatives whose permutation importance is
about zero (70 -> 50 -> 22 features) and re-validates (`data/model/final_features.md`, list in
`final_features.txt`). Importance comes from the validation years, so that score is optimistic;
only the test years are a clean check.

`python improve_model.py` (validation years only) tests three ideas: new features (Dauphine / Tour de
Suisse rank, points in the last 90 days, margin over the next-best rider), softmax-per-Tour models
(`tof_pipeline/softmax.py`: riders compete within their own Tour, probabilities sum to 1) against
per-rider classifiers, and temperature calibration of the within-Tour probabilities
(`tof_pipeline/calibrate.py`, fitted on earlier validation years only). Output: `data/model/improve_model.md`.

`python tune_gbm.py` tunes the gradient boosting model (144 settings on each of two feature sets) on the
validation years and reports how flat the scores are (`data/model/gbm_tuning.md`, `gbm_tuning.csv`).

`python nested_selection.py` (about 15 minutes) repeats the feature choice inside every validation year using
only earlier Tours (`tof_pipeline/nested.py`), which is the honest score of "select features, then fit", and
scores a forest + boosting blend with 3 forest seeds (`data/model/nested_selection.md`).

`python tour_features.py --all-grand-tours` also writes `grand_tour_features` (the same rows for the Giro and
Vuelta; the Giro/Vuelta rows have no bib, route or start-list age). `python pooled_training.py` tests whether
training on all three Grand Tours helps predict the Tour (it did not on validation) and whether the new trend
features do (they helped a little): `data/model/pooled_training.md`.

`python gap_team_features.py` tests time-gap features (warm-up races, last Grand Tour) and team-leader features
(rank in the team by stage-race points, co-leaders, bib order, depth) on the validation years: `data/model/gap_team_features.md`.
Neither improved the Tour predictions.

## Frozen model and test (step 4 finished)

`model_recipe.json` is the frozen recipe (67 features, boosting settings, rules), committed before the test years were
scored. `python score_test.py` scores 2022 onwards once (it refuses to run twice) and writes
`data/model/test_result.md`; `python fit_final.py` then fits the same recipe on every usable Tour and saves
`data/model/final_model.joblib` for predictions.

## Prediction interface (step 5)

```bash
python predict.py --year 2027                 # forecast an upcoming Tour from its start list
python predict.py --year 2024 --backtest      # replay a past Tour, trained only on earlier Tours
```

Before an upcoming Tour: `collect_data.py --upcoming 2027` (route and start list, once Wikipedia has them),
`build_db.py`, `tour_features.py`, `fit_final.py`, then `predict.py`. It writes `data/predictions/tour_<year>.csv/.md`
with each rider's win probability (they sum to 100% over the start list) and the main signals behind it. A raced Tour
is refused without `--backtest`, because the saved model has seen it. Only the win probability is forecast.

## Interpretability (step 6)

```bash
python explain.py                       # SHAP for the frozen model -> data/model/interpretability/
python explain.py --year 2026 --miss-years 2022 2012 2018 2020
```

`interpretability.md` with charts: what the model relies on overall and in which direction, a rider-by-rider breakdown of
one Tour (a raced Tour is explained with the model refitted on earlier Tours only), why the winner was missed in chosen
years (what put the model's favourite ahead of the real winner), and standardised logistic coefficients as a plain-language
benchmark. SHAP describes the model, not cause and effect.

## Code

```
collect_data.py              step 1: collect and clean (command-line entry point)
build_db.py                  step 2: load the clean tables into data/tof.db and check them
tour_features.py             step 3: build the feature table (with the leakage check)
compare_models.py            step 4b: forest vs logistic regression vs gradient boosting
logistic_check.py            logistic regression vs the frozen boosting model (comparison only)
explain.py                   step 6: SHAP interpretability of the frozen model
predict.py                   step 5: win probabilities for a Tour (upcoming, or replayed with --backtest)
score_test.py               score the frozen recipe on the test years, once
fit_final.py                 fit the frozen recipe on all Tours and save it
gap_team_features.py        time-gap and team-leader features vs the current best set
pooled_training.py          Tour-only vs all-Grand-Tour training, with and without trend features
nested_selection.py         honest validation of feature selection, plus forest + boosting blend
tune_gbm.py                 gradient boosting grid search on validation years
improve_model.py            new features, softmax per Tour and calibration on validation years
final_features.py           drop zero-importance features and re-validate
reduce_features.py          cluster correlated features, keep one per cluster, re-score
importance_checks.py         permutation importance and drop-one-group re-scoring
train_model.py              step 4: train and validate the random forest by year
db/schema.sql                tables, keys, rules and views
db/queries/                  example feature queries
tof_pipeline/config.py       years, races, page names, delay
tof_pipeline/fetch.py        polite cached downloader
tof_pipeline/wikipedia.py    Wikipedia/Wikidata API client + page parsers
tof_pipeline/weather.py      stage finish coordinates, climate normals, actual weather
tof_pipeline/tidytuesday.py  TidyTuesday download + cleaning
tof_pipeline/clean.py        records -> tidy tables, rider ids, target labels
tof_pipeline/points.py       UCI-style points and the rolling 12-month points/rank
tof_pipeline/features.py     feature catalogue and builder, leakage check
tof_pipeline/model.py        year-based validation, scoring, report
tof_pipeline/validate.py     checks -> _validation_report.md
tof_pipeline/dictionary.py   data dictionary source (python -m tof_pipeline.dictionary regenerates the .md/.csv)
tests/                       offline tests on trimmed real pages + optional live test
```

## Things to know

- **Leakage**: build features only from races that ended before the Tour's `start_date`.
  The dictionary's *availability* column flags each field.
- **1999-2005**: Armstrong's annulled wins still show as rank 1 on Wikipedia;
  `tour_participation.title_annulled` flags them.
- **Imbalance**: about 1 winner per 180 starters. `is_top3` / `is_top10` are included as secondary targets.
- **Weather**: use the `clim_*` columns as features (normals, known in advance). The `act_*`
  columns are what actually happened and are post-race only. `--skip-weather` turns it off.
- **Injuries**: there is no structured source; the abandon history in `results` (status,
  left_on_stage) is the proxy.
- **UCI points**: no public source covers every year, so `race_points` rebuilds a reduced
  version on one fixed scale (in `config.py`, modelled on the current UCI WorldTour scale)
  from the races we collect. Use `tour_form_points` as the feature. The validation report
  shows how well it tracks the official ranking for 2005-2018.
- Week-long races and classics give the top 10 only; height and weight are sparse (well-known riders).
- If a page name changes on Wikipedia, add the new name to the lists in `config.py`;
  `_run_info.json` lists every page that was not found.
- Licences: Wikipedia CC BY-SA 4.0, Wikidata CC0, Open-Meteo CC BY 4.0 (free for
  non-commercial use), NASA POWER free with credit. Credit them if you publish the data.

## Licence

The code is released under the [MIT licence](LICENSE). The data it downloads keeps its own licences: Wikipedia text is CC BY-SA 4.0, Wikidata is CC0, and NASA POWER and Open-Meteo have their own terms. The small test fixtures are Wikipedia excerpts under CC BY-SA 4.0.
