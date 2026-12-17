# Data dictionary: Tour de France winner prediction

Question: can historical race performance, rider characteristics and route difficulty predict the Tour de France winner before the race begins?

Every table lives in `data/clean/<table>.csv`. Generated from `tof_pipeline/dictionary.py`; a machine-readable copy is `data_dictionary.csv`.

## Sources

| source | what | years | how |
|---|---|---|---|
| Wikipedia (en) | Per Tour: every starter with bib, team, age, birth date, final position or abandon stage, time gap; stage list with date, course, distance, type. Giro and Vuelta: same rider lists and stage winners. Seven week-long stage races: dates, stage winners and top-10 GC. Nine one-day classics: date and top 10. Official UCI season rankings 2005-2018 | 1990 to last Tour by default (`--start-year`) | Official MediaWiki API (`action=parse`), 1 request per second, answers cached in `data/raw/wikipedia/` |
| Wikidata | Birth date, height, weight per rider; coordinates of stage finish towns | same riders | Official API (`wbgetentities`, 50 per request), cached in `data/raw/wikidata/` |
| NASA POWER (power.larc.nasa.gov) | Climate normals per finish location and month: temperature, max temperature, rainfall, wind speed and direction | fixed recent period (2001-2025) | Climatology API, one request per location, cached in `data/raw/nasa_power/` |
| Open-Meteo (open-meteo.com) | Actual stage-day weather (ERA5 reanalysis); geocoding for unlinked towns | every stage | Archive and geocoding APIs, free non-commercial use, CC BY 4.0, cached in `data/raw/open_meteo/` |
| TidyTuesday 2020-04-07 (github.com/rfordatascience/tidytuesday) | Winners with height/weight/age, stage list with types, per-rider stage placings | 1903-2019 (stages to 2017) | Static CSV download, cached in `data/raw/tidytuesday/` |
| Derived | keys, normalised names, seconds, gaps, labels | | `tof_pipeline/clean.py` |

## Availability: what may be used as a feature

The model must only see what was known before the Tour's `start_date`.

| availability | meaning | how to use |
|---|---|---|
| key | identifier | joins only |
| pre-race | known before the Tour starts (route, startlist, bib, age, birth date) | feature for the same Tour |
| post-race | known only after a race is run | feature only when taken from EARLIER races (previous Tours, previous seasons, context races that ended before the Tour started) |
| target | the outcome | label (`tour_participation.is_winner`) |
| current | today's value (height, weight) | usable, but it is not the value at the time of older Tours |
| metadata | bookkeeping | not a feature |

## Database

`python build_db.py` loads these tables into one SQLite file, `data/tof.db`, using `db/schema.sql` (primary keys, foreign keys and CHECK rules; the build stops if any row breaks one). Two views are ready for feature engineering: `v_tour_starters` (one row per starter with age at start, points and the target) and `v_tour_route` (route difficulty and expected weather per Tour). Example queries are in `db/queries/`. Key columns and links:

```mermaid
erDiagram
    races ||--o{ race_points : ""
    races ||--o{ results : ""
    races ||--o{ stage_weather : ""
    races ||--o{ stage_wins : ""
    races ||--o{ stages : ""
    races ||--o{ startlists : ""
    riders ||--o{ race_points : ""
    riders ||--o{ results : ""
    riders ||--o{ rider_crosswalk : ""
    riders ||--o{ stage_wins : ""
    riders ||--o{ startlists : ""
    riders ||--o{ tour_participation : ""
    riders ||--o{ uci_rankings_official : ""
    stage_wins ||--o{ race_points : ""
    stages ||--o{ stage_weather : ""
    startlists ||--o{ tour_participation : ""
    tour_participation ||--o{ tour_form_points : ""
    tt_winners }o..o{ rider_crosswalk : "name_key"
    tt_stage_results }o..o{ rider_crosswalk : "name_key"
    races {
        string race_id PK
    }
    riders {
        string rider_id PK
    }
    stages {
        string stage_id PK
        string race_id FK
    }
    stage_weather {
        string stage_id PK,FK
        string race_id FK
    }
    startlists {
        string race_id PK,FK
        string rider_id PK,FK
    }
    results {
        string race_id PK,FK
        string rider_id PK,FK
    }
    tour_participation {
        string race_id PK,FK
        string rider_id PK,FK
    }
    stage_wins {
        string stage_id PK
        string race_id FK
        string rider_id FK
    }
    race_points {
        int point_id PK
        string race_id FK
        string rider_id FK
        string stage_id FK
    }
    tour_form_points {
        string race_id PK,FK
        string rider_id PK
    }
    uci_rankings_official {
        int year PK
        int rank PK
        string rider_id PK,FK
    }
    rider_crosswalk {
        string name_key PK
        string rider_id PK,FK
    }
    tt_winners {
        int year PK
    }
    tt_stages {
        int year PK
        string stage_label PK
    }
    tt_stage_results {
        int result_id PK
    }
```

## Relationships

```
races (race_id) 1--* stages (stage_id)
races (race_id) 1--* startlists, results, tour_participation
riders (rider_id) 1--* startlists, results, tour_participation, stage_wins
results + stage_wins --> race_points --(365 days before each Tour)--> tour_form_points
tt_* tables --(name_key)--> rider_crosswalk --(rider_id)--> riders
```

## `races`

One row per race edition: every Tour de France in the window plus the context races (Giro, Vuelta, Dauphiné, Tour de Suisse, Paris-Nice, Tirreno-Adriatico, Catalunya, Basque Country, Romandie, and nine one-day classics) for the same seasons and the season before.

Primary key: race_id

| column | type | description | source | how calculated | availability | relation to the question |
|---|---|---|---|---|---|---|
| `race_id` | string | Race edition, '<race_slug>_<year>', e.g. tour-de-france_2024 | Derived | race_slug + '_' + year | key | Joins every race-level table |
| `race_slug` | string | Race: tour-de-france, giro-d-italia, vuelta-a-espana, dauphine, tour-de-suisse, paris-nice, tirreno-adriatico, volta-a-catalunya, itzulia-basque-country, tour-de-romandie, milan-san-remo, tour-of-flanders, paris-roubaix, liege-bastogne-liege, il-lombardia, strade-bianche, amstel-gold-race, fleche-wallonne, clasica-san-sebastian | Derived |  | key | Tells the Tour apart from context races |
| `race_category` | string | tour, grand-tour, week-race, monument (the five biggest classics) or classic | Derived | config.RACE_CATEGORY | metadata | Picks the points scale; one-day results say more about puncheurs than GC riders |
| `year` | int | Season | Derived |  | key | Time axis: split train/test by year |
| `page_title` | string | Wikipedia article used for dates and route | Wikipedia | First of the candidate titles that exists | metadata |  |
| `start_date` | date | First day of the race | Wikipedia | Infobox 'Dates' row | pre-race | Defines 'before the race': only data dated before the Tour's start_date may feed a prediction |
| `end_date` | date | Last day of the race | Wikipedia | Infobox 'Dates' row | pre-race | A context race counts as pre-Tour form only if end_date < Tour start_date (the Vuelta never does in the same season) |
| `is_target_race` | bool | True for the Tour de France | Derived |  | metadata |  |
| `results_coverage` | string | 'full' (every starter), 'top10', or 'none' (page found but no classification table parsed) | Derived |  | metadata | Week-race features can only use top-10 finishes |
| `n_stages` | int | Number of stages incl. prologue (Tour only) | Wikipedia | Rows of the stage table | pre-race | Route feature |
| `total_km` | float | Total distance (Tour only) | Derived | Sum of stages.distance_km | pre-race | Route feature |

## `stages`

One row per Tour de France stage: the route. Published in October before the race, so all of it except the winner is pre-race information.

Primary key: stage_id

| column | type | description | source | how calculated | availability | relation to the question |
|---|---|---|---|---|---|---|
| `stage_id` | string | Stage, e.g. tour-de-france_2024_stage-14; prologue = stage-0 | Derived | race_id + stage_label | key |  |
| `race_id` | string | Tour edition | Derived |  | key |  |
| `year` | int | Season | Derived |  | key |  |
| `stage_label` | string | Stage number; '0' = prologue; may carry a/b for split stages | Wikipedia | Stage column, 'P' -> '0' | pre-race |  |
| `date` | date | Stage date | Wikipedia | Date column + year | pre-race |  |
| `course` | string | Start and finish as written, e.g. 'Pau to Saint-Lary-Soulan' | Wikipedia |  | pre-race |  |
| `departure` | string | Start town | Derived | Text before ' to ' in course | pre-race |  |
| `arrival` | string | Finish town | Derived | Text after ' to ' in course | pre-race | Summit finishes favour climbers |
| `distance_km` | float | Stage length in km | Wikipedia | Distance column | pre-race | Route difficulty: total km, km of time trial |
| `stage_type_raw` | string | Stage type as Wikipedia writes it, e.g. 'Mountain stage', 'Individual time trial' | Wikipedia | Type column | pre-race |  |
| `stage_type` | string | flat, hilly, mountain, individual_time_trial, team_time_trial, other | Derived | Keyword mapping of stage_type_raw (same mapping as tt_stages) | pre-race | Route difficulty: count of mountain stages, km of ITT |
| `stage_winner` | string | Stage winner (rider or team) | Wikipedia |  | post-race | Lagged only: previous Tour stage wins |

## `startlists`

One row per rider who started a Tour (or is entered for the upcoming one), from the 'List of teams and cyclists' page.

Primary key: race_id + rider_id

| column | type | description | source | how calculated | availability | relation to the question |
|---|---|---|---|---|---|---|
| `race_id` | string | Tour edition | Derived |  | key |  |
| `year` | int | Season | Derived |  | key |  |
| `rider_id` | string | Rider: Wikidata id (e.g. Q26904312); 'wp:<title>' if no Wikidata item; 'name:<name_key>' if no article | Derived | Article title -> redirects resolved -> Wikidata id | key | Defines who can win: the prediction population |
| `wiki_title` | string | Rider's Wikipedia article as linked from the list (may be a redirect) | Wikipedia |  | metadata |  |
| `rider_name` | string | Rider name | Wikipedia |  | metadata |  |
| `name_key` | string | Normalised name for cross-source joins | Derived | Accent-free lowercase tokens, sorted, joined with '-' | key |  |
| `nationality` | string | Country name | Wikipedia |  | pre-race | Weak feature |
| `team_name` | string | Team at the Tour (season name) | Wikipedia |  | pre-race | Group riders into teams for team-strength features |
| `bib_number` | int | Race number. Team leaders wear x1 (1, 11, 21...) | Wikipedia | No. column | pre-race | Strong signal of who the team rides for |
| `is_team_leader_bib` | bool | Bib number ends in 1 | Derived | bib_number % 10 == 1 | pre-race | Designated team leader |
| `age` | int | Age at the Tour | Wikipedia | Age column | pre-race | Winners cluster around 25-32 |

## `results`

Final classification of every collected race. Tour, Giro and Vuelta: every starter, including abandons. Week-long races and classics: top 10 only.

Primary key: race_id + rider_id

| column | type | description | source | how calculated | availability | relation to the question |
|---|---|---|---|---|---|---|
| `race_id` | string | Race edition | Derived |  | key |  |
| `race_slug` | string | Race | Derived |  | key |  |
| `year` | int | Season | Derived |  | key |  |
| `rank` | int | Final GC position; empty when the rider did not finish | Wikipedia | Pos. column of rider list, or Rank of the final GC table | post-race | Tour: the target. Earlier Tours / Grand Tours / pre-Tour week races: the main 'historical performance' features |
| `status` | string | finished, DNF (abandoned), DNS (did not start a stage), OTL (outside time limit or eliminated), DSQ (disqualified, including results stripped later, e.g. Contador 2010, Kohl 2008) | Derived | Parsed from Pos., e.g. 'DNF-12', 'DNF (AB-12)'; then corrected with the race page's official final GC (top 10): riders missing from it after a title was reassigned become DSQ and the rest move up | post-race | Lagged: previous abandons |
| `left_on_stage` | string | Stage on which a non-finisher left; '0' = prologue | Derived | Parsed from Pos. | post-race | Crash / illness history |
| `rider_id` | string | Rider | Derived | See startlists.rider_id | key |  |
| `rider_name` | string | Rider name | Wikipedia |  | metadata |  |
| `name_key` | string | Normalised name | Derived |  | key |  |
| `nationality` | string | Country | Wikipedia |  | pre-race |  |
| `team_name` | string | Team | Wikipedia |  | pre-race |  |
| `gap_s` | float | Seconds behind the winner (0 for the winner). Tour 1991-2011 (most years): only the top 10, taken from the race page, since the rider lists have no time column | Derived | '+ 1h 22' 34"' -> 4954 | post-race | Lagged: how close a rider came |
| `total_time_s` | float | Rider's total time in seconds | Derived | Winner's time + gap_s | post-race |  |
| `results_coverage` | string | 'full' or 'top10' (see races) | Derived |  | metadata | A rider missing from a 'top10' race did not finish top 10; it does not mean they did not start |

## `tour_participation`

The modelling spine and target: one row per rider per Tour, with the outcome. Join features onto this.

Primary key: race_id + rider_id

| column | type | description | source | how calculated | availability | relation to the question |
|---|---|---|---|---|---|---|
| `race_id` | string | Tour edition | Derived |  | key |  |
| `year` | int | Season | Derived |  | key | Split train/test by year, never randomly |
| `rider_id` | string | Rider | Derived |  | key |  |
| `rider_name` | string | Rider name | Derived |  | metadata |  |
| `name_key` | string | Normalised name | Derived |  | key |  |
| `team_name` | string | Team at the Tour | Derived |  | pre-race |  |
| `gc_rank` | int | Final GC position; empty = did not finish | Derived | From results | target | Ranking target; also the source of 'previous Tour finishes' for later years |
| `status` | string | finished / DNF / DNS / OTL / DSQ | Derived | From results | target |  |
| `left_on_stage` | string | Stage a non-finisher left on | Derived | From results | target |  |
| `gc_gap_s` | float | Seconds behind the winner | Derived | From results.gap_s | target | Alternative regression target |
| `gc_available` | bool | False for an --upcoming Tour (not raced yet) | Derived |  | metadata | Rows with false are the prediction set |
| `finished` | bool | Rider reached Paris | Derived | gc_rank not empty | target | Lagged: previous DNFs |
| `is_winner` | bool | Won the Tour | Derived | gc_rank == 1 | target | THE target: the Random Forest predicts P(is_winner) |
| `is_top3` | bool | Podium | Derived | gc_rank <= 3 | target | Secondary target, eases the 1-in-180 imbalance |
| `is_top10` | bool | Top 10 | Derived | gc_rank <= 10 | target | Secondary target |
| `title_annulled` | bool | Rank-1 row in 1999-2005 (Armstrong's annulled wins) | Derived | year in 1999-2005 and gc_rank == 1 | metadata | Drop or relabel these years |

## `riders`

One row per rider seen in any collected race, with biographical data.

Primary key: rider_id

| column | type | description | source | how calculated | availability | relation to the question |
|---|---|---|---|---|---|---|
| `rider_id` | string | Rider | Derived | See startlists.rider_id | key |  |
| `wikidata_qid` | string | Wikidata item id | Wikidata | Wikipedia pageprops | key |  |
| `wiki_title` | string | Wikipedia article (after redirects) | Wikipedia |  | metadata |  |
| `rider_name` | string | Name (latest seen) | Wikipedia |  | metadata |  |
| `name_key` | string | Normalised name | Derived |  | key |  |
| `nationality` | string | Country (latest seen) | Wikipedia |  | pre-race | Weak |
| `birthdate` | date | Date of birth | Wikidata | Wikidata P569, else the sort key of the Age column on Wikipedia | pre-race | Age at Tour start = start_date - birthdate |
| `birthdate_source` | string | wikidata or wikipedia | Derived |  | metadata |  |
| `height_m` | float | Height in metres; often missing | Wikidata | P2048, cm converted to m | current | Rider characteristic; only filled for better-known riders, so treat missing as its own category |
| `weight_kg` | float | Weight in kg; often missing, and today's value | Wikidata | P2067 | current | Climbing ability (with height); same caveat |

## `rider_crosswalk`

Links TidyTuesday rider names to rider_id, through name_key.

Primary key: name_key + rider_id

| column | type | description | source | how calculated | availability | relation to the question |
|---|---|---|---|---|---|---|
| `name_key` | string | Normalised name used in TidyTuesday tables | Derived |  | key |  |
| `rider_id` | string | Matching rider_id | Derived | Equal name_key | key |  |
| `match` | string | 'unique', or 'ambiguous' when two riders share the name (check by hand) | Derived |  | metadata |  |

## `stage_weather`

One row per Tour stage: finish location, climate normals for that month (known before the race) and the actual weather on the day (known only afterwards).

Primary key: stage_id

| column | type | description | source | how calculated | availability | relation to the question |
|---|---|---|---|---|---|---|
| `stage_id` | string | Stage | Derived |  | key | Join to stages |
| `race_id` | string | Tour edition | Derived |  | key |  |
| `year` | int | Season | Derived |  | key |  |
| `date` | date | Stage date | Wikipedia |  | pre-race |  |
| `finish_town` | string | Finish town (text before any bracket) | Wikipedia |  | pre-race |  |
| `finish_wiki_title` | string | Wikipedia article of the finish town, when linked | Wikipedia |  | metadata |  |
| `latitude` | float | Finish latitude | Wikidata / Open-Meteo | Wikidata P625 of the town; otherwise Open-Meteo geocoding of the name (Tour countries preferred) | pre-race |  |
| `longitude` | float | Finish longitude | Wikidata / Open-Meteo | As latitude | pre-race |  |
| `coord_source` | string | wikidata or geocoded (empty = not found) | Derived |  | metadata | Spot-check geocoded rows |
| `clim_t_mean_c` | float | Normal mean temperature for that month at the finish, deg C | NASA POWER | MERRA-2 monthly climatology, parameter T2M | pre-race | Heat favours some riders; hot Tours raise abandon risk |
| `clim_t_max_c` | float | Normal average daily maximum temperature, deg C | NASA POWER | T2M_MAX_AVG | pre-race | Same |
| `clim_precip_mm_day` | float | Normal rainfall, mm per day | NASA POWER | PRECTOTCORR | pre-race | Wet descents and crash risk |
| `clim_wind_mean_kmh` | float | Normal mean wind speed at 10 m, km/h | NASA POWER | WS10M x 3.6 | pre-race | Crosswind / echelon risk on flat stages |
| `clim_wind_max_kmh` | float | Normal average daily maximum wind speed, km/h | NASA POWER | WS10M_MAX_AVG x 3.6 | pre-race | Same |
| `clim_wind_dir_deg` | float | Normal wind direction (where it blows from), degrees | NASA POWER | WD10M | pre-race | Head/tail wind on the stage's direction |
| `clim_period` | string | Years the normals average over (a fixed recent period, e.g. 2001-2025) | NASA POWER |  | metadata | Normals for old Tours use later years too; weather is not an outcome, so this does not leak results |
| `act_t_mean_c` | float | Actual mean temperature on the stage day, deg C | Open-Meteo | ERA5 reanalysis daily, Europe/Paris day | post-race | Describe past races only |
| `act_t_max_c` | float | Actual maximum temperature, deg C | Open-Meteo |  | post-race | Describe past races only |
| `act_precip_mm` | float | Actual rainfall, mm | Open-Meteo |  | post-race | Describe past races only |
| `act_wind_max_kmh` | float | Actual maximum wind speed at 10 m, km/h | Open-Meteo |  | post-race | Describe past races only |
| `act_wind_dir_deg` | float | Actual dominant wind direction, degrees | Open-Meteo |  | post-race | Describe past races only |

## `stage_wins`

One row per stage won by a rider in the Tour, Giro, Vuelta and the seven week-long races (team time trials left out).

Primary key: stage_id

| column | type | description | source | how calculated | availability | relation to the question |
|---|---|---|---|---|---|---|
| `stage_id` | string | Stage, e.g. giro-d-italia_2024_stage-16 | Derived | race_id + stage_label | key |  |
| `race_id` | string | Race edition | Derived |  | key |  |
| `race_slug` | string | Race | Derived |  | key |  |
| `year` | int | Season | Derived |  | key |  |
| `date` | date | Stage date | Wikipedia | Date column + year | post-race | Only stages before the Tour start count as form |
| `stage_label` | string | Stage number; '0' = prologue | Wikipedia |  | key |  |
| `stage_type` | string | flat, hilly, mountain, individual_time_trial, other | Derived | Keyword mapping of the Type column | post-race | Mountain and time-trial wins say most about GC ability |
| `rider_id` | string | Winner | Derived | Same id rules as results | key |  |
| `rider_name` | string | Winner's name as written | Wikipedia | 'Winner' / 'Stage winner' column of the stage table | metadata |  |

## `race_points`

Our own UCI-style points: one row per scored result, i.e. a top-10 place in a race's final result or a stage win. Scale in config.py (POINTS_TOP10, STAGE_WIN_POINTS), the same for every season.

Primary key: race_id + rider_id + source + stage_id

| column | type | description | source | how calculated | availability | relation to the question |
|---|---|---|---|---|---|---|
| `point_id` | int | Row number (surrogate key, added by build_db.py; not in the CSV) | Derived |  | key |  |
| `race_id` | string | Race edition | Derived |  | key |  |
| `race_slug` | string | Race | Derived |  | key |  |
| `year` | int | Season | Derived |  | key |  |
| `date` | date | When the points were earned: race end date for a result, stage date for a stage win | Derived | races.end_date or stage_wins.date | post-race | Window filter: only dates before the Tour start may count |
| `category` | string | tour, grand-tour, week-race, monument, classic | Derived | races.race_category | metadata |  |
| `source` | string | 'result' (final classification place) or 'stage_win' | Derived |  | key |  |
| `stage_id` | string | Stage, for stage wins; empty for results | Derived |  | key |  |
| `rank` | int | Place (1-10); 1 for stage wins | Wikipedia |  | post-race |  |
| `rider_id` | string | Rider | Derived |  | key |  |
| `rider_name` | string | Rider's name as written | Wikipedia |  | metadata |  |
| `points` | float | Points for this result | Derived | POINTS_TOP10[category][rank-1] or STAGE_WIN_POINTS[category] (config.py). Tour 1300 for a win, Giro/Vuelta 1100, monuments 800, other classics and week races 500; stage wins 210 / 180 / 60 | post-race | Lagged only, via tour_form_points |

## `tour_form_points`

Per Tour starter: UCI-style points from races that ended in the 365 days before the Tour's first stage, and the rank they give. A reduced stand-in for the official UCI ranking, available for every year.

Primary key: race_id + rider_id

| column | type | description | source | how calculated | availability | relation to the question |
|---|---|---|---|---|---|---|
| `race_id` | string | Tour edition | Derived |  | key | Join to tour_participation |
| `year` | int | Season | Derived |  | key |  |
| `rider_id` | string | Rider | Derived |  | key |  |
| `points_12m` | float | UCI-style points in the 365 days before the Tour's first stage | Derived | Sum of race_points.points with window_start <= date <= window_end | pre-race | Recent all-round form; the stand-in for UCI points |
| `points_rank_12m` | int | Rank of points_12m among every rider who scored in the window (empty = no points) | Derived | Descending rank, ties share the best rank | pre-race | Stand-in for the UCI ranking position |
| `points_rank_in_field` | int | Rank of points_12m among this Tour's starters | Derived | As above, starters only | pre-race | Who the favourites are in this field |
| `points_stage_races_12m` | float | Part of points_12m from final classifications of the Tour, Giro, Vuelta and week races | Derived |  | pre-race | GC ability: the closest to what wins the Tour |
| `points_one_day_12m` | float | Part of points_12m from monuments and classics | Derived |  | pre-race | Puncheur / classics profile; usually not a GC contender |
| `points_stage_wins_12m` | float | Part of points_12m from stage wins | Derived |  | pre-race | Sprinters and climbers both win stages: combine with stage_wins.stage_type |
| `n_scoring_results_12m` | int | Number of scored results in the window | Derived |  | pre-race | Consistency |
| `window_start` | date | First day counted (Tour start - 365 days) | Derived |  | metadata |  |
| `window_end` | date | Last day counted (the day before the Tour starts) | Derived |  | metadata |  |

## `uci_rankings_official`

Official season-end UCI individual ranking (top 10-25) as published on Wikipedia, 2005-2018 only. Used to check race_points; the previous season's table can also be a feature.

Primary key: year + rank + rider_id

| column | type | description | source | how calculated | availability | relation to the question |
|---|---|---|---|---|---|---|
| `year` | int | Season | Wikipedia |  | key | Use the previous season's table for a Tour, never the same season's |
| `rank` | int | Official rank at season end | Wikipedia | '<year> UCI ProTour' (2005-08), 'UCI World Ranking' (2009-10), 'UCI World Tour' (2011-18), Individual table | post-race | Lagged by one season: ranking going into the Tour |
| `rider_id` | string | Rider | Derived |  | key |  |
| `rider_name` | string | Rider's name as written | Wikipedia |  | metadata |  |
| `nationality` | string | Nationality | Wikipedia |  | metadata |  |
| `team_name` | string | Team at season end | Wikipedia |  | metadata |  |
| `points` | float | Official points (the scale changed several times: compare within a season only) | Wikipedia |  | post-race | Checks how close race_points comes to the official ranking |

## `tour_features`

One row per rider per Tour: features built only from information dated before the Tour's start, plus the target. Written by tour_features.py (not by collect_data.py).

Primary key: race_id + rider_id

| column | type | description | source | how calculated | availability | relation to the question |
|---|---|---|---|---|---|---|
| `race_id` | string | Tour edition | Derived |  | key | Join key |
| `year` | int | Season | Derived |  | key | Split train and test by year |
| `race_slug` | string | Race: tour-de-france, giro-d-italia or vuelta-a-espana | Derived | races.race_slug | key | Which Grand Tour the row is from (the default build has only the Tour) |
| `rider_id` | string | Rider | Derived |  | key | Join key |
| `rider_name` | string | Rider's name as written | Derived |  | key | Reading results |
| `tour_start` | date | First day of the Tour: the 'as of' date for every feature | Derived | races.start_date | metadata | Defines before the race |
| `gc_available` | bool | True when the Tour has been raced and its result is known (False for an upcoming Tour) | Derived | tour_participation.gc_available | metadata | Rows with False have no target |
| `title_annulled` | bool | True for the rank-1 rider of 1999-2005 (Armstrong's annulled wins) | Derived | tour_participation.title_annulled | metadata | Those labels are not official |
| `train_ok` | bool | True when the row has a usable target: the Tour is finished and the year is not 1999-2005 | Derived | gc_available and year not in 1999-2005 | metadata | Filter training rows with this |
| `y_winner` | bool | Won the Tour | Derived | tour_participation.is_winner | target | The question: who wins |
| `y_top3` | bool | Finished on the podium | Derived | tour_participation.is_top3 | target | Softer target; 3x more positives |
| `y_top10` | bool | Finished in the top 10 | Derived | tour_participation.is_top10 | target | Softer target; 10x more positives |
| `y_gc_rank` | int | Final GC rank; empty for non-finishers | Derived | tour_participation.gc_rank | target | Regression or ranking target |
| `is_giro` | bool | The row is from the Giro d'Italia | Derived | race_slug == giro-d-italia | pre-race | Lets a model trained on all Grand Tours tell them apart |
| `is_vuelta` | bool | The row is from the Vuelta a Espana | Derived | race_slug == vuelta-a-espana | pre-race | Lets a model trained on all Grand Tours tell them apart |
| `tours_prev` | int | Tours the rider started in earlier years (data starts 1990) | Derived | Count of earlier tour_participation rows | pre-race | Experience; the first Tours in the data have no history |
| `is_tour_debutant` | bool | No earlier Tour in the data | Derived | tours_prev == 0 | pre-race | Debutants rarely win; empty history columns are not 'bad results' |
| `tours_finished_prev` | int | Earlier Tours finished | Derived | Count of finished = true | pre-race | Durability |
| `tours_abandoned_prev` | int | Earlier Tours not finished (DNF, DNS, OTL, DSQ) | Derived | Count of finished = false | pre-race | Durability, crash and illness history |
| `abandon_rate_prev` | float | Share of earlier Tours not finished | Derived | tours_abandoned_prev / tours_prev | pre-race | Durability |
| `best_rank_prev` | float | Best GC rank in an earlier Tour | Derived | min(gc_rank), earlier Tours | pre-race | Strongest history feature |
| `mean_rank_prev` | float | Mean GC rank over earlier Tours finished | Derived | mean(gc_rank), earlier Tours | pre-race | Typical level |
| `last_tour_rank` | float | GC rank in the most recent earlier Tour (empty if not finished) | Derived | gc_rank of the latest earlier Tour | pre-race | Current level |
| `years_since_last_tour` | float | Years since the most recent earlier Tour | Derived | year - latest earlier year | pre-race | Comeback after a gap |
| `podiums_prev` | int | Earlier podium finishes | Derived | count(gc_rank <= 3) | pre-race | Proven GC contender |
| `top10s_prev` | int | Earlier top-10 finishes | Derived | count(gc_rank <= 10) | pre-race | Proven GC contender |
| `wins_prev` | int | Earlier wins (1999-2005 wins by Armstrong count: they were raced) | Derived | count(gc_rank == 1) | pre-race | Proven winner |
| `best_gap_s_prev` | float | Smallest gap to the winner in an earlier Tour, seconds (top 10 only before 2012) | Derived | min(gc_gap_s) | pre-race | How close the rider came |
| `is_defending_champion` | bool | Won the previous year's Tour | Derived | gc_rank == 1 in year - 1 | pre-race | Defending champions are favourites |
| `points_12m` | float | UCI-style points from races in the 365 days before the Tour | Derived | points.tour_form_table | pre-race | Recent all-round form |
| `points_rank_12m` | float | Rank of points_12m among every rider who scored (empty = no points) | Derived | points.tour_form_table | pre-race | Stand-in for the UCI ranking position |
| `points_rank_in_field` | int | Rank of points_12m among this Tour's starters | Derived | points.tour_form_table | pre-race | Who the favourites are in this field |
| `points_share_of_field_best` | float | points_12m as a share of the best starter's points | Derived | points_12m / max in the field | pre-race | Comparable across years, unlike raw points |
| `points_stage_races_12m` | float | Points from Tour, Giro, Vuelta and week-race classifications | Derived | points.tour_form_table | pre-race | GC ability |
| `stage_races_rank_in_field` | float | Rank of points_stage_races_12m among this Tour's starters | Derived | rank, descending, ties share the best | pre-race | GC favourites in this field |
| `stage_races_share_of_field_best` | float | points_stage_races_12m as a share of the best starter's | Derived | points_stage_races_12m / max in the field | pre-race | Comparable across years |
| `points_one_day_12m` | float | Points from monuments and classics | Derived | points.tour_form_table | pre-race | Puncheur / classics profile |
| `points_stage_wins_12m` | float | Points from stage wins | Derived | points.tour_form_table | pre-race | Stage hunter or GC rider |
| `n_scoring_results_12m` | int | Number of scored results | Derived | points.tour_form_table | pre-race | Consistency |
| `points_90d` | float | UCI-style points from races in the 90 days before the Tour | Derived | sum of race_points dated in [start - 90 days, start) | pre-race | Form right before the start (the Dauphine / Suisse period) |
| `points_90d_share_of_field_best` | float | points_90d as a share of the best starter's | Derived | points_90d / max in the field | pre-race | Comparable across years |
| `stage_races_margin` | float | Own stage-race points minus the best other starter's, divided by the field's best | Derived | (own - best of the others) / best | pre-race | Positive = clear favourite on points, negative = chasing; says how dominant the leader is |
| `stage_races_points_prev_year` | float | Stage-race points from the year before the 12-month window (days 365-730 before the start) | Derived | sum of race_points, stage-race buckets, in [start - 730, start - 365) | pre-race | Level a year ago, to see direction |
| `stage_races_points_change` | float | stage_races points now minus a year earlier | Derived | points_stage_races_12m - stage_races_points_prev_year | pre-race | Rising rider: positive; declining: negative |
| `stage_races_share_prev_year` | float | Last year's stage-race points as a share of the best starter's last-year points | Derived | prev-year points / max over this field | pre-race | Comparable across years |
| `stage_races_share_change` | float | stage_races_share_of_field_best now minus a year earlier | Derived | difference of the two shares | pre-race | Breakout: a rider moving up the field |
| `gt_starts_career` | int | Grand Tours (Tour, Giro, Vuelta) started before this race (data starts 1989-90) | Derived | count of results rows, earlier GTs | pre-race | Experience; breakout riders have few |
| `is_gt_debutant` | bool | No earlier Grand Tour in the data | Derived | gt_starts_career == 0 | pre-race | A first Grand Tour is rarely won |
| `best_gt_rank_career` | float | Best final rank in any earlier Grand Tour | Derived | min(rank) | pre-race | Proven three-week ability |
| `n_gt_top10_career` | int | Top-10 finishes in earlier Grand Tours | Derived | count | pre-race | Proven GC contender |
| `best_gt_rank_prev_year` | float | Best Grand Tour rank in the year before the 12-month window | Derived | min(rank), days 365-730 before | pre-race | Level a year ago |
| `gt_rank_improvement` | float | Best Grand Tour rank a year ago minus now (positive = moved up) | Derived | best_gt_rank_prev_year - best_gt_rank_12m | pre-race | Rising GC rider |
| `gt_entries_12m` | int | Grand Tours (Tour, Giro, Vuelta) entered in the 365 days before | Derived | count of results rows | pre-race | Racing load and experience |
| `gt_abandons_12m` | int | Of those, not finished (DNF, DNS, OTL) | Derived | count | pre-race | Injury / illness proxy: recent abandon |
| `best_gt_rank_12m` | float | Best Grand Tour GC rank in the window | Derived | min(rank) | pre-race | Recent 3-week racing level |
| `best_giro_rank_12m` | float | Rank in the Giro in the window (empty if not ridden or not finished) | Derived | min(rank), giro | pre-race | Giro-Tour double |
| `best_vuelta_rank_12m` | float | Rank in the Vuelta in the window | Derived | min(rank), vuelta | pre-race | Late-season form |
| `best_week_race_rank_12m` | float | Best rank in a week-long stage race (top 10 only) | Derived | min(rank) | pre-race | Pre-Tour form |
| `week_race_podiums_12m` | int | Podiums in week-long stage races | Derived | count(rank <= 3) | pre-race | Pre-Tour form |
| `week_race_wins_12m` | int | Wins in week-long stage races | Derived | count(rank == 1) | pre-race | Pre-Tour form |
| `best_classic_rank_12m` | float | Best rank in a monument or classic (top 10 only) | Derived | min(rank) | pre-race | One-day ability |
| `n_classic_top10_12m` | int | Top-10 finishes in monuments and classics | Derived | count | pre-race | One-day ability |
| `n_monument_top10_12m` | int | Top-10 finishes in the five monuments | Derived | count | pre-race | One-day ability |
| `dauphine_rank` | float | Final rank in this season's Criterium du Dauphine (top 10 only; empty = not top 10 or not ridden) | Derived | min(rank), dauphine, in the window | pre-race | The main Tour warm-up: climbers' form in June |
| `suisse_rank` | float | Final rank in this season's Tour de Suisse (top 10 only) | Derived | min(rank), tour-de-suisse, in the window | pre-race | The second Tour warm-up |
| `prep_race_best_rank` | float | Better of dauphine_rank and suisse_rank | Derived | min of the two | pre-race | Rode a warm-up race well |
| `prep_race_win` | bool | Won the Dauphine or the Tour de Suisse | Derived | prep_race_best_rank == 1 | pre-race | A warm-up win is a strong signal of peak form |
| `dauphine_gap_s` | float | Time gap in this season's Dauphine, seconds: behind the winner, or minus the winning margin for the winner (top 10 only) | Derived | gap_s; for rank 1: minus the second's gap | pre-race | How strong the warm-up form was, not just the rank |
| `suisse_gap_s` | float | Same for the Tour de Suisse | Derived | as dauphine_gap_s | pre-race | How strong the warm-up form was |
| `week_race_best_gap_s_12m` | float | Best signed time gap over all week-long stage races in the window (lower = better, negative = won by that margin) | Derived | min over week races | pre-race | Time-based form in stage races, not just rank |
| `best_gt_gap_s_12m` | float | Best signed time gap in a Grand Tour in the window (negative = won by that margin) | Derived | min over Tour, Giro, Vuelta | pre-race | How close the rider got to the best, not just the rank |
| `wins_stage_12m` | int | Stage wins in the window (Tour, Giro, Vuelta, week races) | Derived | count of stage_wins | pre-race | Winning ability |
| `wins_mountain_12m` | int | Stage wins on mountain stages | Derived | count | pre-race | Climbing ability |
| `wins_itt_12m` | int | Stage wins in individual time trials | Derived | count | pre-race | Time-trial ability |
| `wins_hilly_12m` | int | Stage wins on hilly stages | Derived | count | pre-race | Punch |
| `wins_flat_12m` | int | Stage wins on flat stages | Derived | count | pre-race | Sprinter marker: sprinters rarely win the Tour |
| `wins_gt_stage_12m` | int | Stage wins in Grand Tours (Tour, Giro, Vuelta) | Derived | count | pre-race | Quality of stage wins |
| `uci_rank_prev_season` | float | Official season-end UCI rank of the previous season (published top 10-25, 2005-2018) | Derived | uci_rankings_official, year - 1 | pre-race | Official view of who is good |
| `uci_table_published` | bool | An official table exists for the previous season | Derived | year - 1 in uci_rankings_official.year | pre-race | Tells 'unranked' from 'no data'; false for 2005 and 2020+ |
| `age_at_start` | float | Age in years on the Tour's first day | Derived | (tour_start - birthdate) / 365.25; start-list age if no birth date | pre-race | Winners peak around 25-32 |
| `height_m` | float | Height (today's value) | Derived | riders.height_m | pre-race | Climber vs time-triallist build |
| `weight_kg` | float | Weight (today's value) | Derived | riders.weight_kg | pre-race | Climbing ability |
| `bmi` | float | Body mass index | Derived | weight_kg / height_m^2 | pre-race | Climbing ability |
| `body_data_known` | bool | Both height and weight are known | Derived |  | pre-race | Missing body data is not random: it is sparse for lesser-known riders |
| `is_team_leader_bib` | bool | Bib number ends in 1 (the team's designated leader) | Derived | bib_number % 10 == 1 | pre-race | Team works for this rider |
| `team_n_riders` | int | Starters from the rider's team in this Tour | Derived | count by race and team | pre-race | Team size |
| `team_points_12m_teammates` | float | Sum of teammates' points_12m | Derived | team sum - own | pre-race | Support quality |
| `team_best_teammate_points` | float | Points of the best teammate (empty if no teammates) | Derived | max over teammates | pre-race | A stronger co-leader takes the team's focus |
| `rider_rank_in_team` | float | Rank of own points_12m within the team (1 = best) | Derived | rank, descending, ties share the best | pre-race | Who the team leader probably is |
| `is_team_top_scorer` | bool | Highest points_12m in the team, with points | Derived | rider_rank_in_team == 1 and points_12m > 0 | pre-race | Leader marker that does not depend on bib numbers |
| `share_of_team_points` | float | Own points_12m as a share of the team's total | Derived | own / team sum (0 if the team has none) | pre-race | Leader marker |
| `team_n_teammates_prev_top10` | int | Teammates with an earlier Tour top-10 finish | Derived | count over teammates of top10s_prev > 0 | pre-race | Support in the mountains |
| `rider_rank_in_team_stage_races` | float | Rank of own stage-race points within the team (1 = best) | Derived | rank, descending, ties share the best | pre-race | Leader by GC points, not all points |
| `team_lead_margin` | float | (own stage-race points - best teammate's) / the field's best; no teammates: own / field best | Derived | see description | pre-race | Positive: the team's clear leader; near zero: co-leaders; negative: a helper |
| `team_n_co_leaders` | int | Teammates whose stage-race points are at least half the field's best | Derived | count over teammates of stage_races_share_of_field_best >= 0.5 | pre-race | Several leaders share the team's work |
| `team_n_gt_top10_teammates` | int | Teammates with a Grand Tour top-10 in their career | Derived | count over teammates of n_gt_top10_career > 0 | pre-race | Depth of GC talent in the team |
| `team_n_gt_winner_teammates` | int | Teammates who won a Grand Tour before | Derived | count over teammates of best_gt_rank_career == 1 | pre-race | A former winner on the team |
| `team_rank_gt_career` | float | Rank of own best career Grand Tour rank within the team (1 = best) | Derived | rank, ascending, ties share the best | pre-race | Team hierarchy by track record |
| `bib_rank_in_team` | float | Rank of the bib number within the team (1 = lowest number) | Derived | rank of bib_number within the team; Tour only | pre-race | Teams give the leader the first number |
| `n_starters` | int | Riders on the start list | Derived | count | pre-race | Field size |
| `route_n_stages` | int | Stages including prologue | Derived | count of stages | pre-race | Route |
| `route_total_km` | float | Total distance | Derived | sum of distance_km | pre-race | Route |
| `route_n_mountain_stages` | int | Mountain stages | Derived | count stage_type = mountain | pre-race | Climbers' Tours |
| `route_n_hilly_stages` | int | Hilly stages | Derived | count | pre-race | Route |
| `route_n_flat_stages` | int | Flat stages | Derived | count | pre-race | Sprinters' Tours |
| `route_itt_km` | float | Individual time trial distance | Derived | sum | pre-race | Time-triallists' Tours |
| `route_ttt_km` | float | Team time trial distance | Derived | sum | pre-race | Team strength matters more |
| `route_n_hot_stages` | int | Stages whose finish normally reaches 30 C or more that month | Derived | count clim_t_max_c >= 30 | pre-race | Heat: some riders cope badly, abandon risk |
| `route_mean_clim_t_max_c` | float | Mean normal maximum temperature over the finishes, deg C | Derived | mean | pre-race | Heat |
| `route_mean_clim_precip_mm_day` | float | Mean normal daily rainfall over the finishes | Derived | mean | pre-race | Wet descents and crashes |
| `route_flat_stage_clim_wind_max_kmh` | float | Mean normal maximum wind on flat-stage finishes, km/h | Derived | mean | pre-race | Crosswinds split the field |
| `fit_mountain` | float | Mountain stage wins in the window x mountain stages in this Tour | Derived | wins_mountain_12m * route_n_mountain_stages | pre-race | Climber on a climbers' Tour |
| `fit_itt` | float | Time-trial wins in the window x time-trial km in this Tour | Derived | wins_itt_12m * route_itt_km | pre-race | Time-triallist on a time-trial Tour |

## `grand_tour_features`

The same rows and columns as tour_features, for the Tour, Giro and Vuelta together (race_slug tells them apart). Written by tour_features.py --all-grand-tours. Giro/Vuelta rows have no bib, route or start-list age.

Primary key: race_id + rider_id

| column | type | description | source | how calculated | availability | relation to the question |
|---|---|---|---|---|---|---|
| `race_id` | string | Tour edition | Derived |  | key | Join key |
| `year` | int | Season | Derived |  | key | Split train and test by year |
| `race_slug` | string | Race: tour-de-france, giro-d-italia or vuelta-a-espana | Derived | races.race_slug | key | Which Grand Tour the row is from (the default build has only the Tour) |
| `rider_id` | string | Rider | Derived |  | key | Join key |
| `rider_name` | string | Rider's name as written | Derived |  | key | Reading results |
| `tour_start` | date | First day of the Tour: the 'as of' date for every feature | Derived | races.start_date | metadata | Defines before the race |
| `gc_available` | bool | True when the Tour has been raced and its result is known (False for an upcoming Tour) | Derived | tour_participation.gc_available | metadata | Rows with False have no target |
| `title_annulled` | bool | True for the rank-1 rider of 1999-2005 (Armstrong's annulled wins) | Derived | tour_participation.title_annulled | metadata | Those labels are not official |
| `train_ok` | bool | True when the row has a usable target: the Tour is finished and the year is not 1999-2005 | Derived | gc_available and year not in 1999-2005 | metadata | Filter training rows with this |
| `y_winner` | bool | Won the Tour | Derived | tour_participation.is_winner | target | The question: who wins |
| `y_top3` | bool | Finished on the podium | Derived | tour_participation.is_top3 | target | Softer target; 3x more positives |
| `y_top10` | bool | Finished in the top 10 | Derived | tour_participation.is_top10 | target | Softer target; 10x more positives |
| `y_gc_rank` | int | Final GC rank; empty for non-finishers | Derived | tour_participation.gc_rank | target | Regression or ranking target |
| `is_giro` | bool | The row is from the Giro d'Italia | Derived | race_slug == giro-d-italia | pre-race | Lets a model trained on all Grand Tours tell them apart |
| `is_vuelta` | bool | The row is from the Vuelta a Espana | Derived | race_slug == vuelta-a-espana | pre-race | Lets a model trained on all Grand Tours tell them apart |
| `tours_prev` | int | Tours the rider started in earlier years (data starts 1990) | Derived | Count of earlier tour_participation rows | pre-race | Experience; the first Tours in the data have no history |
| `is_tour_debutant` | bool | No earlier Tour in the data | Derived | tours_prev == 0 | pre-race | Debutants rarely win; empty history columns are not 'bad results' |
| `tours_finished_prev` | int | Earlier Tours finished | Derived | Count of finished = true | pre-race | Durability |
| `tours_abandoned_prev` | int | Earlier Tours not finished (DNF, DNS, OTL, DSQ) | Derived | Count of finished = false | pre-race | Durability, crash and illness history |
| `abandon_rate_prev` | float | Share of earlier Tours not finished | Derived | tours_abandoned_prev / tours_prev | pre-race | Durability |
| `best_rank_prev` | float | Best GC rank in an earlier Tour | Derived | min(gc_rank), earlier Tours | pre-race | Strongest history feature |
| `mean_rank_prev` | float | Mean GC rank over earlier Tours finished | Derived | mean(gc_rank), earlier Tours | pre-race | Typical level |
| `last_tour_rank` | float | GC rank in the most recent earlier Tour (empty if not finished) | Derived | gc_rank of the latest earlier Tour | pre-race | Current level |
| `years_since_last_tour` | float | Years since the most recent earlier Tour | Derived | year - latest earlier year | pre-race | Comeback after a gap |
| `podiums_prev` | int | Earlier podium finishes | Derived | count(gc_rank <= 3) | pre-race | Proven GC contender |
| `top10s_prev` | int | Earlier top-10 finishes | Derived | count(gc_rank <= 10) | pre-race | Proven GC contender |
| `wins_prev` | int | Earlier wins (1999-2005 wins by Armstrong count: they were raced) | Derived | count(gc_rank == 1) | pre-race | Proven winner |
| `best_gap_s_prev` | float | Smallest gap to the winner in an earlier Tour, seconds (top 10 only before 2012) | Derived | min(gc_gap_s) | pre-race | How close the rider came |
| `is_defending_champion` | bool | Won the previous year's Tour | Derived | gc_rank == 1 in year - 1 | pre-race | Defending champions are favourites |
| `points_12m` | float | UCI-style points from races in the 365 days before the Tour | Derived | points.tour_form_table | pre-race | Recent all-round form |
| `points_rank_12m` | float | Rank of points_12m among every rider who scored (empty = no points) | Derived | points.tour_form_table | pre-race | Stand-in for the UCI ranking position |
| `points_rank_in_field` | int | Rank of points_12m among this Tour's starters | Derived | points.tour_form_table | pre-race | Who the favourites are in this field |
| `points_share_of_field_best` | float | points_12m as a share of the best starter's points | Derived | points_12m / max in the field | pre-race | Comparable across years, unlike raw points |
| `points_stage_races_12m` | float | Points from Tour, Giro, Vuelta and week-race classifications | Derived | points.tour_form_table | pre-race | GC ability |
| `stage_races_rank_in_field` | float | Rank of points_stage_races_12m among this Tour's starters | Derived | rank, descending, ties share the best | pre-race | GC favourites in this field |
| `stage_races_share_of_field_best` | float | points_stage_races_12m as a share of the best starter's | Derived | points_stage_races_12m / max in the field | pre-race | Comparable across years |
| `points_one_day_12m` | float | Points from monuments and classics | Derived | points.tour_form_table | pre-race | Puncheur / classics profile |
| `points_stage_wins_12m` | float | Points from stage wins | Derived | points.tour_form_table | pre-race | Stage hunter or GC rider |
| `n_scoring_results_12m` | int | Number of scored results | Derived | points.tour_form_table | pre-race | Consistency |
| `points_90d` | float | UCI-style points from races in the 90 days before the Tour | Derived | sum of race_points dated in [start - 90 days, start) | pre-race | Form right before the start (the Dauphine / Suisse period) |
| `points_90d_share_of_field_best` | float | points_90d as a share of the best starter's | Derived | points_90d / max in the field | pre-race | Comparable across years |
| `stage_races_margin` | float | Own stage-race points minus the best other starter's, divided by the field's best | Derived | (own - best of the others) / best | pre-race | Positive = clear favourite on points, negative = chasing; says how dominant the leader is |
| `stage_races_points_prev_year` | float | Stage-race points from the year before the 12-month window (days 365-730 before the start) | Derived | sum of race_points, stage-race buckets, in [start - 730, start - 365) | pre-race | Level a year ago, to see direction |
| `stage_races_points_change` | float | stage_races points now minus a year earlier | Derived | points_stage_races_12m - stage_races_points_prev_year | pre-race | Rising rider: positive; declining: negative |
| `stage_races_share_prev_year` | float | Last year's stage-race points as a share of the best starter's last-year points | Derived | prev-year points / max over this field | pre-race | Comparable across years |
| `stage_races_share_change` | float | stage_races_share_of_field_best now minus a year earlier | Derived | difference of the two shares | pre-race | Breakout: a rider moving up the field |
| `gt_starts_career` | int | Grand Tours (Tour, Giro, Vuelta) started before this race (data starts 1989-90) | Derived | count of results rows, earlier GTs | pre-race | Experience; breakout riders have few |
| `is_gt_debutant` | bool | No earlier Grand Tour in the data | Derived | gt_starts_career == 0 | pre-race | A first Grand Tour is rarely won |
| `best_gt_rank_career` | float | Best final rank in any earlier Grand Tour | Derived | min(rank) | pre-race | Proven three-week ability |
| `n_gt_top10_career` | int | Top-10 finishes in earlier Grand Tours | Derived | count | pre-race | Proven GC contender |
| `best_gt_rank_prev_year` | float | Best Grand Tour rank in the year before the 12-month window | Derived | min(rank), days 365-730 before | pre-race | Level a year ago |
| `gt_rank_improvement` | float | Best Grand Tour rank a year ago minus now (positive = moved up) | Derived | best_gt_rank_prev_year - best_gt_rank_12m | pre-race | Rising GC rider |
| `gt_entries_12m` | int | Grand Tours (Tour, Giro, Vuelta) entered in the 365 days before | Derived | count of results rows | pre-race | Racing load and experience |
| `gt_abandons_12m` | int | Of those, not finished (DNF, DNS, OTL) | Derived | count | pre-race | Injury / illness proxy: recent abandon |
| `best_gt_rank_12m` | float | Best Grand Tour GC rank in the window | Derived | min(rank) | pre-race | Recent 3-week racing level |
| `best_giro_rank_12m` | float | Rank in the Giro in the window (empty if not ridden or not finished) | Derived | min(rank), giro | pre-race | Giro-Tour double |
| `best_vuelta_rank_12m` | float | Rank in the Vuelta in the window | Derived | min(rank), vuelta | pre-race | Late-season form |
| `best_week_race_rank_12m` | float | Best rank in a week-long stage race (top 10 only) | Derived | min(rank) | pre-race | Pre-Tour form |
| `week_race_podiums_12m` | int | Podiums in week-long stage races | Derived | count(rank <= 3) | pre-race | Pre-Tour form |
| `week_race_wins_12m` | int | Wins in week-long stage races | Derived | count(rank == 1) | pre-race | Pre-Tour form |
| `best_classic_rank_12m` | float | Best rank in a monument or classic (top 10 only) | Derived | min(rank) | pre-race | One-day ability |
| `n_classic_top10_12m` | int | Top-10 finishes in monuments and classics | Derived | count | pre-race | One-day ability |
| `n_monument_top10_12m` | int | Top-10 finishes in the five monuments | Derived | count | pre-race | One-day ability |
| `dauphine_rank` | float | Final rank in this season's Criterium du Dauphine (top 10 only; empty = not top 10 or not ridden) | Derived | min(rank), dauphine, in the window | pre-race | The main Tour warm-up: climbers' form in June |
| `suisse_rank` | float | Final rank in this season's Tour de Suisse (top 10 only) | Derived | min(rank), tour-de-suisse, in the window | pre-race | The second Tour warm-up |
| `prep_race_best_rank` | float | Better of dauphine_rank and suisse_rank | Derived | min of the two | pre-race | Rode a warm-up race well |
| `prep_race_win` | bool | Won the Dauphine or the Tour de Suisse | Derived | prep_race_best_rank == 1 | pre-race | A warm-up win is a strong signal of peak form |
| `dauphine_gap_s` | float | Time gap in this season's Dauphine, seconds: behind the winner, or minus the winning margin for the winner (top 10 only) | Derived | gap_s; for rank 1: minus the second's gap | pre-race | How strong the warm-up form was, not just the rank |
| `suisse_gap_s` | float | Same for the Tour de Suisse | Derived | as dauphine_gap_s | pre-race | How strong the warm-up form was |
| `week_race_best_gap_s_12m` | float | Best signed time gap over all week-long stage races in the window (lower = better, negative = won by that margin) | Derived | min over week races | pre-race | Time-based form in stage races, not just rank |
| `best_gt_gap_s_12m` | float | Best signed time gap in a Grand Tour in the window (negative = won by that margin) | Derived | min over Tour, Giro, Vuelta | pre-race | How close the rider got to the best, not just the rank |
| `wins_stage_12m` | int | Stage wins in the window (Tour, Giro, Vuelta, week races) | Derived | count of stage_wins | pre-race | Winning ability |
| `wins_mountain_12m` | int | Stage wins on mountain stages | Derived | count | pre-race | Climbing ability |
| `wins_itt_12m` | int | Stage wins in individual time trials | Derived | count | pre-race | Time-trial ability |
| `wins_hilly_12m` | int | Stage wins on hilly stages | Derived | count | pre-race | Punch |
| `wins_flat_12m` | int | Stage wins on flat stages | Derived | count | pre-race | Sprinter marker: sprinters rarely win the Tour |
| `wins_gt_stage_12m` | int | Stage wins in Grand Tours (Tour, Giro, Vuelta) | Derived | count | pre-race | Quality of stage wins |
| `uci_rank_prev_season` | float | Official season-end UCI rank of the previous season (published top 10-25, 2005-2018) | Derived | uci_rankings_official, year - 1 | pre-race | Official view of who is good |
| `uci_table_published` | bool | An official table exists for the previous season | Derived | year - 1 in uci_rankings_official.year | pre-race | Tells 'unranked' from 'no data'; false for 2005 and 2020+ |
| `age_at_start` | float | Age in years on the Tour's first day | Derived | (tour_start - birthdate) / 365.25; start-list age if no birth date | pre-race | Winners peak around 25-32 |
| `height_m` | float | Height (today's value) | Derived | riders.height_m | pre-race | Climber vs time-triallist build |
| `weight_kg` | float | Weight (today's value) | Derived | riders.weight_kg | pre-race | Climbing ability |
| `bmi` | float | Body mass index | Derived | weight_kg / height_m^2 | pre-race | Climbing ability |
| `body_data_known` | bool | Both height and weight are known | Derived |  | pre-race | Missing body data is not random: it is sparse for lesser-known riders |
| `is_team_leader_bib` | bool | Bib number ends in 1 (the team's designated leader) | Derived | bib_number % 10 == 1 | pre-race | Team works for this rider |
| `team_n_riders` | int | Starters from the rider's team in this Tour | Derived | count by race and team | pre-race | Team size |
| `team_points_12m_teammates` | float | Sum of teammates' points_12m | Derived | team sum - own | pre-race | Support quality |
| `team_best_teammate_points` | float | Points of the best teammate (empty if no teammates) | Derived | max over teammates | pre-race | A stronger co-leader takes the team's focus |
| `rider_rank_in_team` | float | Rank of own points_12m within the team (1 = best) | Derived | rank, descending, ties share the best | pre-race | Who the team leader probably is |
| `is_team_top_scorer` | bool | Highest points_12m in the team, with points | Derived | rider_rank_in_team == 1 and points_12m > 0 | pre-race | Leader marker that does not depend on bib numbers |
| `share_of_team_points` | float | Own points_12m as a share of the team's total | Derived | own / team sum (0 if the team has none) | pre-race | Leader marker |
| `team_n_teammates_prev_top10` | int | Teammates with an earlier Tour top-10 finish | Derived | count over teammates of top10s_prev > 0 | pre-race | Support in the mountains |
| `rider_rank_in_team_stage_races` | float | Rank of own stage-race points within the team (1 = best) | Derived | rank, descending, ties share the best | pre-race | Leader by GC points, not all points |
| `team_lead_margin` | float | (own stage-race points - best teammate's) / the field's best; no teammates: own / field best | Derived | see description | pre-race | Positive: the team's clear leader; near zero: co-leaders; negative: a helper |
| `team_n_co_leaders` | int | Teammates whose stage-race points are at least half the field's best | Derived | count over teammates of stage_races_share_of_field_best >= 0.5 | pre-race | Several leaders share the team's work |
| `team_n_gt_top10_teammates` | int | Teammates with a Grand Tour top-10 in their career | Derived | count over teammates of n_gt_top10_career > 0 | pre-race | Depth of GC talent in the team |
| `team_n_gt_winner_teammates` | int | Teammates who won a Grand Tour before | Derived | count over teammates of best_gt_rank_career == 1 | pre-race | A former winner on the team |
| `team_rank_gt_career` | float | Rank of own best career Grand Tour rank within the team (1 = best) | Derived | rank, ascending, ties share the best | pre-race | Team hierarchy by track record |
| `bib_rank_in_team` | float | Rank of the bib number within the team (1 = lowest number) | Derived | rank of bib_number within the team; Tour only | pre-race | Teams give the leader the first number |
| `n_starters` | int | Riders on the start list | Derived | count | pre-race | Field size |
| `route_n_stages` | int | Stages including prologue | Derived | count of stages | pre-race | Route |
| `route_total_km` | float | Total distance | Derived | sum of distance_km | pre-race | Route |
| `route_n_mountain_stages` | int | Mountain stages | Derived | count stage_type = mountain | pre-race | Climbers' Tours |
| `route_n_hilly_stages` | int | Hilly stages | Derived | count | pre-race | Route |
| `route_n_flat_stages` | int | Flat stages | Derived | count | pre-race | Sprinters' Tours |
| `route_itt_km` | float | Individual time trial distance | Derived | sum | pre-race | Time-triallists' Tours |
| `route_ttt_km` | float | Team time trial distance | Derived | sum | pre-race | Team strength matters more |
| `route_n_hot_stages` | int | Stages whose finish normally reaches 30 C or more that month | Derived | count clim_t_max_c >= 30 | pre-race | Heat: some riders cope badly, abandon risk |
| `route_mean_clim_t_max_c` | float | Mean normal maximum temperature over the finishes, deg C | Derived | mean | pre-race | Heat |
| `route_mean_clim_precip_mm_day` | float | Mean normal daily rainfall over the finishes | Derived | mean | pre-race | Wet descents and crashes |
| `route_flat_stage_clim_wind_max_kmh` | float | Mean normal maximum wind on flat-stage finishes, km/h | Derived | mean | pre-race | Crosswinds split the field |
| `fit_mountain` | float | Mountain stage wins in the window x mountain stages in this Tour | Derived | wins_mountain_12m * route_n_mountain_stages | pre-race | Climber on a climbers' Tour |
| `fit_itt` | float | Time-trial wins in the window x time-trial km in this Tour | Derived | wins_itt_12m * route_itt_km | pre-race | Time-triallist on a time-trial Tour |

## `tt_winners`

Every Tour winner 1903-2019 with physical attributes.

Primary key: year

| column | type | description | source | how calculated | availability | relation to the question |
|---|---|---|---|---|---|---|
| `year` | int | Season | TidyTuesday 2020-04-07 | From start_date | key |  |
| `edition` | int | Edition number | TidyTuesday 2020-04-07 |  | metadata |  |
| `start_date` | date | First day of the Tour | TidyTuesday 2020-04-07 |  | pre-race |  |
| `winner_name` | string | Winner (still lists Armstrong for 1999-2005) | TidyTuesday 2020-04-07 |  | target | Cross-check of Wikipedia labels; history back to 1903 |
| `name_key` | string | Normalised name | Derived |  | key |  |
| `winner_team` | string | Winner's team | TidyTuesday 2020-04-07 |  | metadata |  |
| `race_distance_km` | float | Total Tour distance | TidyTuesday 2020-04-07 |  | pre-race | Route feature for old editions |
| `winning_time_h` | float | Winner's total time in hours | TidyTuesday 2020-04-07 |  | post-race |  |
| `winning_margin_h` | float | Margin to 2nd place in hours | TidyTuesday 2020-04-07 |  | post-race |  |
| `stage_wins` | int | Stages won by the winner | TidyTuesday 2020-04-07 |  | post-race |  |
| `stages_led` | int | Days in yellow | TidyTuesday 2020-04-07 |  | post-race |  |
| `height_m` | float | Winner's height | TidyTuesday 2020-04-07 |  | pre-race | Profile of a typical winner |
| `weight_kg` | float | Winner's weight | TidyTuesday 2020-04-07 |  | pre-race | Profile of a typical winner |
| `age` | int | Winner's age | TidyTuesday 2020-04-07 |  | pre-race | Profile of a typical winner |
| `born` | date | Winner's birth date | TidyTuesday 2020-04-07 |  | pre-race |  |
| `nationality` | string | Winner's nationality | TidyTuesday 2020-04-07 | Leading spaces stripped | pre-race |  |

## `tt_stages`

Tour stage list 1903-2017 with type and distance.

Primary key: year + stage_label

| column | type | description | source | how calculated | availability | relation to the question |
|---|---|---|---|---|---|---|
| `year` | int | Season | TidyTuesday 2020-04-07 | From date | key |  |
| `stage_label` | string | Stage number; '0' = prologue | Derived | 'P' -> '0' | key |  |
| `date` | date | Stage date | TidyTuesday 2020-04-07 |  | pre-race |  |
| `distance_km` | float | Stage length | TidyTuesday 2020-04-07 |  | pre-race | Route difficulty before 1990 |
| `origin` | string | Start town | TidyTuesday 2020-04-07 |  | pre-race |  |
| `destination` | string | Finish town | TidyTuesday 2020-04-07 |  | pre-race |  |
| `stage_type_raw` | string | Stage type as written in the source (18 spellings) | TidyTuesday 2020-04-07 |  | pre-race |  |
| `stage_type` | string | flat, hilly, mountain, individual_time_trial, team_time_trial, other | Derived | Keyword mapping of stage_type_raw | pre-race | Route difficulty: count of mountain stages, km of TT |
| `stage_winner` | string | Stage winner | TidyTuesday 2020-04-07 |  | post-race |  |
| `stage_winner_country` | string | Stage winner's country code | TidyTuesday 2020-04-07 |  | post-race |  |

## `tt_stage_results`

Per-rider stage placings 1903-2019 (no times: the source's time columns are corrupted upstream). The only per-stage results in the project.

Primary key: year + stage_label + rider_name

| column | type | description | source | how calculated | availability | relation to the question |
|---|---|---|---|---|---|---|
| `result_id` | int | Row number (surrogate key, added by build_db.py; not in the CSV): the source has a few exact duplicates | Derived |  | key |  |
| `year` | int | Season | TidyTuesday 2020-04-07 |  | key |  |
| `edition` | int | Edition | TidyTuesday 2020-04-07 |  | metadata |  |
| `stage_label` | string | Stage; '0' = prologue | Derived | From stage_results_id | key |  |
| `rank` | int | Stage position; empty when not ranked | TidyTuesday 2020-04-07 | Numeric part of rank | post-race | Lagged stage-performance features for pre-1990 history |
| `status` | string | 'finished', or DNF / DNS / OTL / DSQ / DF / NQ | Derived | Non-numeric rank values | post-race |  |
| `rider_name` | string | Rider (Surname First) | TidyTuesday 2020-04-07 |  | metadata |  |
| `name_key` | string | Normalised name, join to riders via rider_crosswalk | Derived |  | key |  |
| `age` | int | Age | TidyTuesday 2020-04-07 |  | pre-race |  |
| `team` | string | Team | TidyTuesday 2020-04-07 |  | pre-race |  |
| `points` | float | Points-classification points | TidyTuesday 2020-04-07 |  | post-race |  |
| `bib_number` | int | Race number | TidyTuesday 2020-04-07 |  | pre-race |  |

## Feature ideas this data supports

Following the spec's template (feature, source, calculation, availability, relation). All are computable from the tables above using only information dated before the Tour starts.

| feature | source tables | how it is calculated | availability | relation to the question |
|---|---|---|---|---|
| Previous Tour finishes: best / mean / last GC rank | tour_participation (earlier years) | min / mean / latest gc_rank over the rider's earlier Tours | post-race, lagged | Past Tour top finishers win far more often |
| Previous Tour podiums and wins | tour_participation | count of is_top3 / is_winner in earlier Tours | post-race, lagged | Strongest single signal |
| Number of previous Tours / abandon rate | tour_participation | count of rows; share with finished = false | post-race, lagged | Experience and durability |
| Grand Tour results in the past 12 months | results (giro-d-italia this season, vuelta-a-espana last season) | best rank and gap_s | post-race, lagged | 3-week racing ability |
| Pre-Tour form | results (dauphine, tour-de-suisse, ...) + races.end_date | top-10 placings this season in week races ending before the Tour start; count and best rank | post-race, lagged | Current form |
| Age at start | riders.birthdate, races.start_date | (start_date - birthdate) in years; startlists.age as fallback | pre-race | Winners peak around 25-32 |
| Height, weight, BMI | riders | weight / height^2, plus 'missing' flag | current | Climbing ability (sparse) |
| Team leader | startlists.is_team_leader_bib | bib ends in 1 | pre-race | Team works for this rider |
| Team strength | startlists + earlier results | number of teammates with a previous Grand Tour top 10 | pre-race (from lagged results) | Support in the mountains |
| Route difficulty | stages (tt_stages for history) | km of ITT; number of mountain stages; mountain-top arrivals | pre-race | Interact with rider type: climbers vs time-triallists |
| Expected stage heat / rain / wind | stage_weather (clim_*) | e.g. number of stages with normal max temp > 30 C; mean normal wind on flat stages | pre-race | Some riders cope badly with heat; crosswinds split the field |
| Recent abandon (injury proxy) | results (Tour, Giro, Vuelta) | DNF / DNS in a Grand Tour in the 12 months before the Tour, and the stage it happened on | post-race, lagged | No structured injury source exists; abandons capture most crashes and illnesses that matter |
| UCI-style points before the Tour | tour_form_points | points_12m, points_rank_12m, points_rank_in_field and the split by stage races / classics / stage wins | pre-race | Our stand-in for UCI points and ranking, the same scale every year |
| Official UCI ranking last season (2006-2019 Tours only) | uci_rankings_official (year = Tour year - 1); ready-made as v_tour_starters.uci_rank_prev_season + uci_table_published | rank, or 'not in the published top 10-25' (only meaningful where uci_table_published = 1) | post-race, lagged | Extra signal next to the points; too few years to train on alone and absent for 2020+ |
| Rider x route fit | earlier results + stages | e.g. past Tour rank in years with many mountain stages vs many TT km | post-race, lagged | Core idea of the question |

## Known limitations

- 1999-2005: Armstrong's wins were annulled with no new winner; the data keeps him at rank 1 and `tour_participation.title_annulled` flags those rows: drop the years or relabel. Other riders stripped in those years keep their places too.
- Titles and places reassigned after a doping case (Pereiro 2006, Schleck 2010, and places such as Kohl 2008, Armstrong 2009, Quintana 2022) follow the official final GC on each race page.
- Week races: Wikipedia has no stage table for many editions before about 2005, so stage wins there are missing (about 70% of editions have them).
- Class imbalance: about 1 winner in 180 starters per year. Consider training on is_top3 / is_top10 too, and evaluate per year (did the true winner get the highest probability?).
- Week-long races only give the top 10; Grand Tours and the Tour give every starter.
- Height and weight are filled on Wikidata mainly for well-known riders, and are today's values.
- No per-stage results after 2019 (TidyTuesday stops there), only stage winners.
- UCI points: there is no public source for the official ranking every year, so `race_points` rebuilds a reduced version from what we collect (top 10 of the Tour, Giro, Vuelta, 7 week races and 9 classics, plus stage wins). It leaves out every other race, so riders who score mostly elsewhere (sprinters in smaller races, for example) rank lower than officially. The validation report compares it with the official ranking for 2005-2018.
- Classics: a few editions have no parsable result table on Wikipedia (e.g. cancelled 2020 races); the validation report lists them.
- Weather: no pre-race forecast exists for a 3-week race, so climate normals are the pre-race input; actual weather is post-race only. Normals are monthly at roughly 50 km resolution, so mountain finishes look warmer than the summit really is.
- Injuries: no structured source; use the abandon history in results as a proxy.
- Wikipedia is edited by volunteers: the validation report cross-checks winners against TidyTuesday; spot-check anything surprising.
- Wikipedia text and data are CC BY-SA 4.0 and Wikidata is CC0: credit Wikipedia if you publish the data.
