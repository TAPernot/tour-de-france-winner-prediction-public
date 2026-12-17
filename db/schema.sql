-- Tour de France winner prediction: relational schema (SQLite).
--
-- One table per CSV in data/clean/; columns are described in data_dictionary.md.
-- build_db.py creates the tables from this file, loads the CSVs in the order
-- below (parents before children) and then checks every foreign key.
--
-- Conventions
--   dates      TEXT 'YYYY-MM-DD' (ISO 8601: sorts and compares correctly, and
--              works with SQLite's date() / julianday())
--   booleans   INTEGER 0 / 1
--   rider_id   Wikidata QID ('Q26904312'), or 'wp:<article>' / 'name:<key>'
--              for the few riders without one
--   race_id    '<race_slug>_<year>', e.g. 'tour-de-france_2024'

PRAGMA foreign_keys = ON;

-- ---------------------------------------------------------------------------
-- Core entities
-- ---------------------------------------------------------------------------
CREATE TABLE races (
    race_id          TEXT PRIMARY KEY,
    race_slug        TEXT NOT NULL,
    year             INTEGER NOT NULL,
    race_category    TEXT CHECK (race_category IN ('tour', 'grand-tour', 'week-race', 'monument', 'classic')),
    page_title       TEXT,
    start_date       TEXT,
    end_date         TEXT,
    is_target_race   INTEGER NOT NULL CHECK (is_target_race IN (0, 1)),
    results_coverage TEXT CHECK (results_coverage IN ('full', 'top10', 'none')),
    n_stages         INTEGER CHECK (n_stages > 0),
    total_km         REAL CHECK (total_km > 0),
    CHECK (end_date IS NULL OR start_date IS NULL OR end_date >= start_date)
);

CREATE TABLE riders (
    rider_id         TEXT PRIMARY KEY,
    wikidata_qid     TEXT UNIQUE,
    wiki_title       TEXT,
    rider_name       TEXT,
    name_key         TEXT,
    nationality      TEXT,
    birthdate        TEXT,
    birthdate_source TEXT CHECK (birthdate_source IN ('wikidata', 'wikipedia')),
    height_m         REAL CHECK (height_m BETWEEN 1.2 AND 2.3),
    weight_kg        REAL CHECK (weight_kg BETWEEN 35 AND 130)
);
CREATE INDEX idx_riders_name_key ON riders (name_key);

-- ---------------------------------------------------------------------------
-- Tour de France: route, field, outcome
-- ---------------------------------------------------------------------------
CREATE TABLE stages (
    stage_id         TEXT PRIMARY KEY,
    race_id          TEXT NOT NULL REFERENCES races (race_id),
    year             INTEGER NOT NULL,
    stage_label      TEXT NOT NULL,
    date             TEXT,
    course           TEXT,
    departure        TEXT,
    arrival          TEXT,
    distance_km      REAL CHECK (distance_km >= 0),
    stage_type_raw   TEXT,
    stage_type       TEXT CHECK (stage_type IN ('flat', 'hilly', 'mountain', 'individual_time_trial',
                                                'team_time_trial', 'other')),
    stage_winner     TEXT
);
CREATE INDEX idx_stages_race ON stages (race_id);

CREATE TABLE stage_weather (
    stage_id           TEXT PRIMARY KEY REFERENCES stages (stage_id),
    race_id            TEXT NOT NULL REFERENCES races (race_id),
    year               INTEGER NOT NULL,
    date               TEXT,
    finish_town        TEXT,
    finish_wiki_title  TEXT,
    latitude           REAL CHECK (latitude BETWEEN -90 AND 90),
    longitude          REAL CHECK (longitude BETWEEN -180 AND 180),
    coord_source       TEXT CHECK (coord_source IN ('wikidata', 'geocoded')),
    clim_t_mean_c      REAL,
    clim_t_max_c       REAL,
    clim_precip_mm_day REAL CHECK (clim_precip_mm_day >= 0),
    clim_wind_mean_kmh REAL CHECK (clim_wind_mean_kmh >= 0),
    clim_wind_max_kmh  REAL CHECK (clim_wind_max_kmh >= 0),
    clim_wind_dir_deg  REAL CHECK (clim_wind_dir_deg BETWEEN 0 AND 360),
    clim_period        TEXT,
    act_t_mean_c       REAL,
    act_t_max_c        REAL,
    act_precip_mm      REAL CHECK (act_precip_mm >= 0),
    act_wind_max_kmh   REAL CHECK (act_wind_max_kmh >= 0),
    act_wind_dir_deg   REAL CHECK (act_wind_dir_deg BETWEEN 0 AND 360)
);

CREATE TABLE startlists (
    race_id            TEXT NOT NULL REFERENCES races (race_id),
    year               INTEGER NOT NULL,
    rider_id           TEXT NOT NULL REFERENCES riders (rider_id),
    wiki_title         TEXT,
    rider_name         TEXT,
    name_key           TEXT,
    nationality        TEXT,
    team_name          TEXT,
    bib_number         INTEGER CHECK (bib_number > 0),
    is_team_leader_bib INTEGER CHECK (is_team_leader_bib IN (0, 1)),
    age                INTEGER CHECK (age BETWEEN 16 AND 50),
    PRIMARY KEY (race_id, rider_id)
);
CREATE INDEX idx_startlists_rider ON startlists (rider_id);

-- Final classification of every collected race (Tour, Giro, Vuelta: every
-- starter; week races and classics: top 10).
CREATE TABLE results (
    race_id          TEXT NOT NULL REFERENCES races (race_id),
    race_slug        TEXT NOT NULL,
    year             INTEGER NOT NULL,
    rank             INTEGER CHECK (rank >= 1),
    status           TEXT NOT NULL CHECK (status IN ('finished', 'DNF', 'DNS', 'OTL', 'DSQ', 'unknown')),
    left_on_stage    TEXT,
    rider_id         TEXT NOT NULL REFERENCES riders (rider_id),
    rider_name       TEXT,
    name_key         TEXT,
    nationality      TEXT,
    team_name        TEXT,
    gap_s            REAL CHECK (gap_s >= 0),
    total_time_s     REAL CHECK (total_time_s > 0),
    results_coverage TEXT CHECK (results_coverage IN ('full', 'top10', 'none')),
    PRIMARY KEY (race_id, rider_id)
);
CREATE INDEX idx_results_rider ON results (rider_id, year);

-- The modelling spine: one row per Tour starter, with the target.
CREATE TABLE tour_participation (
    race_id        TEXT NOT NULL REFERENCES races (race_id),
    year           INTEGER NOT NULL,
    rider_id       TEXT NOT NULL REFERENCES riders (rider_id),
    rider_name     TEXT,
    name_key       TEXT,
    team_name      TEXT,
    gc_rank        INTEGER CHECK (gc_rank >= 1),
    status         TEXT CHECK (status IN ('finished', 'DNF', 'DNS', 'OTL', 'DSQ', 'unknown')),
    left_on_stage  TEXT,
    gc_gap_s       REAL CHECK (gc_gap_s >= 0),
    gc_available   INTEGER NOT NULL CHECK (gc_available IN (0, 1)),
    finished       INTEGER CHECK (finished IN (0, 1)),
    is_winner      INTEGER CHECK (is_winner IN (0, 1)),
    is_top3        INTEGER CHECK (is_top3 IN (0, 1)),
    is_top10       INTEGER CHECK (is_top10 IN (0, 1)),
    title_annulled INTEGER NOT NULL CHECK (title_annulled IN (0, 1)),
    PRIMARY KEY (race_id, rider_id),
    FOREIGN KEY (race_id, rider_id) REFERENCES startlists (race_id, rider_id)
);

-- ---------------------------------------------------------------------------
-- Form: stage wins, UCI-style points, official ranking
-- ---------------------------------------------------------------------------
CREATE TABLE stage_wins (
    stage_id    TEXT PRIMARY KEY,
    race_id     TEXT NOT NULL REFERENCES races (race_id),
    race_slug   TEXT NOT NULL,
    year        INTEGER NOT NULL,
    date        TEXT,
    stage_label TEXT NOT NULL,
    stage_type  TEXT CHECK (stage_type IN ('flat', 'hilly', 'mountain', 'individual_time_trial',
                                           'team_time_trial', 'other')),
    rider_id    TEXT NOT NULL REFERENCES riders (rider_id),
    rider_name  TEXT
);
CREATE INDEX idx_stage_wins_rider ON stage_wins (rider_id, date);

CREATE TABLE race_points (
    point_id   INTEGER PRIMARY KEY,          -- surrogate key (row number)
    race_id    TEXT NOT NULL REFERENCES races (race_id),
    race_slug  TEXT NOT NULL,
    year       INTEGER NOT NULL,
    date       TEXT,
    category   TEXT NOT NULL CHECK (category IN ('tour', 'grand-tour', 'week-race', 'monument', 'classic')),
    source     TEXT NOT NULL CHECK (source IN ('result', 'stage_win')),
    stage_id   TEXT REFERENCES stage_wins (stage_id),
    rank       INTEGER NOT NULL CHECK (rank BETWEEN 1 AND 10),
    rider_id   TEXT NOT NULL REFERENCES riders (rider_id),
    rider_name TEXT,
    points     REAL NOT NULL CHECK (points > 0),
    CHECK ((source = 'stage_win') = (stage_id IS NOT NULL))
);
-- one result per rider per race, one row per stage win
CREATE UNIQUE INDEX uq_race_points ON race_points (race_id, rider_id, source, COALESCE(stage_id, ''));
CREATE INDEX idx_race_points_rider_date ON race_points (rider_id, date);

CREATE TABLE tour_form_points (
    race_id                TEXT NOT NULL,
    year                   INTEGER NOT NULL,
    rider_id               TEXT NOT NULL,
    points_12m             REAL NOT NULL CHECK (points_12m >= 0),
    points_rank_12m        INTEGER CHECK (points_rank_12m >= 1),
    points_rank_in_field   INTEGER NOT NULL CHECK (points_rank_in_field >= 1),
    points_stage_races_12m REAL NOT NULL CHECK (points_stage_races_12m >= 0),
    points_one_day_12m     REAL NOT NULL CHECK (points_one_day_12m >= 0),
    points_stage_wins_12m  REAL NOT NULL CHECK (points_stage_wins_12m >= 0),
    n_scoring_results_12m  INTEGER NOT NULL CHECK (n_scoring_results_12m >= 0),
    window_start           TEXT NOT NULL,
    window_end             TEXT NOT NULL,
    PRIMARY KEY (race_id, rider_id),
    FOREIGN KEY (race_id, rider_id) REFERENCES tour_participation (race_id, rider_id),
    CHECK (window_start < window_end)
);

CREATE TABLE uci_rankings_official (
    year        INTEGER NOT NULL,
    rank        INTEGER NOT NULL CHECK (rank >= 1),
    rider_id    TEXT NOT NULL REFERENCES riders (rider_id),
    rider_name  TEXT,
    nationality TEXT,
    team_name   TEXT,
    points      REAL CHECK (points >= 0),
    PRIMARY KEY (year, rank, rider_id)
);

-- ---------------------------------------------------------------------------
-- TidyTuesday history (1903-2019), joined to riders through the crosswalk
-- ---------------------------------------------------------------------------
CREATE TABLE rider_crosswalk (
    name_key TEXT NOT NULL,
    rider_id TEXT NOT NULL REFERENCES riders (rider_id),
    match    TEXT NOT NULL CHECK (match IN ('unique', 'ambiguous')),
    PRIMARY KEY (name_key, rider_id)
);

CREATE TABLE tt_winners (
    year             INTEGER PRIMARY KEY,
    edition          INTEGER,
    start_date       TEXT,
    winner_name      TEXT,
    name_key         TEXT,
    winner_team      TEXT,
    race_distance_km REAL,
    winning_time_h   REAL,
    winning_margin_h REAL,
    stage_wins       INTEGER,
    stages_led       INTEGER,
    height_m         REAL,
    weight_kg        REAL,
    age              INTEGER,
    born             TEXT,
    nationality      TEXT
);

CREATE TABLE tt_stages (
    year                 INTEGER NOT NULL,
    stage_label          TEXT NOT NULL,
    date                 TEXT,
    distance_km          REAL,
    origin               TEXT,
    destination          TEXT,
    stage_type_raw       TEXT,
    stage_type           TEXT,
    stage_winner         TEXT,
    stage_winner_country TEXT,
    PRIMARY KEY (year, stage_label)
);

CREATE TABLE tt_stage_results (
    result_id   INTEGER PRIMARY KEY,         -- surrogate key: the source has a few exact duplicates
    year        INTEGER NOT NULL,
    edition     INTEGER,
    stage_label TEXT NOT NULL,
    rank        INTEGER,
    status      TEXT,
    rider_name  TEXT,
    name_key    TEXT,
    age         INTEGER,
    team        TEXT,
    points      REAL,
    bib_number  INTEGER
);
CREATE INDEX idx_tt_stage_results_stage ON tt_stage_results (year, stage_label);
CREATE INDEX idx_tt_stage_results_name ON tt_stage_results (name_key);

-- ---------------------------------------------------------------------------
-- Views: the starting point for feature engineering
-- ---------------------------------------------------------------------------
-- One row per Tour starter with the pre-race facts that need no aggregation.
CREATE VIEW v_tour_starters AS
SELECT
    tp.race_id,
    tp.year,
    tp.rider_id,
    tp.rider_name,
    tp.team_name,
    r.start_date                                                     AS tour_start,
    ROUND((julianday(r.start_date) - julianday(rd.birthdate)) / 365.25, 2) AS age_at_start,
    rd.height_m,
    rd.weight_kg,
    sl.bib_number,
    sl.is_team_leader_bib,
    fp.points_12m,
    fp.points_rank_12m,
    fp.points_rank_in_field,
    fp.points_stage_races_12m,
    fp.points_one_day_12m,
    fp.points_stage_wins_12m,
    -- official season-end UCI rank of the PREVIOUS season (published 2005-2018, top 10-25):
    -- empty = not in the published table, or no table that year (see uci_table_published)
    uci.rank                                                          AS uci_rank_prev_season,
    (r.year - 1) IN (SELECT DISTINCT year FROM uci_rankings_official) AS uci_table_published,
    tp.gc_available,
    tp.is_winner,
    tp.is_top3,
    tp.is_top10,
    tp.title_annulled
FROM tour_participation tp
JOIN races r        ON r.race_id = tp.race_id
JOIN startlists sl  ON sl.race_id = tp.race_id AND sl.rider_id = tp.rider_id
JOIN riders rd      ON rd.rider_id = tp.rider_id
LEFT JOIN tour_form_points fp ON fp.race_id = tp.race_id AND fp.rider_id = tp.rider_id
LEFT JOIN uci_rankings_official uci ON uci.year = tp.year - 1 AND uci.rider_id = tp.rider_id;

-- One row per Tour: route difficulty and expected weather (all pre-race).
CREATE VIEW v_tour_route AS
SELECT
    s.race_id,
    s.year,
    COUNT(*)                                                               AS n_stages,
    ROUND(SUM(s.distance_km), 1)                                           AS total_km,
    SUM(s.stage_type = 'mountain')                                         AS n_mountain_stages,
    SUM(s.stage_type = 'hilly')                                            AS n_hilly_stages,
    ROUND(SUM(CASE WHEN s.stage_type = 'individual_time_trial' THEN s.distance_km ELSE 0 END), 1) AS itt_km,
    ROUND(SUM(CASE WHEN s.stage_type = 'team_time_trial' THEN s.distance_km ELSE 0 END), 1)       AS ttt_km,
    SUM(w.clim_t_max_c >= 30)                                              AS n_hot_stages,
    ROUND(AVG(w.clim_t_max_c), 1)                                          AS mean_clim_t_max_c,
    ROUND(AVG(w.clim_precip_mm_day), 2)                                    AS mean_clim_precip_mm_day,
    ROUND(AVG(CASE WHEN s.stage_type = 'flat' THEN w.clim_wind_max_kmh END), 1) AS flat_stage_clim_wind_max_kmh
FROM stages s
LEFT JOIN stage_weather w ON w.stage_id = s.stage_id
GROUP BY s.race_id, s.year;
