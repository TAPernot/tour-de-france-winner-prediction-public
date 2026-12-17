"""Single source of truth for the data dictionary.

`python -m tof_pipeline.dictionary` regenerates data_dictionary.md and
data_dictionary.csv. The tests check that every column the pipeline writes
is documented here.

Availability tells you whether a field can be a feature for predicting a Tour:
  key        identifier, used for joins only
  pre-race   known before the Tour starts -> usable as a feature for that Tour
  post-race  only known once a race is run -> use only from EARLIER races
             (e.g. "best previous Tour finish"), never for the same Tour
  target     the outcome to predict
  current    today's value, not the value at the time of each Tour
  metadata   bookkeeping, not a feature
"""
from __future__ import annotations

import csv
from pathlib import Path

WP = "Wikipedia"
WD = "Wikidata"
TT = "TidyTuesday 2020-04-07"
NP = "NASA POWER"
OM = "Open-Meteo"
DER = "Derived"

TABLES = {
    "races": ("One row per race edition: every Tour de France in the window plus the context races (Giro, Vuelta, Dauphiné, Tour de Suisse, Paris-Nice, Tirreno-Adriatico, Catalunya, Basque Country, Romandie, and nine one-day classics) for the same seasons and the season before.", "race_id"),
    "stages": ("One row per Tour de France stage: the route. Published in October before the race, so all of it except the winner is pre-race information.", "stage_id"),
    "startlists": ("One row per rider who started a Tour (or is entered for the upcoming one), from the 'List of teams and cyclists' page.", "race_id + rider_id"),
    "results": ("Final classification of every collected race. Tour, Giro and Vuelta: every starter, including abandons. Week-long races and classics: top 10 only.", "race_id + rider_id"),
    "tour_participation": ("The modelling spine and target: one row per rider per Tour, with the outcome. Join features onto this.", "race_id + rider_id"),
    "riders": ("One row per rider seen in any collected race, with biographical data.", "rider_id"),
    "rider_crosswalk": ("Links TidyTuesday rider names to rider_id, through name_key.", "name_key + rider_id"),
    "stage_weather": ("One row per Tour stage: finish location, climate normals for that month (known before the race) and the actual weather on the day (known only afterwards).", "stage_id"),
    "stage_wins": ("One row per stage won by a rider in the Tour, Giro, Vuelta and the seven week-long races (team time trials left out).", "stage_id"),
    "race_points": ("Our own UCI-style points: one row per scored result, i.e. a top-10 place in a race's final result or a stage win. Scale in config.py (POINTS_TOP10, STAGE_WIN_POINTS), the same for every season.", "race_id + rider_id + source + stage_id"),
    "tour_form_points": ("Per Tour starter: UCI-style points from races that ended in the 365 days before the Tour's first stage, and the rank they give. A reduced stand-in for the official UCI ranking, available for every year.", "race_id + rider_id"),
    "uci_rankings_official": ("Official season-end UCI individual ranking (top 10-25) as published on Wikipedia, 2005-2018 only. Used to check race_points; the previous season's table can also be a feature.", "year + rank + rider_id"),
    "tour_features": ("One row per rider per Tour: features built only from information dated before the Tour's start, plus the target. Written by tour_features.py (not by collect_data.py).", "race_id + rider_id"),
    "grand_tour_features": ("The same rows and columns as tour_features, for the Tour, Giro and Vuelta together (race_slug tells them apart). Written by tour_features.py --all-grand-tours. Giro/Vuelta rows have no bib, route or start-list age.", "race_id + rider_id"),
    "tt_winners": ("Every Tour winner 1903-2019 with physical attributes.", "year"),
    "tt_stages": ("Tour stage list 1903-2017 with type and distance.", "year + stage_label"),
    "tt_stage_results": ("Per-rider stage placings 1903-2019 (no times: the source's time columns are corrupted upstream). The only per-stage results in the project.", "year + stage_label + rider_name"),
}

# (table, column, type, description, source, how_calculated, availability, relevance)
D = [
    # races
    ("races", "race_id", "string", "Race edition, '<race_slug>_<year>', e.g. tour-de-france_2024", DER, "race_slug + '_' + year", "key", "Joins every race-level table"),
    ("races", "race_slug", "string", "Race: tour-de-france, giro-d-italia, vuelta-a-espana, dauphine, tour-de-suisse, paris-nice, tirreno-adriatico, volta-a-catalunya, itzulia-basque-country, tour-de-romandie, milan-san-remo, tour-of-flanders, paris-roubaix, liege-bastogne-liege, il-lombardia, strade-bianche, amstel-gold-race, fleche-wallonne, clasica-san-sebastian", DER, "", "key", "Tells the Tour apart from context races"),
    ("races", "race_category", "string", "tour, grand-tour, week-race, monument (the five biggest classics) or classic", DER, "config.RACE_CATEGORY", "metadata", "Picks the points scale; one-day results say more about puncheurs than GC riders"),
    ("races", "year", "int", "Season", DER, "", "key", "Time axis: split train/test by year"),
    ("races", "page_title", "string", "Wikipedia article used for dates and route", WP, "First of the candidate titles that exists", "metadata", ""),
    ("races", "start_date", "date", "First day of the race", WP, "Infobox 'Dates' row", "pre-race", "Defines 'before the race': only data dated before the Tour's start_date may feed a prediction"),
    ("races", "end_date", "date", "Last day of the race", WP, "Infobox 'Dates' row", "pre-race", "A context race counts as pre-Tour form only if end_date < Tour start_date (the Vuelta never does in the same season)"),
    ("races", "is_target_race", "bool", "True for the Tour de France", DER, "", "metadata", ""),
    ("races", "results_coverage", "string", "'full' (every starter), 'top10', or 'none' (page found but no classification table parsed)", DER, "", "metadata", "Week-race features can only use top-10 finishes"),
    ("races", "n_stages", "int", "Number of stages incl. prologue (Tour only)", WP, "Rows of the stage table", "pre-race", "Route feature"),
    ("races", "total_km", "float", "Total distance (Tour only)", DER, "Sum of stages.distance_km", "pre-race", "Route feature"),
    # stages
    ("stages", "stage_id", "string", "Stage, e.g. tour-de-france_2024_stage-14; prologue = stage-0", DER, "race_id + stage_label", "key", ""),
    ("stages", "race_id", "string", "Tour edition", DER, "", "key", ""),
    ("stages", "year", "int", "Season", DER, "", "key", ""),
    ("stages", "stage_label", "string", "Stage number; '0' = prologue; may carry a/b for split stages", WP, "Stage column, 'P' -> '0'", "pre-race", ""),
    ("stages", "date", "date", "Stage date", WP, "Date column + year", "pre-race", ""),
    ("stages", "course", "string", "Start and finish as written, e.g. 'Pau to Saint-Lary-Soulan'", WP, "", "pre-race", ""),
    ("stages", "departure", "string", "Start town", DER, "Text before ' to ' in course", "pre-race", ""),
    ("stages", "arrival", "string", "Finish town", DER, "Text after ' to ' in course", "pre-race", "Summit finishes favour climbers"),
    ("stages", "distance_km", "float", "Stage length in km", WP, "Distance column", "pre-race", "Route difficulty: total km, km of time trial"),
    ("stages", "stage_type_raw", "string", "Stage type as Wikipedia writes it, e.g. 'Mountain stage', 'Individual time trial'", WP, "Type column", "pre-race", ""),
    ("stages", "stage_type", "string", "flat, hilly, mountain, individual_time_trial, team_time_trial, other", DER, "Keyword mapping of stage_type_raw (same mapping as tt_stages)", "pre-race", "Route difficulty: count of mountain stages, km of ITT"),
    ("stages", "stage_winner", "string", "Stage winner (rider or team)", WP, "", "post-race", "Lagged only: previous Tour stage wins"),
    # startlists
    ("startlists", "race_id", "string", "Tour edition", DER, "", "key", ""),
    ("startlists", "year", "int", "Season", DER, "", "key", ""),
    ("startlists", "rider_id", "string", "Rider: Wikidata id (e.g. Q26904312); 'wp:<title>' if no Wikidata item; 'name:<name_key>' if no article", DER, "Article title -> redirects resolved -> Wikidata id", "key", "Defines who can win: the prediction population"),
    ("startlists", "wiki_title", "string", "Rider's Wikipedia article as linked from the list (may be a redirect)", WP, "", "metadata", ""),
    ("startlists", "rider_name", "string", "Rider name", WP, "", "metadata", ""),
    ("startlists", "name_key", "string", "Normalised name for cross-source joins", DER, "Accent-free lowercase tokens, sorted, joined with '-'", "key", ""),
    ("startlists", "nationality", "string", "Country name", WP, "", "pre-race", "Weak feature"),
    ("startlists", "team_name", "string", "Team at the Tour (season name)", WP, "", "pre-race", "Group riders into teams for team-strength features"),
    ("startlists", "bib_number", "int", "Race number. Team leaders wear x1 (1, 11, 21...)", WP, "No. column", "pre-race", "Strong signal of who the team rides for"),
    ("startlists", "is_team_leader_bib", "bool", "Bib number ends in 1", DER, "bib_number % 10 == 1", "pre-race", "Designated team leader"),
    ("startlists", "age", "int", "Age at the Tour", WP, "Age column", "pre-race", "Winners cluster around 25-32"),
    # results
    ("results", "race_id", "string", "Race edition", DER, "", "key", ""),
    ("results", "race_slug", "string", "Race", DER, "", "key", ""),
    ("results", "year", "int", "Season", DER, "", "key", ""),
    ("results", "rank", "int", "Final GC position; empty when the rider did not finish", WP, "Pos. column of rider list, or Rank of the final GC table", "post-race", "Tour: the target. Earlier Tours / Grand Tours / pre-Tour week races: the main 'historical performance' features"),
    ("results", "status", "string", "finished, DNF (abandoned), DNS (did not start a stage), OTL (outside time limit or eliminated), DSQ (disqualified, including results stripped later, e.g. Contador 2010, Kohl 2008)", DER, "Parsed from Pos., e.g. 'DNF-12', 'DNF (AB-12)'; then corrected with the race page's official final GC (top 10): riders missing from it after a title was reassigned become DSQ and the rest move up", "post-race", "Lagged: previous abandons"),
    ("results", "left_on_stage", "string", "Stage on which a non-finisher left; '0' = prologue", DER, "Parsed from Pos.", "post-race", "Crash / illness history"),
    ("results", "rider_id", "string", "Rider", DER, "See startlists.rider_id", "key", ""),
    ("results", "rider_name", "string", "Rider name", WP, "", "metadata", ""),
    ("results", "name_key", "string", "Normalised name", DER, "", "key", ""),
    ("results", "nationality", "string", "Country", WP, "", "pre-race", ""),
    ("results", "team_name", "string", "Team", WP, "", "pre-race", ""),
    ("results", "gap_s", "float", "Seconds behind the winner (0 for the winner). Tour 1991-2011 (most years): only the top 10, taken from the race page, since the rider lists have no time column", DER, "'+ 1h 22' 34\"' -> 4954", "post-race", "Lagged: how close a rider came"),
    ("results", "total_time_s", "float", "Rider's total time in seconds", DER, "Winner's time + gap_s", "post-race", ""),
    ("results", "results_coverage", "string", "'full' or 'top10' (see races)", DER, "", "metadata", "A rider missing from a 'top10' race did not finish top 10; it does not mean they did not start"),
    # tour_participation
    ("tour_participation", "race_id", "string", "Tour edition", DER, "", "key", ""),
    ("tour_participation", "year", "int", "Season", DER, "", "key", "Split train/test by year, never randomly"),
    ("tour_participation", "rider_id", "string", "Rider", DER, "", "key", ""),
    ("tour_participation", "rider_name", "string", "Rider name", DER, "", "metadata", ""),
    ("tour_participation", "name_key", "string", "Normalised name", DER, "", "key", ""),
    ("tour_participation", "team_name", "string", "Team at the Tour", DER, "", "pre-race", ""),
    ("tour_participation", "gc_rank", "int", "Final GC position; empty = did not finish", DER, "From results", "target", "Ranking target; also the source of 'previous Tour finishes' for later years"),
    ("tour_participation", "status", "string", "finished / DNF / DNS / OTL / DSQ", DER, "From results", "target", ""),
    ("tour_participation", "left_on_stage", "string", "Stage a non-finisher left on", DER, "From results", "target", ""),
    ("tour_participation", "gc_gap_s", "float", "Seconds behind the winner", DER, "From results.gap_s", "target", "Alternative regression target"),
    ("tour_participation", "gc_available", "bool", "False for an --upcoming Tour (not raced yet)", DER, "", "metadata", "Rows with false are the prediction set"),
    ("tour_participation", "finished", "bool", "Rider reached Paris", DER, "gc_rank not empty", "target", "Lagged: previous DNFs"),
    ("tour_participation", "is_winner", "bool", "Won the Tour", DER, "gc_rank == 1", "target", "THE target: the Random Forest predicts P(is_winner)"),
    ("tour_participation", "is_top3", "bool", "Podium", DER, "gc_rank <= 3", "target", "Secondary target, eases the 1-in-180 imbalance"),
    ("tour_participation", "is_top10", "bool", "Top 10", DER, "gc_rank <= 10", "target", "Secondary target"),
    ("tour_participation", "title_annulled", "bool", "Rank-1 row in 1999-2005 (Armstrong's annulled wins)", DER, "year in 1999-2005 and gc_rank == 1", "metadata", "Drop or relabel these years"),
    # riders
    ("riders", "rider_id", "string", "Rider", DER, "See startlists.rider_id", "key", ""),
    ("riders", "wikidata_qid", "string", "Wikidata item id", WD, "Wikipedia pageprops", "key", ""),
    ("riders", "wiki_title", "string", "Wikipedia article (after redirects)", WP, "", "metadata", ""),
    ("riders", "rider_name", "string", "Name (latest seen)", WP, "", "metadata", ""),
    ("riders", "name_key", "string", "Normalised name", DER, "", "key", ""),
    ("riders", "nationality", "string", "Country (latest seen)", WP, "", "pre-race", "Weak"),
    ("riders", "birthdate", "date", "Date of birth", WD, "Wikidata P569, else the sort key of the Age column on Wikipedia", "pre-race", "Age at Tour start = start_date - birthdate"),
    ("riders", "birthdate_source", "string", "wikidata or wikipedia", DER, "", "metadata", ""),
    ("riders", "height_m", "float", "Height in metres; often missing", WD, "P2048, cm converted to m", "current", "Rider characteristic; only filled for better-known riders, so treat missing as its own category"),
    ("riders", "weight_kg", "float", "Weight in kg; often missing, and today's value", WD, "P2067", "current", "Climbing ability (with height); same caveat"),
    # crosswalk
    ("rider_crosswalk", "name_key", "string", "Normalised name used in TidyTuesday tables", DER, "", "key", ""),
    ("rider_crosswalk", "rider_id", "string", "Matching rider_id", DER, "Equal name_key", "key", ""),
    ("rider_crosswalk", "match", "string", "'unique', or 'ambiguous' when two riders share the name (check by hand)", DER, "", "metadata", ""),
    # stage_weather
    ("stage_weather", "stage_id", "string", "Stage", DER, "", "key", "Join to stages"),
    ("stage_weather", "race_id", "string", "Tour edition", DER, "", "key", ""),
    ("stage_weather", "year", "int", "Season", DER, "", "key", ""),
    ("stage_weather", "date", "date", "Stage date", WP, "", "pre-race", ""),
    ("stage_weather", "finish_town", "string", "Finish town (text before any bracket)", WP, "", "pre-race", ""),
    ("stage_weather", "finish_wiki_title", "string", "Wikipedia article of the finish town, when linked", WP, "", "metadata", ""),
    ("stage_weather", "latitude", "float", "Finish latitude", WD + " / " + OM, "Wikidata P625 of the town; otherwise Open-Meteo geocoding of the name (Tour countries preferred)", "pre-race", ""),
    ("stage_weather", "longitude", "float", "Finish longitude", WD + " / " + OM, "As latitude", "pre-race", ""),
    ("stage_weather", "coord_source", "string", "wikidata or geocoded (empty = not found)", DER, "", "metadata", "Spot-check geocoded rows"),
    ("stage_weather", "clim_t_mean_c", "float", "Normal mean temperature for that month at the finish, deg C", NP, "MERRA-2 monthly climatology, parameter T2M", "pre-race", "Heat favours some riders; hot Tours raise abandon risk"),
    ("stage_weather", "clim_t_max_c", "float", "Normal average daily maximum temperature, deg C", NP, "T2M_MAX_AVG", "pre-race", "Same"),
    ("stage_weather", "clim_precip_mm_day", "float", "Normal rainfall, mm per day", NP, "PRECTOTCORR", "pre-race", "Wet descents and crash risk"),
    ("stage_weather", "clim_wind_mean_kmh", "float", "Normal mean wind speed at 10 m, km/h", NP, "WS10M x 3.6", "pre-race", "Crosswind / echelon risk on flat stages"),
    ("stage_weather", "clim_wind_max_kmh", "float", "Normal average daily maximum wind speed, km/h", NP, "WS10M_MAX_AVG x 3.6", "pre-race", "Same"),
    ("stage_weather", "clim_wind_dir_deg", "float", "Normal wind direction (where it blows from), degrees", NP, "WD10M", "pre-race", "Head/tail wind on the stage's direction"),
    ("stage_weather", "clim_period", "string", "Years the normals average over (a fixed recent period, e.g. 2001-2025)", NP, "", "metadata", "Normals for old Tours use later years too; weather is not an outcome, so this does not leak results"),
    ("stage_weather", "act_t_mean_c", "float", "Actual mean temperature on the stage day, deg C", OM, "ERA5 reanalysis daily, Europe/Paris day", "post-race", "Describe past races only"),
    ("stage_weather", "act_t_max_c", "float", "Actual maximum temperature, deg C", OM, "", "post-race", "Describe past races only"),
    ("stage_weather", "act_precip_mm", "float", "Actual rainfall, mm", OM, "", "post-race", "Describe past races only"),
    ("stage_weather", "act_wind_max_kmh", "float", "Actual maximum wind speed at 10 m, km/h", OM, "", "post-race", "Describe past races only"),
    ("stage_weather", "act_wind_dir_deg", "float", "Actual dominant wind direction, degrees", OM, "", "post-race", "Describe past races only"),
    # stage_wins
    ("stage_wins", "stage_id", "string", "Stage, e.g. giro-d-italia_2024_stage-16", DER, "race_id + stage_label", "key", ""),
    ("stage_wins", "race_id", "string", "Race edition", DER, "", "key", ""),
    ("stage_wins", "race_slug", "string", "Race", DER, "", "key", ""),
    ("stage_wins", "year", "int", "Season", DER, "", "key", ""),
    ("stage_wins", "date", "date", "Stage date", WP, "Date column + year", "post-race", "Only stages before the Tour start count as form"),
    ("stage_wins", "stage_label", "string", "Stage number; '0' = prologue", WP, "", "key", ""),
    ("stage_wins", "stage_type", "string", "flat, hilly, mountain, individual_time_trial, other", DER, "Keyword mapping of the Type column", "post-race", "Mountain and time-trial wins say most about GC ability"),
    ("stage_wins", "rider_id", "string", "Winner", DER, "Same id rules as results", "key", ""),
    ("stage_wins", "rider_name", "string", "Winner's name as written", WP, "'Winner' / 'Stage winner' column of the stage table", "metadata", ""),
    # race_points
    ("race_points", "point_id", "int", "Row number (surrogate key, added by build_db.py; not in the CSV)", DER, "", "key", ""),
    ("race_points", "race_id", "string", "Race edition", DER, "", "key", ""),
    ("race_points", "race_slug", "string", "Race", DER, "", "key", ""),
    ("race_points", "year", "int", "Season", DER, "", "key", ""),
    ("race_points", "date", "date", "When the points were earned: race end date for a result, stage date for a stage win", DER, "races.end_date or stage_wins.date", "post-race", "Window filter: only dates before the Tour start may count"),
    ("race_points", "category", "string", "tour, grand-tour, week-race, monument, classic", DER, "races.race_category", "metadata", ""),
    ("race_points", "source", "string", "'result' (final classification place) or 'stage_win'", DER, "", "key", ""),
    ("race_points", "stage_id", "string", "Stage, for stage wins; empty for results", DER, "", "key", ""),
    ("race_points", "rank", "int", "Place (1-10); 1 for stage wins", WP, "", "post-race", ""),
    ("race_points", "rider_id", "string", "Rider", DER, "", "key", ""),
    ("race_points", "rider_name", "string", "Rider's name as written", WP, "", "metadata", ""),
    ("race_points", "points", "float", "Points for this result", DER, "POINTS_TOP10[category][rank-1] or STAGE_WIN_POINTS[category] (config.py). Tour 1300 for a win, Giro/Vuelta 1100, monuments 800, other classics and week races 500; stage wins 210 / 180 / 60", "post-race", "Lagged only, via tour_form_points"),
    # tour_form_points
    ("tour_form_points", "race_id", "string", "Tour edition", DER, "", "key", "Join to tour_participation"),
    ("tour_form_points", "year", "int", "Season", DER, "", "key", ""),
    ("tour_form_points", "rider_id", "string", "Rider", DER, "", "key", ""),
    ("tour_form_points", "points_12m", "float", "UCI-style points in the 365 days before the Tour's first stage", DER, "Sum of race_points.points with window_start <= date <= window_end", "pre-race", "Recent all-round form; the stand-in for UCI points"),
    ("tour_form_points", "points_rank_12m", "int", "Rank of points_12m among every rider who scored in the window (empty = no points)", DER, "Descending rank, ties share the best rank", "pre-race", "Stand-in for the UCI ranking position"),
    ("tour_form_points", "points_rank_in_field", "int", "Rank of points_12m among this Tour's starters", DER, "As above, starters only", "pre-race", "Who the favourites are in this field"),
    ("tour_form_points", "points_stage_races_12m", "float", "Part of points_12m from final classifications of the Tour, Giro, Vuelta and week races", DER, "", "pre-race", "GC ability: the closest to what wins the Tour"),
    ("tour_form_points", "points_one_day_12m", "float", "Part of points_12m from monuments and classics", DER, "", "pre-race", "Puncheur / classics profile; usually not a GC contender"),
    ("tour_form_points", "points_stage_wins_12m", "float", "Part of points_12m from stage wins", DER, "", "pre-race", "Sprinters and climbers both win stages: combine with stage_wins.stage_type"),
    ("tour_form_points", "n_scoring_results_12m", "int", "Number of scored results in the window", DER, "", "pre-race", "Consistency"),
    ("tour_form_points", "window_start", "date", "First day counted (Tour start - 365 days)", DER, "", "metadata", ""),
    ("tour_form_points", "window_end", "date", "Last day counted (the day before the Tour starts)", DER, "", "metadata", ""),
    # uci_rankings_official
    ("uci_rankings_official", "year", "int", "Season", WP, "", "key", "Use the previous season's table for a Tour, never the same season's"),
    ("uci_rankings_official", "rank", "int", "Official rank at season end", WP, "'<year> UCI ProTour' (2005-08), 'UCI World Ranking' (2009-10), 'UCI World Tour' (2011-18), Individual table", "post-race", "Lagged by one season: ranking going into the Tour"),
    ("uci_rankings_official", "rider_id", "string", "Rider", DER, "", "key", ""),
    ("uci_rankings_official", "rider_name", "string", "Rider's name as written", WP, "", "metadata", ""),
    ("uci_rankings_official", "nationality", "string", "Nationality", WP, "", "metadata", ""),
    ("uci_rankings_official", "team_name", "string", "Team at season end", WP, "", "metadata", ""),
    ("uci_rankings_official", "points", "float", "Official points (the scale changed several times: compare within a season only)", WP, "", "post-race", "Checks how close race_points comes to the official ranking"),
    # tt_winners
    ("tt_winners", "year", "int", "Season", TT, "From start_date", "key", ""),
    ("tt_winners", "edition", "int", "Edition number", TT, "", "metadata", ""),
    ("tt_winners", "start_date", "date", "First day of the Tour", TT, "", "pre-race", ""),
    ("tt_winners", "winner_name", "string", "Winner (still lists Armstrong for 1999-2005)", TT, "", "target", "Cross-check of Wikipedia labels; history back to 1903"),
    ("tt_winners", "name_key", "string", "Normalised name", DER, "", "key", ""),
    ("tt_winners", "winner_team", "string", "Winner's team", TT, "", "metadata", ""),
    ("tt_winners", "race_distance_km", "float", "Total Tour distance", TT, "", "pre-race", "Route feature for old editions"),
    ("tt_winners", "winning_time_h", "float", "Winner's total time in hours", TT, "", "post-race", ""),
    ("tt_winners", "winning_margin_h", "float", "Margin to 2nd place in hours", TT, "", "post-race", ""),
    ("tt_winners", "stage_wins", "int", "Stages won by the winner", TT, "", "post-race", ""),
    ("tt_winners", "stages_led", "int", "Days in yellow", TT, "", "post-race", ""),
    ("tt_winners", "height_m", "float", "Winner's height", TT, "", "pre-race", "Profile of a typical winner"),
    ("tt_winners", "weight_kg", "float", "Winner's weight", TT, "", "pre-race", "Profile of a typical winner"),
    ("tt_winners", "age", "int", "Winner's age", TT, "", "pre-race", "Profile of a typical winner"),
    ("tt_winners", "born", "date", "Winner's birth date", TT, "", "pre-race", ""),
    ("tt_winners", "nationality", "string", "Winner's nationality", TT, "Leading spaces stripped", "pre-race", ""),
    # tt_stages
    ("tt_stages", "year", "int", "Season", TT, "From date", "key", ""),
    ("tt_stages", "stage_label", "string", "Stage number; '0' = prologue", DER, "'P' -> '0'", "key", ""),
    ("tt_stages", "date", "date", "Stage date", TT, "", "pre-race", ""),
    ("tt_stages", "distance_km", "float", "Stage length", TT, "", "pre-race", "Route difficulty before 1990"),
    ("tt_stages", "origin", "string", "Start town", TT, "", "pre-race", ""),
    ("tt_stages", "destination", "string", "Finish town", TT, "", "pre-race", ""),
    ("tt_stages", "stage_type_raw", "string", "Stage type as written in the source (18 spellings)", TT, "", "pre-race", ""),
    ("tt_stages", "stage_type", "string", "flat, hilly, mountain, individual_time_trial, team_time_trial, other", DER, "Keyword mapping of stage_type_raw", "pre-race", "Route difficulty: count of mountain stages, km of TT"),
    ("tt_stages", "stage_winner", "string", "Stage winner", TT, "", "post-race", ""),
    ("tt_stages", "stage_winner_country", "string", "Stage winner's country code", TT, "", "post-race", ""),
    # tt_stage_results
    ("tt_stage_results", "result_id", "int", "Row number (surrogate key, added by build_db.py; not in the CSV): the source has a few exact duplicates", DER, "", "key", ""),
    ("tt_stage_results", "year", "int", "Season", TT, "", "key", ""),
    ("tt_stage_results", "edition", "int", "Edition", TT, "", "metadata", ""),
    ("tt_stage_results", "stage_label", "string", "Stage; '0' = prologue", DER, "From stage_results_id", "key", ""),
    ("tt_stage_results", "rank", "int", "Stage position; empty when not ranked", TT, "Numeric part of rank", "post-race", "Lagged stage-performance features for pre-1990 history"),
    ("tt_stage_results", "status", "string", "'finished', or DNF / DNS / OTL / DSQ / DF / NQ", DER, "Non-numeric rank values", "post-race", ""),
    ("tt_stage_results", "rider_name", "string", "Rider (Surname First)", TT, "", "metadata", ""),
    ("tt_stage_results", "name_key", "string", "Normalised name, join to riders via rider_crosswalk", DER, "", "key", ""),
    ("tt_stage_results", "age", "int", "Age", TT, "", "pre-race", ""),
    ("tt_stage_results", "team", "string", "Team", TT, "", "pre-race", ""),
    ("tt_stage_results", "points", "float", "Points-classification points", TT, "", "post-race", ""),
    ("tt_stage_results", "bib_number", "int", "Race number", TT, "", "pre-race", ""),
]

# tour_features columns come from the catalogue in features.py, so the two cannot drift apart.
from . import features as _features  # noqa: E402

DERIVED_TABLES = {"tour_features", "grand_tour_features"}
D += [(table, c, t, desc, DER, how, _features.AVAILABILITY.get(g, "pre-race"), rel)
      for table in ("tour_features", "grand_tour_features") for c, t, g, desc, how, rel in _features.C]

# Database keys (db/schema.sql), for the diagram: table -> (primary key, {column: parent table})
DB_KEYS = {
    "races": (["race_id"], {}),
    "riders": (["rider_id"], {}),
    "stages": (["stage_id"], {"race_id": "races"}),
    "stage_weather": (["stage_id"], {"stage_id": "stages", "race_id": "races"}),
    "startlists": (["race_id", "rider_id"], {"race_id": "races", "rider_id": "riders"}),
    "results": (["race_id", "rider_id"], {"race_id": "races", "rider_id": "riders"}),
    "tour_participation": (["race_id", "rider_id"], {"race_id": "startlists", "rider_id": "riders"}),
    "stage_wins": (["stage_id"], {"race_id": "races", "rider_id": "riders"}),
    "race_points": (["point_id"], {"race_id": "races", "rider_id": "riders", "stage_id": "stage_wins"}),
    "tour_form_points": (["race_id", "rider_id"], {"race_id": "tour_participation"}),
    "uci_rankings_official": (["year", "rank", "rider_id"], {"rider_id": "riders"}),
    "rider_crosswalk": (["name_key", "rider_id"], {"rider_id": "riders"}),
    "tt_winners": (["year"], {}),
    "tt_stages": (["year", "stage_label"], {}),
    "tt_stage_results": (["result_id"], {}),
}


def mermaid_er() -> list[str]:
    """Entity-relationship diagram (Mermaid: GitHub renders it). Key columns only."""
    types = {(r[0], r[1]): r[2] for r in D}
    out = ["```mermaid", "erDiagram"]
    for parent_child in sorted({(par, t) for t, (_, fks) in DB_KEYS.items() for par in fks.values()}):
        par, child = parent_child
        out.append(f'    {par} ||--o{{ {child} : ""')
    out.append('    tt_winners }o..o{ rider_crosswalk : "name_key"')
    out.append('    tt_stage_results }o..o{ rider_crosswalk : "name_key"')
    for t, (pk, fks) in DB_KEYS.items():
        out.append(f"    {t} {{")
        for c in dict.fromkeys(pk + list(fks)):
            typ = {"int": "int", "float": "float", "bool": "int", "date": "date"}.get(types.get((t, c), "string"), "string")
            tags = ",".join(x for x, ok in (("PK", c in pk), ("FK", c in fks)) if ok)
            out.append(f"        {typ} {c} {tags}".rstrip())
        out.append("    }")
    out.append("```")
    return out


FIELDS = ["table", "column", "type", "description", "source", "how_calculated", "availability", "relevance_to_question"]


def as_rows():
    return [dict(zip(FIELDS, r)) for r in D]


def write(project_dir: Path) -> None:
    with (project_dir / "data_dictionary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(as_rows())
    md = [
        "# Data dictionary: Tour de France winner prediction",
        "",
        "Question: can historical race performance, rider characteristics and route difficulty "
        "predict the Tour de France winner before the race begins?",
        "",
        "Every table lives in `data/clean/<table>.csv`. Generated from `tof_pipeline/dictionary.py`; "
        "a machine-readable copy is `data_dictionary.csv`.",
        "",
        "## Sources",
        "",
        "| source | what | years | how |",
        "|---|---|---|---|",
        "| Wikipedia (en) | Per Tour: every starter with bib, team, age, birth date, final position or abandon stage, time gap; stage list with date, course, distance, type. Giro and Vuelta: same rider lists and stage winners. Seven week-long stage races: dates, stage winners and top-10 GC. Nine one-day classics: date and top 10. Official UCI season rankings 2005-2018 | 1990 to last Tour by default (`--start-year`) | Official MediaWiki API (`action=parse`), 1 request per second, answers cached in `data/raw/wikipedia/` |",
        "| Wikidata | Birth date, height, weight per rider; coordinates of stage finish towns | same riders | Official API (`wbgetentities`, 50 per request), cached in `data/raw/wikidata/` |",
        "| NASA POWER (power.larc.nasa.gov) | Climate normals per finish location and month: temperature, max temperature, rainfall, wind speed and direction | fixed recent period (2001-2025) | Climatology API, one request per location, cached in `data/raw/nasa_power/` |",
        "| Open-Meteo (open-meteo.com) | Actual stage-day weather (ERA5 reanalysis); geocoding for unlinked towns | every stage | Archive and geocoding APIs, free non-commercial use, CC BY 4.0, cached in `data/raw/open_meteo/` |",
        "| TidyTuesday 2020-04-07 (github.com/rfordatascience/tidytuesday) | Winners with height/weight/age, stage list with types, per-rider stage placings | 1903-2019 (stages to 2017) | Static CSV download, cached in `data/raw/tidytuesday/` |",
        "| Derived | keys, normalised names, seconds, gaps, labels | | `tof_pipeline/clean.py` |",
        "",
        "## Availability: what may be used as a feature",
        "",
        "The model must only see what was known before the Tour's `start_date`.",
        "",
        "| availability | meaning | how to use |",
        "|---|---|---|",
        "| key | identifier | joins only |",
        "| pre-race | known before the Tour starts (route, startlist, bib, age, birth date) | feature for the same Tour |",
        "| post-race | known only after a race is run | feature only when taken from EARLIER races (previous Tours, previous seasons, context races that ended before the Tour started) |",
        "| target | the outcome | label (`tour_participation.is_winner`) |",
        "| current | today's value (height, weight) | usable, but it is not the value at the time of older Tours |",
        "| metadata | bookkeeping | not a feature |",
        "",
        "## Database",
        "",
        "`python build_db.py` loads these tables into one SQLite file, `data/tof.db`, using "
        "`db/schema.sql` (primary keys, foreign keys and CHECK rules; the build stops if any row breaks one). "
        "Two views are ready for feature engineering: `v_tour_starters` (one row per starter with age at start, "
        "points and the target) and `v_tour_route` (route difficulty and expected weather per Tour). "
        "Example queries are in `db/queries/`. Key columns and links:",
        "",
        *mermaid_er(),
        "",
        "## Relationships",
        "",
        "```",
        "races (race_id) 1--* stages (stage_id)",
        "races (race_id) 1--* startlists, results, tour_participation",
        "riders (rider_id) 1--* startlists, results, tour_participation, stage_wins",
        "results + stage_wins --> race_points --(365 days before each Tour)--> tour_form_points",
        "tt_* tables --(name_key)--> rider_crosswalk --(rider_id)--> riders",
        "```",
        "",
    ]
    by_table: dict[str, list] = {}
    for r in D:
        by_table.setdefault(r[0], []).append(r)
    for t, (desc, key) in TABLES.items():
        md += [f"## `{t}`", "", desc, "", f"Primary key: {key}", "",
               "| column | type | description | source | how calculated | availability | relation to the question |",
               "|---|---|---|---|---|---|---|"]
        for r in by_table.get(t, []):
            cells = [f"`{r[1]}`"] + [str(x).replace("|", "/") for x in r[2:]]
            md.append("| " + " | ".join(cells) + " |")
        md.append("")
    md += [
        "## Feature ideas this data supports",
        "",
        "Following the spec's template (feature, source, calculation, availability, relation). All are computable from the tables above using only information dated before the Tour starts.",
        "",
        "| feature | source tables | how it is calculated | availability | relation to the question |",
        "|---|---|---|---|---|",
        "| Previous Tour finishes: best / mean / last GC rank | tour_participation (earlier years) | min / mean / latest gc_rank over the rider's earlier Tours | post-race, lagged | Past Tour top finishers win far more often |",
        "| Previous Tour podiums and wins | tour_participation | count of is_top3 / is_winner in earlier Tours | post-race, lagged | Strongest single signal |",
        "| Number of previous Tours / abandon rate | tour_participation | count of rows; share with finished = false | post-race, lagged | Experience and durability |",
        "| Grand Tour results in the past 12 months | results (giro-d-italia this season, vuelta-a-espana last season) | best rank and gap_s | post-race, lagged | 3-week racing ability |",
        "| Pre-Tour form | results (dauphine, tour-de-suisse, ...) + races.end_date | top-10 placings this season in week races ending before the Tour start; count and best rank | post-race, lagged | Current form |",
        "| Age at start | riders.birthdate, races.start_date | (start_date - birthdate) in years; startlists.age as fallback | pre-race | Winners peak around 25-32 |",
        "| Height, weight, BMI | riders | weight / height^2, plus 'missing' flag | current | Climbing ability (sparse) |",
        "| Team leader | startlists.is_team_leader_bib | bib ends in 1 | pre-race | Team works for this rider |",
        "| Team strength | startlists + earlier results | number of teammates with a previous Grand Tour top 10 | pre-race (from lagged results) | Support in the mountains |",
        "| Route difficulty | stages (tt_stages for history) | km of ITT; number of mountain stages; mountain-top arrivals | pre-race | Interact with rider type: climbers vs time-triallists |",
        "| Expected stage heat / rain / wind | stage_weather (clim_*) | e.g. number of stages with normal max temp > 30 C; mean normal wind on flat stages | pre-race | Some riders cope badly with heat; crosswinds split the field |",
        "| Recent abandon (injury proxy) | results (Tour, Giro, Vuelta) | DNF / DNS in a Grand Tour in the 12 months before the Tour, and the stage it happened on | post-race, lagged | No structured injury source exists; abandons capture most crashes and illnesses that matter |",
        "| UCI-style points before the Tour | tour_form_points | points_12m, points_rank_12m, points_rank_in_field and the split by stage races / classics / stage wins | pre-race | Our stand-in for UCI points and ranking, the same scale every year |",
        "| Official UCI ranking last season (2006-2019 Tours only) | uci_rankings_official (year = Tour year - 1); ready-made as v_tour_starters.uci_rank_prev_season + uci_table_published | rank, or 'not in the published top 10-25' (only meaningful where uci_table_published = 1) | post-race, lagged | Extra signal next to the points; too few years to train on alone and absent for 2020+ |",
        "| Rider x route fit | earlier results + stages | e.g. past Tour rank in years with many mountain stages vs many TT km | post-race, lagged | Core idea of the question |",
        "",
        "## Known limitations",
        "",
        "- 1999-2005: Armstrong's wins were annulled with no new winner; the data keeps him at rank 1 and `tour_participation.title_annulled` flags those rows: drop the years or relabel. Other riders stripped in those years keep their places too.",
        "- Titles and places reassigned after a doping case (Pereiro 2006, Schleck 2010, and places such as Kohl 2008, Armstrong 2009, Quintana 2022) follow the official final GC on each race page.",
        "- Week races: Wikipedia has no stage table for many editions before about 2005, so stage wins there are missing (about 70% of editions have them).",
        "- Class imbalance: about 1 winner in 180 starters per year. Consider training on is_top3 / is_top10 too, and evaluate per year (did the true winner get the highest probability?).",
        "- Week-long races only give the top 10; Grand Tours and the Tour give every starter.",
        "- Height and weight are filled on Wikidata mainly for well-known riders, and are today's values.",
        "- No per-stage results after 2019 (TidyTuesday stops there), only stage winners.",
        "- UCI points: there is no public source for the official ranking every year, so `race_points` rebuilds a reduced version from what we collect (top 10 of the Tour, Giro, Vuelta, 7 week races and 9 classics, plus stage wins). It leaves out every other race, so riders who score mostly elsewhere (sprinters in smaller races, for example) rank lower than officially. The validation report compares it with the official ranking for 2005-2018.",
        "- Classics: a few editions have no parsable result table on Wikipedia (e.g. cancelled 2020 races); the validation report lists them.",
        "- Weather: no pre-race forecast exists for a 3-week race, so climate normals are the pre-race input; actual weather is post-race only. Normals are monthly at roughly 50 km resolution, so mountain finishes look warmer than the summit really is.",
        "- Injuries: no structured source; use the abandon history in results as a proxy.",
        "- Wikipedia is edited by volunteers: the validation report cross-checks winners against TidyTuesday; spot-check anything surprising.",
        "- Wikipedia text and data are CC BY-SA 4.0 and Wikidata is CC0: credit Wikipedia if you publish the data.",
        "",
    ]
    (project_dir / "data_dictionary.md").write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    from .config import PROJECT_DIR
    write(PROJECT_DIR)
    print("wrote data_dictionary.md and data_dictionary.csv")
