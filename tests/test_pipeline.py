"""Offline tests for the pipeline. Run:  python -m pytest tests -q

Fixtures in tests/fixtures are trimmed copies of real Wikipedia pages.
Live check against the Wikipedia API (2 Tours, ~10 requests):
      TOF_LIVE=1 python -m pytest tests -q -k live
"""
import os
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tof_pipeline import clean, config, points, tidytuesday  # noqa: E402
from tof_pipeline import wikipedia as wp  # noqa: E402
from tof_pipeline.names import name_key  # noqa: E402

FX = Path(__file__).parent / "fixtures"


def fx(name: str) -> str:
    return (FX / name).read_text(encoding="utf-8")


def test_name_key_matches_across_sources():
    assert name_key("POGAČAR Tadej") == name_key("Tadej Pogačar") == "pogacar-tadej"
    assert name_key("Van Avermaet Greg") == name_key("Greg VAN AVERMAET")
    assert name_key(None) is None


@pytest.mark.parametrize("raw,expected", [
    ("90h 43' 20\"", 90 * 3600 + 43 * 60 + 20),
    ("+ 1h 22' 34\"", 3600 + 22 * 60 + 34),
    ("+ 6' 17\"", 377.0),
    ("+ 8\"", 8.0),
    ("—", None),
    (None, None),
    (float("nan"), None),      # empty Time cell arrives from pandas as NaN
])
def test_parse_duration(raw, expected):
    assert wp.parse_duration(raw) == expected


@pytest.mark.parametrize("raw,expected", [
    ("1", (1, "finished", None)),
    ("DNF-13", (None, "DNF", "13")),
    ("DNF (AB-15)", (None, "DNF", "15")),
    ("DNF (NP-17)", (None, "DNS", "17")),
    ("DNS-P", (None, "DNS", "0")),
    ("OTL-4", (None, "OTL", "4")),
    ("DNF", (None, "DNF", None)),
    ("2nd (awarded 1st)", (1, "finished", None)),   # Pereiro 2006
    ("Elim-12", (None, "OTL", "12")),
    ("COV-8", (None, "DNF", "8")),
    ("DSQ", (None, "DSQ", None)),
    ("172 DNF-19", (None, "DNF", "19")),              # hidden sort key in front (Giro 2009)
])
def test_parse_position(raw, expected):
    assert wp.parse_position(raw) == expected


@pytest.mark.parametrize("page,year", [("list_1990.html", 1990), ("list_2010.html", 2010), ("list_2024.html", 2024)])
def test_rider_lists_all_layouts(page, year):
    rows = wp.parse_rider_list(fx(page), f"tour-de-france_{year}")
    assert len(rows) >= 4
    assert any(r["rank"] == 1 for r in rows)
    assert any(r["status"] in ("DNF", "DNS") and r["left_on_stage"] for r in rows)
    assert all(r["rider_name"] and "‡" not in r["rider_name"] for r in rows)


def test_rider_list_details():
    rows = {r["rider_name"]: r for r in wp.parse_rider_list(fx("list_1990.html"), "t")}
    assert rows["Greg LeMond"]["birthdate_wp"] == "1961-06-26"
    assert rows["Robert Millar"]["left_on_stage"] == "15"
    assert rows["Some Nobody"]["wiki_title"] is None          # red link -> no article
    rows24 = {r["rider_name"]: r for r in wp.parse_rider_list(fx("list_2024.html"), "t")}
    assert rows24["Thomas Pidcock"]["wiki_title"] == "Thomas Pidcock"
    assert rows24["Matteo Jorgenson"]["bib_number"] == 3


def test_stage_tables():
    st = wp.parse_stage_table(fx("tour_1990.html"), "tour-de-france_1990", 1990)
    assert [s["stage_label"] for s in st] == ["0", "2", "3", "21"]     # rest day + total skipped
    assert st[0]["distance_km"] == 6.3 and str(st[0]["date"]) == "1990-06-30"
    assert st[2]["departure"] == "Poitiers" and st[2]["arrival"] == "Nantes"
    st26 = wp.parse_stage_table(fx("tour_2026.html"), "tour-de-france_2026", 2026)
    assert [s["stage_type_raw"] for s in st26] == ["Team time trial", "Mountain stage", "Flat stage"]
    assert [tidytuesday._stage_type(s["stage_type_raw"]) for s in st26] == ["team_time_trial", "mountain", "flat"]


def test_infobox_dates():
    assert [str(d) for d in wp.parse_infobox_dates(fx("tour_1990.html"), 1990)] == ["1990-06-30", "1990-07-22"]
    assert [str(d) for d in wp.parse_infobox_dates(fx("ctx_2024_dauphine.html"), 2024)] == ["2024-06-02", "2024-06-09"]


def test_final_gc_picks_the_final_table():
    gc = wp.parse_final_gc(fx("ctx_2024_dauphine.html"), "dauphine_2024")
    assert [r["rider_name"] for r in gc] == ["Primož Roglič", "Matteo Jorgenson", "Derek Gee"]
    gc95 = wp.parse_final_gc(fx("ctx_1995_paris_nice.html"), "paris-nice_1995")
    assert gc95[0]["rider_name"] == "Laurent Jalabert" and gc95[0]["nationality"] == "France"


def _tour_tables():
    rows = wp.parse_rider_list(fx("list_2024.html"), "tour-de-france_2024")
    ids = {"Tadej Pogačar": {"canonical": "Tadej Pogačar", "qid": "Q26904312"},
           "Thomas Pidcock": {"canonical": "Tom Pidcock", "qid": "Q21492912"}}
    sl = clean.startlists_table(rows, ids)
    res = clean.results_table(rows, ids, {"tour-de-france_2024": "full"})
    return rows, ids, sl, res


def test_results_and_labels():
    rows, ids, sl, res = _tour_tables()
    part = clean.participation_table(sl, res).set_index("rider_name")
    assert part.loc["Tadej Pogačar", "rider_id"] == "Q26904312"
    assert part.loc["Tadej Pogačar", "is_winner"] and part["is_winner"].sum() == 1
    assert part.loc["Jonas Vingegaard", "gc_gap_s"] == 377.0
    assert not part.loc["Thomas Pidcock", "finished"]
    assert part.loc["Thomas Pidcock", "left_on_stage"] == "14"
    assert sl.set_index("rider_name").loc["Tadej Pogačar", "is_team_leader_bib"]


def test_unlinked_name_joins_linked_rider():
    ids = {"Chris Harper (cyclist)": {"canonical": "Chris Harper (cyclist)", "qid": "Q1"}}
    df = clean._add_ids(pd.DataFrame([{"wiki_title": None, "rider_name": "Chris Harper"}]), ids)
    assert df.loc[0, "rider_id"] == "Q1"


def test_upcoming_tour_has_no_labels():
    rows, ids, sl, res = _tour_tables()
    part = clean.participation_table(sl, res.iloc[0:0], upcoming=2024)
    assert not part["gc_available"].any() and part["is_winner"].isna().all()


def test_wikidata_parsing():
    claims = {"P569": [{"rank": "normal", "mainsnak": {"datavalue": {"value": {"time": "+1998-09-21T00:00:00Z", "precision": 11}}}}],
              "P2048": [{"rank": "normal", "mainsnak": {"datavalue": {"value": {"amount": "+176", "unit": "http://www.wikidata.org/entity/Q174728"}}}}]}
    assert wp._wd_date(claims["P569"]) == "1998-09-21"
    assert wp._wd_quantity(claims["P2048"], {"Q174728": 0.01}) == 1.76
    assert wp._wd_quantity(None, {}) is None


def test_dictionary_documents_every_column():
    from tof_pipeline import dictionary
    documented = {}
    for r in dictionary.D:
        documented.setdefault(r[0], set()).add(r[1])
    rows, ids, sl, res = _tour_tables()
    stages = clean.stages_table(wp.parse_stage_table(fx("tour_2026.html"), "tour-de-france_2026", 2026))
    races = clean.races_table([{"race_id": "tour-de-france_2024", "race_slug": "tour-de-france", "year": 2024,
                                "page_title": "x", "start_date": None, "end_date": None,
                                "results_coverage": "full", "n_stages": 21, "total_km": 3000.0}])
    riders = clean.riders_table(sl, res, ids, {"Q26904312": {"birthdate_wd": "1998-09-21", "height_m": 1.76,
                                                             "weight_kg": 66}}, rows)
    tt_frames = {
        "tdf_winners": pd.DataFrame([{c: None for c in [
            "edition", "start_date", "winner_name", "winner_team", "distance", "time_overall", "time_margin",
            "stage_wins", "stages_led", "height", "weight", "age", "born", "nationality"]}]),
        "tdf_stages": pd.DataFrame([{c: None for c in [
            "Stage", "Date", "Distance", "Origin", "Destination", "Type", "Winner", "Winner_Country"]}]),
        "stage_data": pd.DataFrame([{"edition": 1, "year": 1903, "stage_results_id": "stage-1", "rank": "1",
                                     "rider": "A", "age": 30, "team": None, "points": 1, "bib_number": 1}]),
    }
    produced = {"races": races, "stages": stages, "startlists": sl, "results": res,
                "tour_participation": clean.participation_table(sl, res), "riders": riders,
                **tidytuesday.clean(tt_frames)}
    produced["rider_crosswalk"] = clean.crosswalk_table(riders, produced)
    from tof_pipeline import weather
    produced["stage_weather"] = weather.stage_weather_table([], {}, {}, None)
    produced["stage_wins"] = clean.stage_wins_table(
        wp.parse_stage_table(fx("ctx_2024_dauphine_stages.html"), "dauphine_2024", 2024), {})
    produced["uci_rankings_official"] = clean.uci_rankings_table(
        wp.parse_uci_ranking(fx("uci_2012.html"), 2012), {})
    produced["race_points"] = points.race_points_table(res, races, produced["stage_wins"])
    produced["tour_form_points"] = points.tour_form_table(produced["race_points"], races, sl)
    from world import feature_world
    from tof_pipeline import features
    produced["tour_features"] = features.build_features(features._prepare(feature_world()))
    produced["grand_tour_features"] = produced["tour_features"]       # same columns, more races
    for table, df in produced.items():
        missing = set(df.columns) - documented.get(table, set())
        assert not missing, f"{table}: undocumented columns {missing}"
    extra = {t for t in documented} - set(produced)
    assert not extra, f"dictionary documents tables the pipeline no longer writes: {extra}"


@pytest.mark.skipif(not os.environ.get("TOF_LIVE"), reason="set TOF_LIVE=1 to call the Wikipedia API")
def test_live_wikipedia(tmp_path):
    wc = wp.WikiCollector(tmp_path)
    rows = wp.parse_rider_list(wc.page_html("List of teams and cyclists in the 2024 Tour de France"), "t")
    assert len(rows) > 170 and sum(r["rank"] == 1 for r in rows) == 1
    st = wp.parse_stage_table(wc.page_html("2024 Tour de France"), "t", 2024)
    assert len(st) == 21
    ids = wc.resolve_titles(["Tadej Pogačar"])
    assert ids["Tadej Pogačar"]["qid"] == "Q26904312"
    people = wc.wikidata_people(["Q26904312"])
    assert people["Q26904312"]["birthdate_wd"] == "1998-09-21"


def test_weather_parsers():
    from tof_pipeline import weather
    n = weather.parse_power_climatology(fx("power_climatology.json"), 7)
    assert n["clim_t_mean_c"] == 18.17 and n["clim_t_max_c"] == 30.96
    assert n["clim_wind_mean_kmh"] == round(2.3 * 3.6, 1) and n["clim_wind_dir_deg"] == 298.0
    assert "2001" in n["clim_period"]
    a = weather.parse_open_meteo_day(fx("open_meteo_archive.json"))
    assert a == {"act_t_mean_c": 15.3, "act_t_max_c": 20.2, "act_precip_mm": 0.3,
                 "act_wind_max_kmh": 8.7, "act_wind_dir_deg": 200}


def test_geocode_prefers_tour_countries():
    import json
    from tof_pipeline import weather
    ans = {"results": [
        {"name": "Paris", "country_code": "US", "latitude": 33.66, "longitude": -95.55, "population": 25000},
        {"name": "Paris", "country_code": "FR", "latitude": 48.85, "longitude": 2.35, "population": 2138551}]}
    assert weather.pick_geocode(json.dumps(ans)) == (48.85, 2.35)
    assert weather.pick_geocode(json.dumps({"results": [ans["results"][0]]})) is None
    assert weather.pick_geocode("{}") is None


def test_stage_finish_towns():
    st = wp.parse_stage_table(fx("tour_1990.html"), "tour-de-france_1990", 1990)
    by = {s["stage_label"]: s for s in st}
    assert (by["3"]["departure_title"], by["3"]["arrival_title"]) == ("Poitiers", "Nantes")
    assert by["21"]["arrival_title"] is None        # 'Paris' not linked: geocoded by name later


def test_stage_weather_table_uses_wikidata_then_geocoding():
    import datetime as dt
    from tof_pipeline import weather

    class FakeWx:
        def geocode(self, name):
            return (48.85, 2.35) if name == "Paris" else None

        def normals(self, lat, lon, month):
            return {"clim_t_max_c": 25.0}

        def actual(self, lat, lon, date):
            return {"act_t_max_c": 27.0}

    stages = [
        {"race_id": "tour-de-france_1990", "year": 1990, "stage_label": "3", "date": dt.date(1990, 7, 2),
         "arrival": "Nantes", "arrival_title": "Nantes"},
        {"race_id": "tour-de-france_1990", "year": 1990, "stage_label": "21", "date": dt.date(1990, 7, 22),
         "arrival": "Paris (Champs-Élysées)", "arrival_title": None},
    ]
    df = weather.stage_weather_table(stages, {"Nantes": {"qid": "Q12191"}}, {"Q12191": (47.2, -1.55)}, FakeWx())
    assert list(df["coord_source"]) == ["wikidata", "geocoded"]
    assert list(df["finish_town"]) == ["Nantes", "Paris"]
    assert df["clim_t_max_c"].tolist() == [25.0, 25.0] and df["act_t_max_c"].tolist() == [27.0, 27.0]


# --- classics, stage wins and UCI-style points ---------------------------------
@pytest.mark.parametrize("page,winner,n", [
    ("one_2023_msr.html", "Mathieu van der Poel", 3),       # caption 'Result (1–10)'
    ("one_2010_flanders.html", "Fabian Cancellara", 3),     # unlabelled rank column, 'General standings'
    ("one_2000_san_sebastian.html", "Erik Dekker", 2),      # 'General classification' heading
    ("one_2015_amstel.html", "Michał Kwiatkowski", 2),      # UCI ranking table on the same page is skipped
    ("one_2006_msr.html", "Filippo Pozzato", 2),            # heading is the date and course
])
def test_one_day_results(page, winner, n):
    rows = wp.parse_one_day_result(fx(page), "x_2000")
    assert len(rows) == n and rows[0]["rank"] == 1 and rows[0]["rider_name"] == winner
    assert rows[0]["wiki_title"] == winner


def test_classic_date_is_single_day():
    assert wp.parse_infobox_dates(fx("one_2023_msr.html"), 2023)[0].isoformat() == "2023-03-18"


def test_week_race_stage_winner_column():
    st = wp.parse_stage_table(fx("ctx_2024_dauphine_stages.html"), "dauphine_2024", 2024)
    assert [s["stage_winner"] for s in st] == ["Mads Pedersen", "Magnus Cort"]
    assert st[0]["stage_winner_title"] == "Mads Pedersen (cyclist)"


@pytest.mark.parametrize("page,year,first,points", [
    ("uci_2005.html", 2005, "Danilo Di Luca", 229.0),      # unlabelled rank column, team table skipped
    ("uci_2012.html", 2012, "Joaquim Rodríguez", 692.0),   # race table and team table skipped
])
def test_official_uci_ranking(page, year, first, points):
    rows = wp.parse_uci_ranking(fx(page), year)
    assert rows[0]["rider_name"] == first and rows[0]["points"] == points and rows[0]["rank"] == 1
    assert all(r["year"] == year for r in rows)


def test_uci_ranking_pages():
    assert config.uci_ranking_page(2005) == "2005 UCI ProTour"
    assert config.uci_ranking_page(2010) == "2010 UCI World Ranking"
    assert config.uci_ranking_page(2018) == "2018 UCI World Tour"
    assert config.uci_ranking_page(2019) is None


def _points_world():
    races = clean.races_table([
        {"race_id": "tour-de-france_2024", "race_slug": "tour-de-france", "year": 2024, "page_title": "x",
         "start_date": "2024-06-29", "end_date": "2024-07-21", "results_coverage": "full"},
        {"race_id": "dauphine_2024", "race_slug": "dauphine", "year": 2024, "page_title": "x",
         "start_date": "2024-06-02", "end_date": "2024-06-09", "results_coverage": "top10"},
        {"race_id": "milan-san-remo_2024", "race_slug": "milan-san-remo", "year": 2024, "page_title": "x",
         "start_date": "2024-03-16", "end_date": "2024-03-16", "results_coverage": "top10"},
        {"race_id": "milan-san-remo_2023", "race_slug": "milan-san-remo", "year": 2023, "page_title": "x",
         "start_date": "2023-03-18", "end_date": "2023-03-18", "results_coverage": "top10"},
    ])
    res = pd.DataFrame([
        {"race_id": "dauphine_2024", "race_slug": "dauphine", "year": 2024, "rank": 1, "rider_id": "A", "rider_name": "A"},
        {"race_id": "dauphine_2024", "race_slug": "dauphine", "year": 2024, "rank": 11, "rider_id": "B", "rider_name": "B"},
        {"race_id": "milan-san-remo_2024", "race_slug": "milan-san-remo", "year": 2024, "rank": 2, "rider_id": "B", "rider_name": "B"},
        {"race_id": "milan-san-remo_2023", "race_slug": "milan-san-remo", "year": 2023, "rank": 1, "rider_id": "C", "rider_name": "C"},
        {"race_id": "tour-de-france_2024", "race_slug": "tour-de-france", "year": 2024, "rank": 1, "rider_id": "A", "rider_name": "A"},
    ])
    sw = pd.DataFrame([
        {"stage_id": "dauphine_2024_stage-3", "race_id": "dauphine_2024", "race_slug": "dauphine", "year": 2024,
         "date": "2024-06-04", "stage_label": "3", "stage_type": "flat", "rider_id": "B", "rider_name": "B"},
        {"stage_id": "tour-de-france_2024_stage-1", "race_id": "tour-de-france_2024", "race_slug": "tour-de-france",
         "year": 2024, "date": "2024-06-29", "stage_label": "1", "stage_type": "hilly", "rider_id": "C", "rider_name": "C"},
    ])
    sl = pd.DataFrame([{"race_id": "tour-de-france_2024", "year": 2024, "rider_id": r} for r in "ABCD"])
    return races, res, sw, sl


def test_race_points_scale():
    races, res, sw, sl = _points_world()
    rp = points.race_points_table(res, races, sw)
    got = {(r.race_id, r.rider_id, r.source): r.points for r in rp.itertuples()}
    assert got[("dauphine_2024", "A", "result")] == config.POINTS_TOP10["week-race"][0]
    assert got[("milan-san-remo_2024", "B", "result")] == config.POINTS_TOP10["monument"][1]
    assert got[("dauphine_2024", "B", "stage_win")] == config.STAGE_WIN_POINTS["week-race"]
    assert ("dauphine_2024", "B", "result") not in got          # 11th scores nothing


def test_tour_form_points_use_only_races_before_the_start():
    races, res, sw, sl = _points_world()
    form = points.tour_form_table(points.race_points_table(res, races, sw), races, sl).set_index("rider_id")
    assert form.loc["A", "points_12m"] == 500          # Dauphiné win; the 2024 Tour itself is excluded
    assert form.loc["B", "points_12m"] == 640 + 60     # San Remo 2nd + a Dauphiné stage
    assert form.loc["B", "points_one_day_12m"] == 640 and form.loc["B", "points_stage_wins_12m"] == 60
    assert form.loc["C", "points_12m"] == 0            # 2023 San Remo is > 365 days old; Tour stage is after
    assert form.loc["D", "points_12m"] == 0 and pd.isna(form.loc["D", "points_rank_12m"])
    assert form.loc["B", "points_rank_in_field"] == 1 and form.loc["A", "points_rank_in_field"] == 2


def test_compare_with_official():
    rp = pd.DataFrame({"year": [2012] * 3, "rider_id": ["A", "B", "C"], "points": [300.0, 200.0, 100.0]})
    off = pd.DataFrame({"year": [2012] * 3, "rank": [1, 2, 3], "rider_id": ["A", "B", "C"],
                        "points": [692.0, 601.0, 410.0]})
    cmp = points.compare_with_official(rp, off)
    assert cmp.loc[0, "spearman"] == 1.0 and cmp.loc[0, "top10_overlap"] == 3


def test_redirected_page_does_not_count_for_the_year(tmp_path):
    c = wp.WikiCollector(tmp_path, offline=True)
    c.page = lambda t: ({"2020 Tour de Suisse": "Tour de Suisse"}.get(t, t), "<p>x</p>")
    assert c.first_page(["2020 Tour de Suisse"], year=2020) == (None, None)
    assert c.first_page(["2021 Tour de Suisse"], year=2021)[0] == "2021 Tour de Suisse"


def _gc(*riders):
    return [{"wiki_title": t, "rider_name": t, "rank": k, "time_text": tm} for k, (t, tm) in enumerate(riders, 1)]


def _list(*riders):
    return [{"wiki_title": t, "rider_name": t, "rank": k, "status": "finished", "left_on_stage": None,
             "time_text": None} for k, t in enumerate(riders, 1)]


def test_official_gc_reassigns_a_stripped_title():
    rows = wp.apply_official_gc(_list("Contador", "Schleck", "Menchov", "Sanchez", "Gesink", "Other"),
                                _gc(("Schleck", "91h"), ("Sanchez", "+ 3' 01\""), ("Gesink", "+ 5'")))
    got = {r["rider_name"]: (r["rank"], r["status"]) for r in rows}
    assert got["Contador"] == (None, "DSQ") and got["Menchov"] == (None, "DSQ")
    assert got["Schleck"] == (1, "finished") and got["Sanchez"] == (2, "finished")
    assert got["Gesink"] == (3, "finished")
    assert got["Other"] == (4, "finished")                    # moves up behind the official top
    assert rows[1]["time_text"] == "91h"                      # list had no time column


def test_official_gc_keeps_annulled_title_and_matches_spelling_variants():
    # Armstrong years: no official rank 1, so nothing is re-ranked, only times filled
    gc = [{"wiki_title": "Jan Ullrich", "rider_name": "Jan Ullrich", "rank": 2, "time_text": "+ 6' 02\""}]
    rows = wp.apply_official_gc(_list("Lance Armstrong", "Jan Ullrich"), gc)
    assert [(r["rank"], r["status"]) for r in rows] == [(1, "finished"), (2, "finished")]
    assert rows[1]["time_text"] == "+ 6' 02\""
    # 'Tony' on the list, 'Toni' in the race page: matched by surname, not disqualified
    rows = wp.apply_official_gc(_list("Miguel Indurain", "Tony Rominger"),
                                _gc(("Miguel Indurain", "95h"), ("Toni Rominger", "+ 4' 59\"")))
    assert [(r["rank"], r["status"]) for r in rows] == [(1, "finished"), (2, "finished")]


# --- relational database ---------------------------------------------------------
def test_schema_matches_dictionary():
    import sqlite3
    from tof_pipeline import dictionary
    con = sqlite3.connect(":memory:")
    con.executescript((Path(__file__).parent.parent / "db" / "schema.sql").read_text(encoding="utf-8"))
    documented = {}
    for r in dictionary.D:
        if r[0] not in dictionary.DERIVED_TABLES:   # built by tour_features.py, not in schema.sql
            documented.setdefault(r[0], set()).add(r[1])
    tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
    assert set(tables) == set(documented)
    for t in tables:
        cols = {r[1] for r in con.execute(f"PRAGMA table_info({t})")}
        assert cols == documented[t], f"{t}: schema and dictionary differ: {cols ^ documented[t]}"
    assert set(dictionary.DB_KEYS) == set(tables)


def _mini_db_tables():
    rows, ids, sl, res = _tour_tables()
    races = clean.races_table([{"race_id": "tour-de-france_2024", "race_slug": "tour-de-france", "year": 2024,
                                "page_title": "2024 Tour de France", "start_date": "2024-06-29",
                                "end_date": "2024-07-21", "results_coverage": "full", "n_stages": 21,
                                "total_km": 3492.0}])
    riders = clean.riders_table(sl, res, ids, {"Q26904312": {"birthdate_wd": "1998-09-21", "height_m": 1.76,
                                                             "weight_kg": 66}}, rows)
    part = clean.participation_table(sl, res)
    rp = points.race_points_table(res, races, None)
    return {"races": races, "riders": riders, "startlists": sl, "results": res, "tour_participation": part,
            "race_points": rp, "tour_form_points": points.tour_form_table(rp, races, sl)}


def _write(tables, d):
    d.mkdir(exist_ok=True)
    for name, df in tables.items():
        df.to_csv(d / f"{name}.csv", index=False)


def test_build_db_loads_and_queries(tmp_path):
    import sqlite3
    import build_db
    _write(_mini_db_tables(), tmp_path / "clean")
    counts = build_db.build(tmp_path / "clean", tmp_path / "tof.db")
    assert counts["tour_participation"] == counts["startlists"] > 0
    con = sqlite3.connect(tmp_path / "tof.db")
    win = con.execute("SELECT rider_name, age_at_start FROM v_tour_starters WHERE is_winner = 1").fetchall()
    assert win == [("Tadej Pogačar", 25.77)]
    assert con.execute("PRAGMA foreign_key_check").fetchall() == []


def test_build_db_rejects_broken_keys_and_rules(tmp_path):
    import build_db
    t = _mini_db_tables()
    orphan = t["results"].iloc[[0]].assign(rider_id="Q0")          # a rider that does not exist
    t["results"] = pd.concat([t["results"], orphan])
    _write(t, tmp_path / "a")
    with pytest.raises(build_db.BuildError, match="results -> riders"):
        build_db.build(tmp_path / "a", tmp_path / "a.db")
    assert not (tmp_path / "a.db").exists()                       # nothing half-written
    t = _mini_db_tables()
    t["results"].loc[0, "status"] = "crashed"                     # not an allowed status
    _write(t, tmp_path / "b")
    with pytest.raises(build_db.BuildError, match="CHECK constraint"):
        build_db.build(tmp_path / "b", tmp_path / "b.db")


def test_stage_wins_skip_cancelled_stages_and_teams():
    base = {"race_id": "giro-d-italia_2013", "year": 2013, "date": None, "stage_winner_title": None}
    rows = [dict(base, stage_label="1", stage_type_raw="Flat stage", stage_winner="Fabian Cancellara"),
            dict(base, stage_label="19", stage_type_raw="Mountain stage", stage_winner="Stage cancelled"),
            dict(base, stage_label="3", stage_type_raw=None, stage_winner="BMC Racing Team"),
            dict(base, stage_label="5", stage_type_raw="Hilly stage", stage_winner="—")]
    sw = clean.stage_wins_table(rows, {})
    assert sw["rider_name"].tolist() == ["Fabian Cancellara"]
