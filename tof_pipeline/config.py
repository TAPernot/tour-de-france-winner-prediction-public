"""Central settings for the data collection pipeline.

Every value here can be overridden from the command line (see collect_data.py),
so this file only holds the defaults and the fixed lists of sources.
"""
from __future__ import annotations

import datetime as _dt
import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"          # untouched API answers / downloads
CLEAN_DIR = DATA_DIR / "clean"      # tidy, keyed CSV tables described in data_dictionary.md

# --- Years ---------------------------------------------------------------
DEFAULT_START_YEAR = 1990
_today = _dt.date.today()
# The Tour finishes in late July; before August the current year is not complete.
DEFAULT_END_YEAR = _today.year if _today.month >= 8 else _today.year - 1

# Tours whose winner was later stripped (Armstrong). Flagged, not removed.
ANNULLED_WIN_YEARS = set(range(1999, 2006))

# --- Wikipedia / Wikidata --------------------------------------------------
WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"
WIKIDATA_API = "https://www.wikidata.org/w/api.php"

# Wikimedia asks API users to send a User-Agent saying who they are and how to
# reach them: https://meta.wikimedia.org/wiki/User-Agent_policy
# Put your email or a project URL in a file named `contact.txt` next to
# collect_data.py (it is git-ignored, so it never ends up in the repository),
# or set the TOF_CONTACT environment variable.
def _contact() -> str:
    env = os.environ.get("TOF_CONTACT", "").strip()
    if env:
        return env
    f = PROJECT_DIR / "contact.txt"
    return f.read_text(encoding="utf-8").strip() if f.exists() else ""


CONTACT = _contact()
USER_AGENT = f"tof-winner-prediction/1.0 (personal ML project{'; ' + CONTACT if CONTACT else ''}) python-requests"

REQUEST_DELAY_S = 1.0     # seconds between live requests (cached answers are free)
REQUEST_TIMEOUT_S = 30

TARGET_RACE = "tour-de-france"
TOUR_LIST_PAGE = "List of teams and cyclists in the {y} Tour de France"
TOUR_MAIN_PAGE = "{y} Tour de France"

# Context races: Grand Tours (full results from their rider lists) and the
# week-long stage races riders use to prepare for the Tour (top 10 only).
# Several page names are tried in order; races get renamed over the years.
GRAND_TOURS = {
    "giro-d-italia": {"list": "List of teams and cyclists in the {y} Giro d'Italia",
                      "main": ["{y} Giro d'Italia"]},
    "vuelta-a-espana": {"list": "List of teams and cyclists in the {y} Vuelta a España",
                        "main": ["{y} Vuelta a España"]},
}
WEEK_RACES = {
    "dauphine": ["{y} Critérium du Dauphiné", "{y} Critérium du Dauphiné Libéré",
                 "{y} Tour Auvergne-Rhône-Alpes"],
    "tour-de-suisse": ["{y} Tour de Suisse"],
    "paris-nice": ["{y} Paris–Nice"],
    "tirreno-adriatico": ["{y} Tirreno–Adriatico"],
    "volta-a-catalunya": ["{y} Volta a Catalunya"],
    "itzulia-basque-country": ["{y} Tour of the Basque Country", "{y} Itzulia Basque Country"],
    "tour-de-romandie": ["{y} Tour de Romandie"],
}

# One-day classics (top 10 from each edition's page). Monuments are the five
# biggest one-day races. "(men's race)" comes first for the years when the
# plain title is a disambiguation page between the men's and women's races.
CLASSICS = {
    "milan-san-remo": ("monument", ["{y} Milan–San Remo"]),
    "tour-of-flanders": ("monument", ["{y} Tour of Flanders (men's race)", "{y} Tour of Flanders"]),
    "paris-roubaix": ("monument", ["{y} Paris–Roubaix"]),
    "liege-bastogne-liege": ("monument", ["{y} Liège–Bastogne–Liège"]),
    "il-lombardia": ("monument", ["{y} Il Lombardia", "{y} Giro di Lombardia"]),
    "strade-bianche": ("classic", ["{y} Strade Bianche", "{y} Montepaschi Strade Bianche",
                                   "{y} Monte Paschi Eroica"]),          # first run 2007
    "amstel-gold-race": ("classic", ["{y} Amstel Gold Race"]),
    "fleche-wallonne": ("classic", ["{y} La Flèche Wallonne", "{y} Flèche Wallonne"]),
    "clasica-san-sebastian": ("classic", ["{y} Clásica de San Sebastián", "{y} Clásica San Sebastián"]),
}

# Official season-end UCI individual rankings, as Wikipedia publishes them.
# Only used to check our own points; the series changed name twice and
# Wikipedia has no such table after 2018.
def uci_ranking_page(year: int) -> str | None:
    if 2005 <= year <= 2008:
        return f"{year} UCI ProTour"
    if 2009 <= year <= 2010:
        return f"{year} UCI World Ranking"
    if 2011 <= year <= 2018:
        return f"{year} UCI World Tour"
    return None


# --- UCI-style points ----------------------------------------------------------
# Our own points, one fixed scale for every season so years are comparable.
# The values follow the shape of the UCI WorldTour scale in use since 2023
# (rounded); only what we collect is scored: the top 10 of each race's final
# result and stage wins. Edit freely: everything downstream is recomputed.
RACE_CATEGORY = {
    TARGET_RACE: "tour",
    "giro-d-italia": "grand-tour", "vuelta-a-espana": "grand-tour",
    **{slug: "week-race" for slug in WEEK_RACES},
    **{slug: cat for slug, (cat, _) in CLASSICS.items()},
}
POINTS_TOP10 = {
    "tour":       [1300, 1040, 880, 750, 620, 520, 425, 360, 295, 230],
    "grand-tour": [1100, 885, 750, 615, 510, 430, 350, 295, 240, 185],
    "monument":   [800, 640, 520, 440, 360, 280, 200, 160, 120, 80],
    "classic":    [500, 400, 325, 275, 225, 175, 150, 125, 100, 85],
    "week-race":  [500, 400, 325, 275, 225, 175, 150, 125, 100, 85],
}
STAGE_WIN_POINTS = {"tour": 210, "grand-tour": 180, "week-race": 60}
POINTS_WINDOW_DAYS = 365      # rolling window before each Tour's start

# --- Weather ----------------------------------------------------------------
# Climate normals (known before the race): NASA POWER monthly climatology,
# a fixed 25-year period (2001-2025 at the time of writing), free, no key.
NASA_POWER_CLIMATOLOGY = "https://power.larc.nasa.gov/api/temporal/climatology/point"
# Actual stage-day weather (post-race reference): Open-Meteo ERA5 archive,
# free for non-commercial use, CC BY 4.0. One request per stage.
OPEN_METEO_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
# Fallback for finish towns without coordinates on Wikidata.
OPEN_METEO_GEOCODING = "https://geocoding-api.open-meteo.com/v1/search"
# Countries the Tour has visited, preferred when a town name is ambiguous.
TOUR_COUNTRIES = ["FR", "BE", "ES", "IT", "CH", "DE", "NL", "LU", "GB", "DK", "MC", "AD", "IE", "SI"]

# --- TidyTuesday (static historical CSVs, 1903-2019) ----------------------
TIDYTUESDAY_BASE = (
    "https://raw.githubusercontent.com/rfordatascience/tidytuesday/"
    "master/data/2020/2020-04-07/"
)
TIDYTUESDAY_FILES = ["tdf_winners.csv", "tdf_stages.csv", "stage_data.csv"]
