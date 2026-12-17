"""Weather for every Tour stage finish.

Two kinds of weather, kept apart because only one is known before the race:

* Climate normals (pre-race): what the weather is usually like at the finish
  town in that calendar month, from NASA POWER's monthly climatology
  (MERRA-2 reanalysis averaged over a fixed recent period). One request per
  finish location.
* Actual weather on the stage day (post-race): Open-Meteo's ERA5 archive.
  Use it to describe past races, never as a feature for the same race.

Finish coordinates come from Wikidata (coordinate location of the finish
town's article); towns without one are looked up with Open-Meteo geocoding.
"""
from __future__ import annotations

import json
import logging
import math
from urllib.parse import urlencode

import pandas as pd

from . import config
from .fetch import CachedFetcher, FetchError

log = logging.getLogger(__name__)

MONTH_KEYS = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
POWER_PARAMS = ["T2M", "T2M_MAX_AVG", "PRECTOTCORR", "WS10M", "WS10M_MAX_AVG", "WD10M"]
OM_DAILY = ["temperature_2m_mean", "temperature_2m_max", "precipitation_sum",
            "wind_speed_10m_max", "wind_direction_10m_dominant"]


# -- parsers (pure functions, tested offline) ---------------------------------
def parse_power_climatology(text: str, month: int) -> dict:
    """NASA POWER climatology JSON -> normals for one month (1-12)."""
    data = json.loads(text)
    p = data["properties"]["parameter"]
    fill = data.get("header", {}).get("fill_value", -999.0)
    key = MONTH_KEYS[month - 1]

    def val(name):
        v = p.get(name, {}).get(key)
        return None if v is None or v == fill else float(v)

    ms_to_kmh = lambda v: None if v is None else round(v * 3.6, 1)  # noqa: E731
    return {
        "clim_t_mean_c": val("T2M"),
        "clim_t_max_c": val("T2M_MAX_AVG"),
        "clim_precip_mm_day": val("PRECTOTCORR"),
        "clim_wind_mean_kmh": ms_to_kmh(val("WS10M")),
        "clim_wind_max_kmh": ms_to_kmh(val("WS10M_MAX_AVG")),
        "clim_wind_dir_deg": val("WD10M"),
        "clim_period": data.get("header", {}).get("range"),
    }


def parse_open_meteo_day(text: str) -> dict:
    d = json.loads(text).get("daily") or {}

    def first(name):
        v = d.get(name) or [None]
        return v[0]

    return {
        "act_t_mean_c": first("temperature_2m_mean"),
        "act_t_max_c": first("temperature_2m_max"),
        "act_precip_mm": first("precipitation_sum"),
        "act_wind_max_kmh": first("wind_speed_10m_max"),
        "act_wind_dir_deg": first("wind_direction_10m_dominant"),
    }


def pick_geocode(text: str) -> tuple[float, float] | None:
    """Best match from an Open-Meteo geocoding answer, preferring Tour countries
    (France first) over namesakes elsewhere."""
    results = json.loads(text).get("results") or []
    if not results:
        return None
    order = {c: i for i, c in enumerate(config.TOUR_COUNTRIES)}
    best = min(results, key=lambda r: (order.get(r.get("country_code"), 99),
                                       -(r.get("population") or 0)))
    if best.get("country_code") not in order:
        return None
    return float(best["latitude"]), float(best["longitude"])


def wind_component(direction_deg: float | None, heading_deg: float | None) -> float | None:
    """Helper for feature engineering: +1 = pure tailwind, -1 = pure headwind."""
    if direction_deg is None or heading_deg is None:
        return None
    # meteorological direction = where the wind comes FROM
    return round(-math.cos(math.radians(direction_deg - heading_deg)), 3)


# -- collector ------------------------------------------------------------------
class WeatherCollector:
    def __init__(self, raw_dir, offline=False, refresh=False):
        self.power = CachedFetcher(raw_dir / "nasa_power", delay_s=0.5, offline=offline, refresh=refresh)
        self.om = CachedFetcher(raw_dir / "open_meteo", delay_s=0.3, offline=offline, refresh=refresh)

    def geocode(self, name: str) -> tuple[float, float] | None:
        q = {"name": name, "count": 10, "language": "en", "format": "json"}
        try:
            text = self.om.get(f"{config.OPEN_METEO_GEOCODING}?{urlencode(q)}", f"geocode_{name}", ".json")
        except FetchError as exc:
            log.warning("geocoding %r failed: %s", name, exc)
            return None
        return pick_geocode(text)

    def normals(self, lat: float, lon: float, month: int) -> dict:
        lat, lon = round(lat, 2), round(lon, 2)
        q = {"parameters": ",".join(POWER_PARAMS), "community": "RE",
             "latitude": lat, "longitude": lon, "format": "JSON"}
        try:
            text = self.power.get(f"{config.NASA_POWER_CLIMATOLOGY}?{urlencode(q)}",
                                  f"clim_{lat}_{lon}", ".json")
            return parse_power_climatology(text, month)
        except (FetchError, KeyError, ValueError) as exc:
            log.warning("climate normals for %s,%s failed: %s", lat, lon, exc)
            return {}

    def actual(self, lat: float, lon: float, date) -> dict:
        lat, lon = round(lat, 3), round(lon, 3)
        q = {"latitude": lat, "longitude": lon, "start_date": str(date), "end_date": str(date),
             "daily": ",".join(OM_DAILY), "timezone": "Europe/Paris"}
        try:
            text = self.om.get(f"{config.OPEN_METEO_ARCHIVE}?{urlencode(q)}",
                               f"archive_{date}_{lat}_{lon}", ".json")
            return parse_open_meteo_day(text)
        except (FetchError, KeyError, ValueError) as exc:
            log.warning("actual weather %s %s,%s failed: %s", date, lat, lon, exc)
            return {}


def stage_weather_table(stages: list[dict], place_ids: dict[str, dict],
                        coords: dict[str, tuple[float, float]], wx: WeatherCollector,
                        with_actual: bool = True) -> pd.DataFrame:
    rows = []
    for st in stages:
        town = (st.get("arrival") or "").split("(")[0].strip() or None
        latlon, source = None, None
        qid = (place_ids.get(st.get("arrival_title")) or {}).get("qid") if st.get("arrival_title") else None
        if qid and qid in coords:
            latlon, source = coords[qid], "wikidata"
        elif town:
            latlon = wx.geocode(town)
            source = "geocoded" if latlon else None
        row = {"stage_id": f"{st['race_id']}_stage-{st['stage_label']}", "race_id": st["race_id"],
               "year": st["year"], "date": st.get("date"), "finish_town": town,
               "finish_wiki_title": st.get("arrival_title"),
               "latitude": latlon[0] if latlon else None, "longitude": latlon[1] if latlon else None,
               "coord_source": source}
        if latlon and st.get("date"):
            row.update(wx.normals(latlon[0], latlon[1], st["date"].month))
            if with_actual and st["date"] <= pd.Timestamp.today().date():
                row.update(wx.actual(latlon[0], latlon[1], st["date"]))
        rows.append(row)
    cols = ["stage_id", "race_id", "year", "date", "finish_town", "finish_wiki_title", "latitude",
            "longitude", "coord_source", "clim_t_mean_c", "clim_t_max_c", "clim_precip_mm_day",
            "clim_wind_mean_kmh", "clim_wind_max_kmh", "clim_wind_dir_deg", "clim_period",
            "act_t_mean_c", "act_t_max_c", "act_precip_mm", "act_wind_max_kmh", "act_wind_dir_deg"]
    df = pd.DataFrame(rows)
    for c in cols:
        if c not in df:
            df[c] = None
    return df[cols].drop_duplicates("stage_id").reset_index(drop=True)
