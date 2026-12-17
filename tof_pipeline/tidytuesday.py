"""TidyTuesday Tour de France dataset (2020-04-07 release).

Static CSVs on GitHub covering 1903-2019, compiled from Wikipedia and
letour.fr by Alastair Rushworth's `tdf` R package. Used here as:
  * tt_winners        - every winner with height / weight / age (1903-2019)
  * tt_stages         - stage route list with type and distance (1903-2017)
  * tt_stage_results  - per-rider stage placings (1903-2019)
It does NOT contain final GC positions for non-winners, which is why PCS
is the main source. Its time columns are badly formatted upstream, so they
are dropped.
"""
from __future__ import annotations

import io
import logging
import re
from pathlib import Path

import pandas as pd

from . import config
from .fetch import CachedFetcher
from .names import name_key

log = logging.getLogger(__name__)


def download(raw_dir: Path, offline: bool = False, refresh: bool = False) -> dict[str, pd.DataFrame]:
    fetcher = CachedFetcher(Path(raw_dir) / "tidytuesday", delay_s=0.2,
                            offline=offline, refresh=refresh)
    frames = {}
    for fname in config.TIDYTUESDAY_FILES:
        text = fetcher.get(config.TIDYTUESDAY_BASE + fname, fname.removesuffix(".csv"), ".csv")
        frames[fname.removesuffix(".csv")] = pd.read_csv(io.StringIO(text), low_memory=False)
    return frames


def _stage_type(raw) -> str | None:
    """Collapse the ~18 spellings in the source into 6 categories."""
    if not isinstance(raw, str):
        return None
    t = raw.lower()
    if "team time trial" in t:
        return "team_time_trial"
    if "time trial" in t:
        return "individual_time_trial"
    if "medium mountain" in t or "hilly" in t:
        return "hilly"
    if "mountain" in t:
        return "mountain"
    if "flat" in t or "plain" in t:
        return "flat"
    return "other"


def _stage_label(raw) -> str:
    s = str(raw).replace("stage-", "")
    return "0" if s.upper() == "P" else s


def clean(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    w = frames["tdf_winners"].copy()
    w["start_date"] = pd.to_datetime(w["start_date"], errors="coerce")
    winners = pd.DataFrame({
        "year": w["start_date"].dt.year,
        "edition": w["edition"],
        "start_date": w["start_date"].dt.date,
        "winner_name": w["winner_name"],
        "name_key": w["winner_name"].map(name_key),
        "winner_team": w["winner_team"],
        "race_distance_km": w["distance"],
        "winning_time_h": w["time_overall"],
        "winning_margin_h": w["time_margin"],
        "stage_wins": w["stage_wins"],
        "stages_led": w["stages_led"],
        "height_m": w["height"],
        "weight_kg": w["weight"],
        "age": w["age"],
        "born": w["born"],
        "nationality": w["nationality"].astype("string").str.strip(),
    })

    st = frames["tdf_stages"].copy()
    st["Date"] = pd.to_datetime(st["Date"], errors="coerce")
    stages = pd.DataFrame({
        "year": st["Date"].dt.year,
        "stage_label": st["Stage"].map(_stage_label),
        "date": st["Date"].dt.date,
        "distance_km": st["Distance"],
        "origin": st["Origin"],
        "destination": st["Destination"],
        "stage_type_raw": st["Type"],
        "stage_type": st["Type"].map(_stage_type),
        "stage_winner": st["Winner"],
        "stage_winner_country": st["Winner_Country"],
    }).sort_values(["year", "date", "stage_label"])

    sd = frames["stage_data"]
    rank_raw = sd["rank"].astype("string").str.strip()
    is_num = rank_raw.str.fullmatch(r"\d+").fillna(False)
    results = pd.DataFrame({
        "year": sd["year"],
        "edition": sd["edition"],
        "stage_label": sd["stage_results_id"].map(_stage_label),
        "rank": pd.to_numeric(rank_raw.where(is_num), errors="coerce").astype("Int64"),
        "status": rank_raw.where(~is_num, "finished"),
        "rider_name": sd["rider"],
        "name_key": sd["rider"].map(name_key),
        "age": sd["age"].astype("Int64"),
        "team": sd["team"],
        "points": sd["points"],
        "bib_number": sd["bib_number"].astype("Int64"),
    })
    return {"tt_winners": winners, "tt_stages": stages, "tt_stage_results": results}
