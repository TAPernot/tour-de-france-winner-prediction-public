"""Turn collected Wikipedia / Wikidata records into tidy, keyed tables.

See data_dictionary.md for every column.
"""
from __future__ import annotations

import re

import pandas as pd

from . import config
from .names import name_key
from .tidytuesday import _stage_type
from .wikipedia import parse_duration


def rider_id_for(qid: str | None, canonical: str | None, name: str | None) -> str | None:
    """Wikidata QID when the rider has an article; otherwise a name-based key."""
    if qid:
        return qid
    if canonical:
        return "wp:" + canonical.replace(" ", "_")
    k = name_key(name)
    return f"name:{k}" if k else None


def _name_to_qid(ids: dict[str, dict]) -> dict[str, str]:
    """name_key -> QID, for names that belong to exactly one linked rider.
    Lets an unlinked mention ("Chris Harper" without a link) join the linked one."""
    seen: dict[str, set] = {}
    for title, info in ids.items():
        if info.get("qid"):
            base = re.sub(r"\s*\(.*\)$", "", info.get("canonical") or title)
            seen.setdefault(name_key(base), set()).add(info["qid"])
    return {k: next(iter(v)) for k, v in seen.items() if len(v) == 1}


def _add_ids(df: pd.DataFrame, ids: dict[str, dict]) -> pd.DataFrame:
    by_name = _name_to_qid(ids)

    def one(row):
        info = ids.get(row["wiki_title"]) if row.get("wiki_title") else None
        if not info or not info.get("qid"):
            q = by_name.get(name_key(row["rider_name"]))
            if q:
                return q
        info = info or {}
        return rider_id_for(info.get("qid"), info.get("canonical"), row["rider_name"])
    df = df.copy()
    df["rider_id"] = df.apply(one, axis=1) if len(df) else pd.Series(dtype=object)
    df["name_key"] = df["rider_name"].map(name_key)
    return df


def _race_parts(df: pd.DataFrame) -> pd.DataFrame:
    df["race_slug"] = df["race_id"].str.rsplit("_", n=1).str[0]
    df["year"] = df["race_id"].str.rsplit("_", n=1).str[1].astype(int)
    return df


def races_table(race_records: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(race_records)
    if df.empty:
        return df
    df["is_target_race"] = df["race_slug"] == config.TARGET_RACE
    df["race_category"] = df["race_slug"].map(config.RACE_CATEGORY)
    for c in ("n_stages", "total_km"):
        if c not in df:
            df[c] = None
    df["n_stages"] = pd.to_numeric(df["n_stages"], errors="coerce").astype("Int64")
    cols = ["race_id", "race_slug", "year", "race_category", "page_title", "start_date", "end_date",
            "is_target_race", "results_coverage", "n_stages", "total_km"]
    return df[[c for c in cols if c in df]].sort_values(["race_slug", "year"]).reset_index(drop=True)


def stages_table(stage_rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(stage_rows)
    if df.empty:
        return df
    df["stage_id"] = df["race_id"] + "_stage-" + df["stage_label"].astype(str)
    df["stage_type"] = df["stage_type_raw"].map(_stage_type)
    cols = ["stage_id", "race_id", "year", "stage_label", "date", "course", "departure",
            "arrival", "distance_km", "stage_type_raw", "stage_type", "stage_winner"]
    return df[cols].drop_duplicates("stage_id").reset_index(drop=True)


# ('cancelled', not 'cancel': Fabian Cancellara won 27 stages)
NOT_A_RIDER = (r"\bcancell?ed\b|\bneutrali[sz]ed\b|\bannulled\b|\bno winner\b|\bdeclared\b"
               r"|\bteam\b|\bracing\b|\bcycling\b")


def stage_wins_table(stage_rows: list[dict], ids: dict[str, dict]) -> pd.DataFrame:
    """One row per stage won by a rider, in every stage race collected
    (Tour, Giro, Vuelta, week races). Team time trials are left out."""
    cols = ["stage_id", "race_id", "race_slug", "year", "date", "stage_label", "stage_type",
            "rider_id", "rider_name"]
    df = pd.DataFrame(stage_rows)
    if df.empty or "stage_winner" not in df:
        return pd.DataFrame(columns=cols)
    df = df[df["stage_winner"].notna()].copy()
    # cancelled / neutralised stages and team wins (team time trials with no type) are not rider wins
    not_rider = df["stage_winner"].str.contains(NOT_A_RIDER, case=False, regex=True) | \
        ~df["stage_winner"].str.contains(r"[A-Za-zÀ-ž]", regex=True)
    df = df[~not_rider]
    df["stage_type"] = df["stage_type_raw"].map(_stage_type)
    df = df[df["stage_type"] != "team_time_trial"]
    if df.empty:
        return pd.DataFrame(columns=cols)
    df["wiki_title"] = df.get("stage_winner_title")
    df["rider_name"] = df["stage_winner"]
    df = _race_parts(_add_ids(df, ids))
    df["stage_id"] = df["race_id"] + "_stage-" + df["stage_label"].astype(str)
    return df[cols].drop_duplicates("stage_id").reset_index(drop=True)


def uci_rankings_table(rows: list[dict], ids: dict[str, dict]) -> pd.DataFrame:
    cols = ["year", "rank", "rider_id", "rider_name", "nationality", "team_name", "points"]
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=cols)
    df = _add_ids(df, ids)
    return df[cols].sort_values(["year", "rank"]).reset_index(drop=True)


def results_table(rows: list[dict], ids: dict[str, dict], coverage: dict[str, str]) -> pd.DataFrame:
    """Final classification of every collected race, one row per rider."""
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = _race_parts(_add_ids(df, ids))
    df["rank"] = pd.to_numeric(df["rank"], errors="coerce").astype("Int64")
    secs = df["time_text"].map(parse_duration)
    plus = df["time_text"].fillna("").str.strip().str.startswith("+")
    winner_total = secs.where(df["rank"] == 1).groupby(df["race_id"]).transform("max")
    gap = secs.where(plus | (df["rank"] != 1))
    # some tables give absolute times for everyone: turn those into gaps
    absolute = (~plus) & gap.notna() & winner_total.notna() & (gap >= winner_total)
    gap = gap.where(~absolute, gap - winner_total)
    df["gap_s"] = gap.where(df["rank"] != 1, 0.0).where(df["rank"].notna())
    df["total_time_s"] = winner_total + df["gap_s"]
    df["results_coverage"] = df["race_id"].map(coverage)
    cols = ["race_id", "race_slug", "year", "rank", "status", "left_on_stage", "rider_id",
            "rider_name", "name_key", "nationality", "team_name", "gap_s", "total_time_s",
            "results_coverage"]
    df = df[cols][df["rider_id"].notna()].drop_duplicates(["race_id", "rider_id"])
    return df.sort_values(["race_slug", "year", "rank"], na_position="last").reset_index(drop=True)


def startlists_table(tour_rows: list[dict], ids: dict[str, dict]) -> pd.DataFrame:
    df = pd.DataFrame(tour_rows)
    if df.empty:
        return df
    df = _race_parts(_add_ids(df, ids))
    df["bib_number"] = pd.to_numeric(df["bib_number"], errors="coerce").astype("Int64")
    df["age"] = pd.to_numeric(df["age"], errors="coerce").astype("Int64")
    df["is_team_leader_bib"] = (df["bib_number"] % 10 == 1).astype("boolean")
    cols = ["race_id", "year", "rider_id", "wiki_title", "rider_name", "name_key", "nationality",
            "team_name", "bib_number", "is_team_leader_bib", "age"]
    return df[cols].drop_duplicates(["race_id", "rider_id"]).reset_index(drop=True)


def participation_table(startlists: pd.DataFrame, results: pd.DataFrame,
                        upcoming: int | None = None) -> pd.DataFrame:
    """The modelling spine and target: one row per rider per Tour."""
    if startlists.empty:
        return pd.DataFrame()
    tour = results[results["race_slug"] == config.TARGET_RACE] if not results.empty else results
    base = startlists[["race_id", "year", "rider_id", "rider_name", "name_key", "team_name"]].copy()
    cols = ["race_id", "rider_id", "rank", "status", "left_on_stage", "gap_s"]
    base = base.merge(tour[cols] if not tour.empty else pd.DataFrame(columns=cols),
                      on=["race_id", "rider_id"], how="left")
    base = base.rename(columns={"rank": "gc_rank", "gap_s": "gc_gap_s"})
    base["gc_rank"] = pd.to_numeric(base["gc_rank"], errors="coerce").astype("Int64")
    done = base["year"] != upcoming
    base["gc_available"] = done
    base["finished"] = base["gc_rank"].notna().astype("boolean").where(done)
    for col, n in (("is_winner", 1), ("is_top3", 3), ("is_top10", 10)):
        base[col] = (base["gc_rank"] <= n).fillna(False).astype("boolean").where(done)
    base["title_annulled"] = base["year"].isin(config.ANNULLED_WIN_YEARS) & (base["gc_rank"] == 1).fillna(False)
    return base.sort_values(["year", "gc_rank", "rider_id"], na_position="last").reset_index(drop=True)


def riders_table(startlists: pd.DataFrame, results: pd.DataFrame, ids: dict[str, dict],
                 people: dict[str, dict], tour_rows: list[dict],
                 others: list[pd.DataFrame] | None = None) -> pd.DataFrame:
    """Every rider in any table: startlists and results first, then stage
    winners and ranking riders who appear nowhere else (others)."""
    cols = ["rider_id", "rider_name", "name_key", "nationality", "year"]
    frames = [d[cols] for d in (startlists, results) if not d.empty]
    for d in others or []:
        if d is not None and not d.empty:
            d = d.copy()
            if "name_key" not in d:
                d["name_key"] = d["rider_name"].map(name_key)
            for c in cols:
                if c not in d:
                    d[c] = None
            frames.append(d[cols].dropna(subset=["rider_id"]))
    if not frames:
        return pd.DataFrame()
    allr = pd.concat(frames).sort_values("year")
    latest = allr.groupby("rider_id").last().reset_index()
    qid_title = {v["qid"]: v["canonical"] for v in ids.values() if v.get("qid")}
    title_for = lambda rid: (qid_title.get(rid) if not rid.startswith(("wp:", "name:"))  # noqa: E731
                             else rid[3:].replace("_", " ") if rid.startswith("wp:") else None)
    wp_birth = {}
    if tour_rows:
        t = _add_ids(pd.DataFrame(tour_rows), ids)
        wp_birth = t.dropna(subset=["birthdate_wp"]).groupby("rider_id")["birthdate_wp"].first().to_dict()
    out = []
    for r in latest.itertuples():
        p = people.get(r.rider_id, {})
        bd, src = p.get("birthdate_wd"), "wikidata"
        if not bd and wp_birth.get(r.rider_id):
            bd, src = wp_birth[r.rider_id], "wikipedia"
        out.append({
            "rider_id": r.rider_id,
            "wikidata_qid": r.rider_id if r.rider_id.startswith("Q") else None,
            "wiki_title": title_for(r.rider_id),
            "rider_name": r.rider_name, "name_key": r.name_key,
            "nationality": r.nationality,
            "birthdate": bd, "birthdate_source": src if bd else None,
            "height_m": p.get("height_m"), "weight_kg": p.get("weight_kg"),
        })
    df = pd.DataFrame(out)
    df["birthdate"] = pd.to_datetime(df["birthdate"], errors="coerce").dt.date
    return df.sort_values("rider_id").reset_index(drop=True)


def crosswalk_table(riders: pd.DataFrame, tt: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Map TidyTuesday rider names (name_key) to rider_id where unambiguous."""
    if riders.empty:
        return pd.DataFrame(columns=["name_key", "rider_id", "match"])
    keys = set(tt["tt_stage_results"]["name_key"].dropna()) | set(tt["tt_winners"]["name_key"].dropna())
    r = riders[["rider_id", "name_key"]].dropna()
    counts = r.groupby("name_key")["rider_id"].nunique()
    m = r[r["name_key"].isin(keys)].copy()
    m["match"] = m["name_key"].map(lambda k: "unique" if counts[k] == 1 else "ambiguous")
    return m[["name_key", "rider_id", "match"]].drop_duplicates().sort_values("name_key").reset_index(drop=True)
