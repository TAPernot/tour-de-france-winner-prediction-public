"""Sanity checks on the clean tables. Writes data/clean/_validation_report.md."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import config
from .points import compare_with_official


def run_checks(t: dict[str, pd.DataFrame]) -> list[tuple[str, bool, str]]:
    out: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        out.append((name, bool(ok), detail))

    def unique(table: str, keys: list[str]) -> None:
        df = t.get(table)
        if df is None or df.empty:
            return
        dups = int(df.duplicated(keys).sum())
        check(f"{table}: key {keys} is unique", dups == 0, f"{dups} duplicate rows")

    unique("races", ["race_id"])
    unique("stages", ["stage_id"])
    unique("startlists", ["race_id", "rider_id"])
    unique("results", ["race_id", "rider_id"])
    unique("riders", ["rider_id"])
    unique("tour_participation", ["race_id", "rider_id"])
    unique("tt_winners", ["year"])
    unique("stage_wins", ["stage_id"])
    unique("uci_rankings_official", ["year", "rank", "rider_id"])
    unique("tour_form_points", ["race_id", "rider_id"])

    races = t.get("races")
    part = t.get("tour_participation")
    if races is not None and not races.empty:
        tours = races[races["is_target_race"]]
        no_list = sorted(int(y) for y in set(tours["year"]) - set(part["year"] if part is not None and not part.empty else []))
        check("every Tour has a rider list", not no_list, f"missing: {no_list}" if no_list else "")
        short = tours[(tours["n_stages"].fillna(0) < 20)]
        check("every Tour has its stage list (20+ stages)", short.empty,
              f"check: {sorted(int(y) for y in short['year'])}" if not short.empty else "")

    if part is not None and not part.empty:
        done = part[part["gc_available"] == True]  # noqa: E712
        per_year = done.groupby("year")["is_winner"].sum()
        bad = per_year[per_year != 1]
        check("tour_participation: exactly one winner per Tour", bad.empty,
              "years with != 1 winner: " + ", ".join(f"{y}={int(n)}" for y, n in bad.items()))
        fin = done.groupby("year")["finished"].mean()
        odd = fin[(fin < 0.5) | (fin > 0.99)]
        check("tour_participation: finish rate looks plausible (50-99%)", odd.empty,
              ", ".join(f"{y}={v:.0%}" for y, v in odd.items()))

    tw = t.get("tt_winners")
    if part is not None and not part.empty and tw is not None and not tw.empty:
        pw = part[part["is_winner"] == True][["year", "name_key"]]  # noqa: E712
        m = pw.merge(tw[["year", "name_key"]], on="year", suffixes=("_wp", "_tt"))
        mism = m[(m["name_key_wp"] != m["name_key_tt"]) & ~m["year"].isin(config.ANNULLED_WIN_YEARS)]
        check("Wikipedia and TidyTuesday agree on the winner", mism.empty,
              "; ".join(f"{r.year}: wp={r.name_key_wp} tt={r.name_key_tt}" for r in mism.itertuples()))

    riders = t.get("riders")
    if riders is not None and not riders.empty:
        qid = riders["wikidata_qid"].notna().mean()
        check("riders: share linked to Wikidata", qid > 0.8, f"{qid:.0%}")
        bd = riders["birthdate"].notna().mean()
        check("riders: birthdate coverage", bd > 0.8, f"{bd:.0%}")
        for col in ("height_m", "weight_kg"):
            share = riders[col].notna().mean()
            check(f"riders: {col} coverage (informational)", True, f"{share:.0%} filled")

    sw = t.get("stage_weather")
    if sw is not None and not sw.empty:
        loc = sw["latitude"].notna().mean()
        check("stage_weather: finish located", loc > 0.9, f"{loc:.0%} of stages")
        cl = sw["clim_t_max_c"].notna().mean()
        check("stage_weather: climate normals found", cl > 0.9, f"{cl:.0%} of stages")
        far = sw[(sw["latitude"] < 35) | (sw["latitude"] > 60) | (sw["longitude"] < -11) | (sw["longitude"] > 20)]
        check("stage_weather: all finishes in Europe", far.empty,
              ", ".join(far["stage_id"].head(10)) if not far.empty else "")

    res = t.get("results")
    if res is not None and not res.empty and races is not None:
        ctx = races[~races["is_target_race"]]
        cov = ctx.groupby("race_slug")["results_coverage"].apply(lambda s: (s != "none").mean())
        for slug, share in cov.items():
            check(f"context results found: {slug} (informational)", True, f"{share:.0%} of seasons")
        cls = ctx[ctx["race_category"].isin(["monument", "classic"]) & (ctx["results_coverage"] == "none")]
        if not cls.empty:
            check("classics with a page but no result table (informational)", True,
                  ", ".join(cls["race_id"]))

    sw = t.get("stage_wins")
    if sw is not None and not sw.empty and races is not None and not races.empty:
        stage_races = races[races["race_category"].isin(["tour", "grand-tour", "week-race"])]
        have = stage_races["race_id"].isin(set(sw["race_id"])).groupby(stage_races["race_category"]).mean()
        for cat, share in have.items():
            check(f"stage winners found: {cat} (informational)", True, f"{share:.0%} of editions")
        linked = sw["rider_id"].str.match(r"^Q\d+$").mean()
        check("stage_wins: winners linked to Wikidata", linked > 0.8, f"{linked:.0%}")

    rp, off = t.get("race_points"), t.get("uci_rankings_official")
    if rp is not None and off is not None and not off.empty:
        cmp = compare_with_official(rp, off)
        if not cmp.empty:
            detail = "; ".join(f"{r.year}: rho={r.spearman}, top10 overlap={r.top10_overlap}/10"
                               for r in cmp.itertuples())
            check("our season points vs official UCI ranking (informational)", True,
                  f"mean rho={cmp['spearman'].mean():.2f}; " + detail)
    return out


def write_report(checks: list[tuple[str, bool, str]], tables: dict[str, pd.DataFrame], path: Path) -> None:
    lines = ["# Validation report", "", "## Tables", "", "| table | rows | columns |", "|---|---|---|"]
    for name, df in sorted(tables.items()):
        lines.append(f"| {name} | {len(df):,} | {df.shape[1] if not df.empty else 0} |")
    lines += ["", "## Checks", "", "| check | result | detail |", "|---|---|---|"]
    for name, ok, detail in checks:
        lines.append(f"| {name} | {'PASS' if ok else 'WARN'} | {detail} |")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
