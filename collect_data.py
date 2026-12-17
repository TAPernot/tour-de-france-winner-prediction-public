#!/usr/bin/env python3
"""Tour de France data collection pipeline.

Downloads raw data through the Wikipedia, Wikidata, NASA POWER and Open-Meteo
APIs plus the TidyTuesday CSVs (all cached under data/raw/), builds tidy tables under
data/clean/, and writes a validation report. See README.md and
data_dictionary.md.

Examples
--------
  python collect_data.py                          # 1990 -> last finished Tour
  python collect_data.py --start-year 2022        # quick first run
  python collect_data.py --upcoming 2027          # also the next Tour's route + riders, when published
  python collect_data.py --skip-wikipedia         # TidyTuesday only (~10 s)
  python collect_data.py --offline                # rebuild tables from cache, no network
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import sys
from pathlib import Path

import pandas as pd

from tof_pipeline import clean, config, points, tidytuesday, validate

log = logging.getLogger("tof")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start-year", type=int, default=config.DEFAULT_START_YEAR)
    p.add_argument("--end-year", type=int, default=config.DEFAULT_END_YEAR,
                   help="last completed Tour to collect (default: %(default)s)")
    p.add_argument("--upcoming", type=int, default=None,
                   help="a Tour that has not been raced yet: collect route + riders only")
    p.add_argument("--skip-wikipedia", action="store_true", help="skip Wikipedia/Wikidata entirely")
    p.add_argument("--skip-context", action="store_true",
                   help="skip Giro/Vuelta, week races, classics and official UCI rankings")
    p.add_argument("--skip-wikidata", action="store_true", help="skip rider height/weight/birth date")
    p.add_argument("--skip-weather", action="store_true", help="skip stage weather (climate normals + actual)")
    p.add_argument("--no-actual-weather", action="store_true",
                   help="climate normals only, no actual stage-day weather")
    p.add_argument("--offline", action="store_true", help="use cached answers only")
    p.add_argument("--refresh", action="store_true", help="re-download even if cached")
    p.add_argument("--delay", type=float, default=config.REQUEST_DELAY_S,
                   help="seconds between live requests (default: %(default)s)")
    p.add_argument("--data-dir", type=Path, default=config.DATA_DIR)
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args(argv)


def write_tables(tables: dict[str, pd.DataFrame], clean_dir: Path) -> None:
    clean_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(clean_dir / f"{name}.csv", index=False)
        log.info("wrote %-24s %7d rows", name + ".csv", len(df))


def _progress(items, label, every=10):
    items = list(items)
    for i, item in enumerate(items, 1):
        if i == 1 or i % every == 0 or i == len(items):
            log.info("%s: %d/%d", label, i, len(items))
        yield item


def collect_wikipedia(args, raw_dir: Path) -> dict:
    from tof_pipeline import wikipedia as wp

    wc = wp.WikiCollector(raw_dir, offline=args.offline, refresh=args.refresh, delay_s=args.delay)
    races, stages, tour_rows, result_rows, coverage = [], [], [], [], {}
    ctx_stages, uci_rows = [], []
    years = list(range(args.start_year, args.end_year + 1))
    all_years = years + ([args.upcoming] if args.upcoming else [])

    # 1. Tour de France: route (main page) + every rider with outcome (list page)
    for y in _progress(all_years, "Tour editions", every=5):
        rid = f"{config.TARGET_RACE}_{y}"
        title = config.TOUR_MAIN_PAGE.format(y=y)
        main = wc.page_html(title)
        start = end = None
        st = []
        if main:
            start, end = wp.parse_infobox_dates(main, y)
            st = wp.parse_stage_table(main, rid, y)
            stages += st
        lst = wc.page_html(config.TOUR_LIST_PAGE.format(y=y))
        rows = wp.parse_rider_list(lst, rid) if lst else []
        if main and y != args.upcoming:
            rows = wp.apply_official_gc(rows, wp.parse_final_gc(main, rid))
        if not rows:
            log.warning("no rider list parsed for the %s Tour", y)
        tour_rows += rows
        if y != args.upcoming:
            result_rows += rows
            coverage[rid] = "full"
        races.append({"race_id": rid, "race_slug": config.TARGET_RACE, "year": y, "page_title": title,
                      "start_date": start, "end_date": end, "results_coverage": "full",
                      "n_stages": len(st) or None,
                      "total_km": round(sum(s["distance_km"] for s in st), 1) if st else None})

    # 2. Context races. Previous season included, for the year-before Vuelta.
    if not args.skip_context:
        ctx_years = list(range(args.start_year - 1, max(all_years) + 1))
        for y in _progress(ctx_years, "context race seasons", every=5):
            for slug, pages in config.GRAND_TOURS.items():
                rid = f"{slug}_{y}"
                title, main = wc.first_page([p.format(y=y) for p in pages["main"]], year=y)
                start, end = wp.parse_infobox_dates(main, y) if main else (None, None)
                lst = wc.page_html(pages["list"].format(y=y))
                rows = wp.parse_rider_list(lst, rid) if lst else []
                if rows and main:
                    rows = wp.apply_official_gc(rows, wp.parse_final_gc(main, rid))
                if not rows and main:          # no rider list page: fall back to top 10
                    rows = wp.parse_final_gc(main, rid)
                if not (main or rows):
                    continue
                if main:
                    ctx_stages += wp.parse_stage_table(main, rid, y)
                cov = "full" if lst and rows else ("top10" if rows else "none")
                coverage[rid] = cov
                result_rows += rows
                races.append({"race_id": rid, "race_slug": slug, "year": y, "page_title": title,
                              "start_date": start, "end_date": end, "results_coverage": cov})
            for slug, pages in config.WEEK_RACES.items():
                rid = f"{slug}_{y}"
                title, main = wc.first_page([p.format(y=y) for p in pages], year=y)
                if not main:
                    continue
                start, end = wp.parse_infobox_dates(main, y)
                rows = wp.parse_final_gc(main, rid)
                ctx_stages += wp.parse_stage_table(main, rid, y)
                coverage[rid] = "top10" if rows else "none"
                result_rows += rows
                races.append({"race_id": rid, "race_slug": slug, "year": y, "page_title": title,
                              "start_date": start, "end_date": end, "results_coverage": coverage[rid]})
            for slug, (_, pages) in config.CLASSICS.items():
                rid = f"{slug}_{y}"
                title, main = wc.first_page([p.format(y=y) for p in pages], year=y)
                if not main:
                    continue
                start, end = wp.parse_infobox_dates(main, y)
                rows = wp.parse_one_day_result(main, rid)
                coverage[rid] = "top10" if rows else "none"
                result_rows += rows
                races.append({"race_id": rid, "race_slug": slug, "year": y, "page_title": title,
                              "start_date": start, "end_date": end or start,
                              "results_coverage": coverage[rid]})

    # 2b. Official season-end UCI rankings (2005-2018 only), to check our points.
    if not args.skip_context:
        for y in range(args.start_year - 1, args.end_year + 1):
            page = config.uci_ranking_page(y)
            html = wc.page_html(page) if page else None
            if html:
                rows = wp.parse_uci_ranking(html, y)
                if not rows:
                    log.warning("no individual ranking parsed from %r", page)
                uci_rows += rows

    # 3. Riders: resolve article titles to Wikidata ids, then fetch attributes.
    titles = [r["wiki_title"] for r in tour_rows + result_rows + uci_rows if r.get("wiki_title")]
    titles += [s["stage_winner_title"] for s in stages + ctx_stages if s.get("stage_winner_title")]
    log.info("resolving %d rider articles", len(set(titles)))
    ids = wc.resolve_titles(titles)
    people = {}
    if not args.skip_wikidata:
        qids = [v["qid"] for v in ids.values() if v.get("qid")]
        log.info("Wikidata: %d riders", len(set(qids)))
        people = wc.wikidata_people(qids)
    stage_wx = None
    if not args.skip_weather and stages:
        from tof_pipeline import weather
        place_titles = sorted({t for s in stages for t in (s.get("arrival_title"),) if t})
        log.info("weather: locating %d finish towns", len(place_titles))
        place_ids = wc.resolve_titles(place_titles)
        coords = wp.wikidata_coords(wc, [v["qid"] for v in place_ids.values() if v.get("qid")])
        wx = weather.WeatherCollector(raw_dir, offline=args.offline, refresh=args.refresh)
        log.info("weather: climate normals and stage-day weather for %d stages", len(stages))
        stage_wx = weather.stage_weather_table(stages, place_ids, coords, wx,
                                               with_actual=not args.no_actual_weather)
        log.info("NASA POWER fetch: %s | Open-Meteo fetch: %s", wx.power.stats, wx.om.stats)
    if wc.missing:
        log.info("%d pages do not exist on Wikipedia (listed in _run_info.json)", len(wc.missing))
    log.info("Wikipedia fetch: %s | Wikidata fetch: %s", wc.wp.stats, wc.wd.stats)
    return {"races": races, "stages": stages, "ctx_stages": ctx_stages, "uci_rows": uci_rows,
            "tour_rows": tour_rows, "result_rows": result_rows,
            "coverage": coverage, "ids": ids, "people": people, "missing_pages": wc.missing,
            "stage_weather": stage_wx}


def main(argv=None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    if args.upcoming is not None and args.upcoming <= args.end_year:
        args.end_year = args.upcoming - 1
    raw_dir, clean_dir = args.data_dir / "raw", args.data_dir / "clean"
    if not config.CONTACT and not args.offline and not args.skip_wikipedia:
        log.warning("no contact set: Wikimedia asks API users to identify themselves. Put your "
                    "email or a project URL in contact.txt (git-ignored) or $TOF_CONTACT")

    log.info("TidyTuesday: downloading / loading from cache")
    tables = tidytuesday.clean(tidytuesday.download(raw_dir, offline=args.offline, refresh=args.refresh))
    missing = []
    if not args.skip_wikipedia:
        log.info("Wikipedia: Tours %s-%s%s", args.start_year, args.end_year,
                 f" + upcoming {args.upcoming}" if args.upcoming else "")
        rec = collect_wikipedia(args, raw_dir)
        missing = rec["missing_pages"]
        ids = rec["ids"]
        tables["races"] = clean.races_table(rec["races"])
        tables["stages"] = clean.stages_table(rec["stages"])
        tables["startlists"] = clean.startlists_table(rec["tour_rows"], ids)
        tables["results"] = clean.results_table(rec["result_rows"], ids, rec["coverage"])
        tables["tour_participation"] = clean.participation_table(
            tables["startlists"], tables["results"], args.upcoming)
        tables["stage_wins"] = clean.stage_wins_table(rec["stages"] + rec["ctx_stages"], ids)
        tables["uci_rankings_official"] = clean.uci_rankings_table(rec["uci_rows"], ids)
        tables["riders"] = clean.riders_table(tables["startlists"], tables["results"], ids,
                                              rec["people"], rec["tour_rows"],
                                              others=[tables["stage_wins"], tables["uci_rankings_official"]])
        tables["rider_crosswalk"] = clean.crosswalk_table(tables["riders"], tables)
        tables["race_points"] = points.race_points_table(tables["results"], tables["races"],
                                                         tables["stage_wins"])
        tables["tour_form_points"] = points.tour_form_table(tables["race_points"], tables["races"],
                                                            tables["startlists"])
        if rec["stage_weather"] is not None:
            tables["stage_weather"] = rec["stage_weather"]

    write_tables(tables, clean_dir)
    checks = validate.run_checks(tables)
    validate.write_report(checks, tables, clean_dir / "_validation_report.md")
    (clean_dir / "_run_info.json").write_text(json.dumps({
        "run_at": dt.datetime.now().isoformat(timespec="seconds"),
        "args": {k: str(v) for k, v in vars(args).items()},
        "missing_wikipedia_pages": missing,
    }, indent=2, ensure_ascii=False))
    warns = [c for c in checks if not c[1]]
    log.info("validation: %d checks, %d warnings (see %s)", len(checks), len(warns),
             clean_dir / "_validation_report.md")
    for name, _, detail in warns:
        log.warning("  %s: %s", name, detail)
    return 0


if __name__ == "__main__":
    sys.exit(main())
