#!/usr/bin/env python3
"""Build the relational database from the clean CSV tables.

Reads data/clean/*.csv (written by collect_data.py), creates the tables in
db/schema.sql and loads them into one SQLite file, data/tof.db, then checks
every primary key, CHECK rule and foreign key. The database is written to a
temporary file first and only replaces data/tof.db when every check passes.

Examples
--------
  python build_db.py                       # data/clean -> data/tof.db
  python build_db.py --out /tmp/test.db    # somewhere else
  python build_db.py --query db/queries/tour_winners.sql   # build, then run a query

Open the result with any SQLite tool, e.g. `sqlite3 data/tof.db`, DB Browser
for SQLite, or from Python:  pandas.read_sql("SELECT ...", sqlite3.connect("data/tof.db"))
"""
from __future__ import annotations

import argparse
import logging
import sqlite3
import sys
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
SCHEMA = PROJECT_DIR / "db" / "schema.sql"
DEFAULT_CLEAN = PROJECT_DIR / "data" / "clean"
DEFAULT_OUT = PROJECT_DIR / "data" / "tof.db"

# Parents before children, so the load order matches the foreign keys.
LOAD_ORDER = [
    "races", "riders", "stages", "stage_weather", "startlists", "results",
    "tour_participation", "stage_wins", "race_points", "tour_form_points",
    "uci_rankings_official", "rider_crosswalk", "tt_winners", "tt_stages", "tt_stage_results",
]
# Surrogate keys that SQLite numbers itself: not in the CSVs.
SURROGATE = {"race_points": "point_id", "tt_stage_results": "result_id"}

log = logging.getLogger("tof.db")


class BuildError(Exception):
    pass


def _columns(con: sqlite3.Connection, table: str) -> list[tuple[str, str]]:
    return [(r[1], (r[2] or "").upper()) for r in con.execute(f"PRAGMA table_info({table})")]


def _convert(series: pd.Series, sql_type: str) -> list:
    """CSV text -> Python values SQLite stores with the declared type."""
    def one(v):
        if v is None or (isinstance(v, float) and pd.isna(v)) or v == "":
            return None
        if sql_type == "INTEGER":
            if v in ("True", "true"):
                return 1
            if v in ("False", "false"):
                return 0
            return int(float(v))
        if sql_type == "REAL":
            return float(v)
        return str(v)
    return [one(v) for v in series.astype(object).where(series.notna(), None)]


def load_table(con: sqlite3.Connection, table: str, df: pd.DataFrame) -> int:
    cols = [(c, t) for c, t in _columns(con, table) if c != SURROGATE.get(table)]
    names = [c for c, _ in cols]
    extra = set(df.columns) - set(names)
    missing = set(names) - set(df.columns)
    if extra or missing:
        raise BuildError(f"{table}: CSV and db/schema.sql disagree; only in CSV: {sorted(extra)}, "
                         f"only in schema: {sorted(missing)}")
    values = list(zip(*[_convert(df[c], t) for c, t in cols])) if len(df) else []
    sql = f"INSERT INTO {table} ({', '.join(names)}) VALUES ({', '.join('?' * len(names))})"
    try:
        con.executemany(sql, values)
        con.commit()
    except sqlite3.IntegrityError:
        con.rollback()      # undo this table only (earlier tables are committed)
        # find and show the first offending row
        for i, row in enumerate(values):
            try:
                con.execute(sql, row)
            except sqlite3.IntegrityError as exc:
                bad = dict(zip(names, row))
                raise BuildError(f"{table}: CSV row {i + 2} breaks a rule ({exc}): {bad}") from None
        raise
    return len(values)


def foreign_key_problems(con: sqlite3.Connection) -> list[str]:
    out = []
    rows = con.execute("PRAGMA foreign_key_check").fetchall()
    by = {}
    for table, rowid, parent, fk in rows:
        by.setdefault((table, parent), []).append(rowid)
    for (table, parent), rowids in by.items():
        out.append(f"{table} -> {parent}: {len(rowids)} rows point to a missing {parent} row "
                   f"(first rowids {rowids[:5]})")
    return out


def build(clean_dir: Path, out: Path, schema: Path = SCHEMA) -> dict[str, int]:
    clean_dir, out = Path(clean_dir), Path(out)
    tmp = out.with_suffix(out.suffix + ".tmp")
    if tmp.exists():
        tmp.unlink()
    out.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(tmp)
    counts: dict[str, int] = {}
    try:
        con.executescript(schema.read_text(encoding="utf-8"))
        con.execute("PRAGMA foreign_keys = OFF")   # load everything, then check all keys at once
        for table in LOAD_ORDER:
            f = clean_dir / f"{table}.csv"
            if not f.exists():
                log.warning("%-22s no %s: table left empty", table, f.name)
                counts[table] = 0
                continue
            df = pd.read_csv(f, dtype=str, keep_default_na=False, na_values=[""])
            counts[table] = load_table(con, table, df)
            log.info("%-22s %8d rows", table, counts[table])
        con.commit()
        problems = foreign_key_problems(con)
        if problems:
            raise BuildError("foreign key check failed:\n  " + "\n  ".join(problems))
        ok = con.execute("PRAGMA integrity_check").fetchone()[0]
        if ok != "ok":
            raise BuildError(f"integrity check: {ok}")
        con.execute("PRAGMA foreign_keys = ON")
        con.execute("ANALYZE")
        con.commit()
    except Exception:
        con.close()
        tmp.unlink(missing_ok=True)
        raise
    con.close()
    tmp.replace(out)
    return counts


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clean-dir", type=Path, default=DEFAULT_CLEAN)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--query", type=Path, help="an .sql file to run after building; prints the first rows")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    try:
        counts = build(args.clean_dir, args.out)
    except BuildError as exc:
        log.error("%s", exc)
        log.error("nothing written; %s is unchanged", args.out)
        return 1
    log.info("wrote %s: %d tables, %d rows, all keys and rules checked",
             args.out, len(counts), sum(counts.values()))
    if args.query:
        with sqlite3.connect(args.out) as con:
            df = pd.read_sql(args.query.read_text(encoding="utf-8"), con)
        with pd.option_context("display.width", 200, "display.max_columns", 20):
            print(df.head(30).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
