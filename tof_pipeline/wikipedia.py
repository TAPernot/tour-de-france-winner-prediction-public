"""Collector for Wikipedia (English) and Wikidata, through their official APIs.

Pages used, per year:
  "List of teams and cyclists in the <year> Tour de France"
        -> every starter: bib, rider, nationality, team, birth date, final GC
           position or abandon (DNF-12 = abandoned on stage 12), time gap
  "<year> Tour de France"
        -> race dates (infobox) and the stage list: date, course, distance, type
  "List of teams and cyclists in the <year> Giro d'Italia / Vuelta a España"
        -> full Grand Tour results, same layout as the Tour list
  "<year> Critérium du Dauphiné", "<year> Tour de Suisse", ...
        -> dates, stage winners and final general classification (top 10)
  "<year> Milan–San Remo", "<year> Paris–Roubaix", ... (classics)
        -> date and result (top 10)
  "<year> UCI ProTour / UCI World Ranking / UCI World Tour" (2005-2018)
        -> official season-end individual ranking, to check our own points
Wikidata (wbgetentities) adds birth date, height and weight per rider.

Every API answer is cached under data/raw/wikipedia/ and data/raw/wikidata/.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import re
from pathlib import Path
from urllib.parse import quote, unquote

from selectolax.lexbor import LexborHTMLParser

from . import config
from .fetch import CachedFetcher, FetchError
from .names import name_key

log = logging.getLogger(__name__)

MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august",
     "september", "october", "november", "december"], 1)}


# ---------------------------------------------------------------------------
# small text helpers
# ---------------------------------------------------------------------------
def _text(node) -> str:
    if node is None:
        return ""
    t = node.text(deep=True, separator=" ")
    t = t.replace("\xa0", " ")
    t = re.sub(r"\[[^\]]*\]", "", t)          # footnote markers [12] [a]
    t = re.sub(r"\s+", " ", t).replace("( ", "(").replace(" )", ")")
    return t.strip()


def wiki_title_from_href(href: str | None) -> str | None:
    """'/wiki/Tadej_Poga%C4%8Dar' -> 'Tadej Pogačar'. Red links and files -> None."""
    if not href or not href.startswith("/wiki/") and "en.wikipedia.org/wiki/" not in href:
        return None
    title = unquote(href.split("/wiki/", 1)[1].split("#", 1)[0]).replace("_", " ")
    if ":" in title.split(" ")[0] and title.split(":", 1)[0] in {"File", "Image", "Help", "Template", "Special"}:
        return None
    return title


def parse_duration(text: str | None) -> float | None:
    """Wikipedia time strings -> seconds. "90h 43' 20\"", "+ 1h 22' 34\"", "+ 8\"", "11' 24\"". """
    if not isinstance(text, str) or not text:
        return None
    t = text.replace("′", "'").replace("″", '"').replace("''", '"')
    t = t.replace("+", "").strip()
    m = re.fullmatch(r"(?:(\d+)\s*h)?\s*(?:(\d+)\s*')?\s*(?:(\d+)\s*\")?", t)
    if not m or not any(m.groups()):
        return None
    h, mi, s = (int(x) if x else 0 for x in m.groups())
    return float(h * 3600 + mi * 60 + s)


def parse_position(text: str) -> tuple[int | None, str, str | None]:
    """'1' -> (1,'finished',None); 'DNF-12' / 'DNF (AB-12)' -> (None,'DNF','12'); 'DNS-P' -> (None,'DNS','0').

    '2nd (awarded 1st)' (a result reassigned after a disqualification) -> (1,'finished',None)."""
    t = text.strip()
    t = re.sub(r"^\d+\s+(?=[A-Za-z])", "", t)     # hidden sort key: '172 DNF-19'
    if re.fullmatch(r"\d+", t):
        return int(t), "finished", None
    m = re.search(r"awarded\s+(\d+)", t, re.I) or re.fullmatch(r"(\d+)(?:st|nd|rd|th)", t)
    if m:
        return int(m.group(1)), "finished", None
    m = re.match(r"([A-Za-z]{2,4})\s*(?:\(\s*([A-Z]{2})\s*-\s*(\w+)\s*\)|-\s*(\w+))?", t)
    if not m:
        return None, "unknown", None
    status, code, s1, s2 = m.groups()
    status = (code or status).upper()   # 'DNF (NP-17)': the inner code is the precise one
    stage = s1 or s2
    if stage == "P":
        stage = "0"
    # Wikipedia codes: AB abandoned, NP did not start, HD outside time limit, EL eliminated,
    # COV withdrawn after a Covid case
    status = {"AB": "DNF", "NP": "DNS", "HD": "OTL", "EL": "OTL", "ELIM": "OTL",
              "COV": "DNF"}.get(status, status)
    if status not in {"DNF", "DNS", "OTL", "DSQ"}:
        return None, "unknown", stage
    return None, status, stage


def apply_official_gc(rows: list[dict], gc: list[dict]) -> list[dict]:
    """Correct a rider list with the race page's final GC table (top 10).

    The 'List of teams and cyclists' pages keep the positions as raced, and
    have no time column for 1991-2011. The race page's final classification
    is the official one, with time gaps. So:
      - matched riders take the official rank, and its time when the list has none;
      - when the title was reassigned (the official table has a rank 1), a
        rider the list puts in that top 10 who is missing from it was
        disqualified afterwards (Landis 2006, Contador 2010): status DSQ.
    Years whose title was annulled without a new winner (Armstrong 1999-2005)
    have no rank 1 in the official table: there only times are filled in."""
    if not gc:
        return rows

    def surname(name):
        k = name_key(name) or ""
        last = (name or "").split()[-1:] or [""]
        return name_key(last[0]) or k

    by_title = {g["wiki_title"]: g for g in gc if g.get("wiki_title")}
    by_name = {name_key(g["rider_name"]): g for g in gc if g.get("rider_name")}
    sn = [surname(g["rider_name"]) for g in gc]
    by_surname = {k: g for k, g in zip(sn, gc) if sn.count(k) == 1}
    match = {}
    for i, r in enumerate(rows):
        g = by_title.get(r.get("wiki_title")) or by_name.get(name_key(r.get("rider_name")))
        if g is not None:
            match[i] = g
    used = {id(g) for g in match.values()}
    for i, r in enumerate(rows):          # 'Tony Rominger' vs 'Toni Rominger'
        g = by_surname.get(surname(r.get("rider_name")))
        if i not in match and g is not None and id(g) not in used and r.get("rank") is not None:
            match[i] = g
            used.add(id(g))
    # Only trust "missing from the official table = disqualified" when every
    # official row found its rider.
    reassigned = any(g["rank"] == 1 for g in gc) and len(used) == len(gc)
    top = max(g["rank"] for g in gc)
    for i, r in enumerate(rows):
        g = match.get(i)
        if g is not None:
            if not r.get("time_text"):
                r["time_text"] = g["time_text"]
            if reassigned:
                r["rank"], r["status"], r["left_on_stage"] = g["rank"], "finished", None
        elif reassigned and r.get("rank") is not None and r["rank"] <= top:
            r["rank"], r["status"] = None, "DSQ"
    if reassigned:
        # positions below the official top 10 move up by the riders removed
        rest = sorted((r["rank"], i) for i, r in enumerate(rows)
                      if r.get("rank") is not None and i not in match)
        for new_rank, (_, i) in enumerate(rest, start=top + 1):
            rows[i]["rank"] = new_rank
    return rows


def parse_km(text: str) -> float | None:
    m = re.search(r"([\d,]+(?:\.\d+)?)\s*km", text)
    return float(m.group(1).replace(",", "")) if m else None


def parse_date_range(text: str, year: int) -> tuple[dt.date | None, dt.date | None]:
    """Infobox dates: '30 June – 22 July 1990', '2–9 June 2024', 'June 2-9, 2024'."""
    t = text.replace("–", "-").replace("—", "-").lower()
    parts = re.findall(r"(\d{1,2})(?:\s+([a-z]+))?", t)
    found = [(int(d), MONTHS.get(mo)) for d, mo in parts if int(d) <= 31]
    if not found:
        return None, None
    # carry month backwards: "2-9 june" -> (2, None), (9, 6)
    months = [mo for _, mo in found]
    for i in range(len(found) - 2, -1, -1):
        if months[i] is None:
            months[i] = months[i + 1]
    found = [(d, mo) for (d, _), mo in zip(found, months) if mo]
    if not found:
        return None, None
    try:
        start = dt.date(year, found[0][1], found[0][0])
        end = dt.date(year, found[-1][1], found[-1][0])
    except ValueError:
        return None, None
    return start, end


# ---------------------------------------------------------------------------
# table parsing
# ---------------------------------------------------------------------------
def _span(cell) -> int:
    """colspan, tolerating stray characters some pages carry ('4;')."""
    m = re.match(r"\s*(\d+)", cell.attributes.get("colspan") or "")
    return max(1, min(int(m.group(1)), 50)) if m else 1


def _header(table) -> list[str]:
    rows = table.css("tr")
    if not rows:
        return []
    out = []
    for c in rows[0].css("th, td"):
        out += [_text(c)] * _span(c)
    return out


def _cells(row) -> list:
    cells = []
    for c in row.css("th, td"):
        cells += [c] * _span(c)
    return cells


def _col(header: list[str], *patterns: str, last: bool = False) -> int | None:
    idx = [i for i, h in enumerate(header) if any(re.match(p, h, re.I) for p in patterns)]
    if not idx:
        return None
    return idx[-1] if last else idx[0]


def _rider_link(cell) -> tuple[str | None, str]:
    """(wikipedia title or None, display name) for a rider cell."""
    for a in cell.css("a"):
        href = a.attributes.get("href") or ""
        if "File:" in href or "redlink=1" in href:
            continue
        title = wiki_title_from_href(href)
        if title:
            return title, _text(a)
    name = _text(cell)
    name = re.sub(r"\s*\([A-Z]{3}\)\s*$", "", name)
    for a in cell.css("a.new"):
        name = _text(a)
    return None, name.replace("‡", "").strip()


def parse_rider_list(html: str, race_id: str) -> list[dict]:
    """The 'By rider' table of a 'List of teams and cyclists in ...' page."""
    doc = LexborHTMLParser(html)
    tables = [t for t in doc.css("table.wikitable")
              if _col(_header(t), r"^pos") is not None and _col(_header(t), r"^(name|rider)$") is not None]
    if not tables:
        return []
    table = max(tables, key=lambda t: len(t.css("tr")))
    h = _header(table)
    i_no, i_name, i_nat = _col(h, r"^no"), _col(h, r"^(name|rider)$"), _col(h, r"^nationality")
    i_team, i_age, i_pos, i_time = _col(h, r"^team"), _col(h, r"^age"), _col(h, r"^pos"), _col(h, r"^time")
    rows = []
    for tr in table.css("tr")[1:]:
        c = _cells(tr)
        if len(c) <= max(i for i in (i_name, i_pos) if i is not None):
            continue
        title, name = _rider_link(c[i_name])
        if not name:
            continue
        rank, status, stage = parse_position(_text(c[i_pos]))
        birth = c[i_age].attributes.get("data-sort-value") if i_age is not None else None
        rows.append({
            "race_id": race_id,
            "bib_number": int(_text(c[i_no])) if i_no is not None and _text(c[i_no]).isdigit() else None,
            "wiki_title": title,
            "rider_name": name,
            "nationality": _text(c[i_nat]) if i_nat is not None else None,
            "team_name": _text(c[i_team]) if i_team is not None else None,
            "age": int(_text(c[i_age])) if i_age is not None and _text(c[i_age]).isdigit() else None,
            "birthdate_wp": birth if birth and re.fullmatch(r"\d{4}-\d{2}-\d{2}", birth) else None,
            "rank": rank,
            "status": status,
            "left_on_stage": stage,
            "time_text": _text(c[i_time]) if i_time is not None else None,
        })
    return rows


def parse_stage_table(html: str, race_id: str, year: int) -> list[dict]:
    doc = LexborHTMLParser(html)
    for table in doc.css("table.wikitable"):
        h = _header(table)
        if _col(h, r"^stage") is None or _col(h, r"^distance") is None:
            continue
        i_st, i_date, i_course = _col(h, r"^stage"), _col(h, r"^date"), _col(h, r"^course|^route")
        i_dist, i_type, i_win = (_col(h, r"^distance"), _col(h, r"^type", last=True),
                                 _col(h, r"^(stage )?winner"))
        rows = []
        for tr in table.css("tr")[1:]:
            c = _cells(tr)
            if len(c) < len(h):
                continue
            label = _text(c[i_st])
            km = parse_km(_text(c[i_dist]))
            if not label or km is None or "total" in label.lower():
                continue
            course = _text(c[i_course]) if i_course is not None else ""
            dep, _, arr = course.partition(" to ")
            dep_title, arr_title = _place_titles(c[i_course], dep, arr) if i_course is not None else (None, None)
            date_txt = _text(c[i_date]).lower() if i_date is not None else ""
            m = re.match(r"(\d{1,2})\s+([a-z]+)", date_txt)
            date = None
            if m and m.group(2) in MONTHS:
                date = dt.date(year, MONTHS[m.group(2)], int(m.group(1)))
            win_title, win_name = _rider_link(c[i_win]) if i_win is not None else (None, "")
            rows.append({
                "race_id": race_id, "year": year,
                "stage_label": "0" if label.upper() == "P" else label,
                "date": date, "course": course,
                "departure": dep.strip() or None, "arrival": (arr or dep).strip() or None,
                "departure_title": dep_title, "arrival_title": arr_title,
                "distance_km": km,
                "stage_type_raw": _text(c[i_type]) if i_type is not None else None,
                "stage_winner": win_name or None,
                "stage_winner_title": win_title,
            })
        if rows:
            return rows
    return []


def _place_titles(cell, dep_text: str, arr_text: str) -> tuple[str | None, str | None]:
    """Wikipedia articles of the start and finish towns in a 'Course' cell.

    'Pau to Saint-Lary-Soulan' -> ('Pau', 'Saint-Lary-Soulan'). Links inside
    brackets ('Paris (Champs-Élysées)') are ignored, since they are not towns."""
    links = []
    for a in cell.css("a"):
        title = wiki_title_from_href(a.attributes.get("href"))
        if title and "stage in the Tour" not in title:
            links.append((_text(a), title))
    dep_town = dep_text.split("(")[0].strip()
    arr_town = (arr_text or dep_text).split("(")[0].strip()
    dep = next((t for txt, t in links if txt and txt in dep_town), None)
    arr = next((t for txt, t in reversed(links) if txt and txt in arr_town), None)
    if not arr_text:
        arr = dep
    return dep, arr


def parse_infobox_dates(html: str, year: int) -> tuple[dt.date | None, dt.date | None]:
    doc = LexborHTMLParser(html)
    for tr in doc.css("table.infobox tr"):
        th = tr.css_first("th")
        if th is not None and _text(th).lower() == "dates":
            return parse_date_range(_text(tr.css_first("td")), year)
    return None, None


def _is_rank_col(header: list[str]) -> int | None:
    """Rank column: 'Rank' / 'Pos.', or an unlabelled first column (older pages)."""
    i = _col(header, r"^rank|^pos|^#$")
    if i is None and header and header[0] == "":
        i = 0
    return i


def _ranked_rows(table, race_id: str, value_col: str) -> list[dict]:
    """Rows of a Rank / Rider / Team / <Time or Points> table."""
    h = _header(table)
    i_rank, i_rider = _is_rank_col(h), _col(h, r"^rider|^name|^cyclist")
    i_team, i_val = _col(h, r"^team"), _col(h, value_col)
    rows = []
    for tr in table.css("tr")[1:]:
        c = _cells(tr)
        if len(c) <= max(i_rank, i_rider, i_val):
            continue
        rank_txt = _text(c[i_rank]).rstrip(".")
        if not rank_txt.isdigit():
            continue
        title, name = _rider_link(c[i_rider])
        nat = c[i_rider].css_first("abbr")
        rows.append({
            "race_id": race_id, "wiki_title": title, "rider_name": name,
            "nationality": nat.attributes.get("title") if nat is not None else None,
            "team_name": _text(c[i_team]) if i_team is not None else None,
            "rank": int(rank_txt), "status": "finished", "left_on_stage": None,
            "value_text": _text(c[i_val]),
        })
    return rows


def _pick_table(html: str, value_col: str, score) -> object | None:
    """The best-scoring wikitable with rank, rider and value columns.

    score(heading, caption) -> int or None (None = not this table)."""
    doc = LexborHTMLParser(html)
    heading, candidates = "", []
    for node in doc.root.traverse():
        tag = node.tag
        if tag in ("h2", "h3", "h4"):
            heading = _text(node).lower()
        elif tag == "table" and "wikitable" in (node.attributes.get("class") or ""):
            h = _header(node)
            if _is_rank_col(h) is None or _col(h, value_col) is None or \
                    _col(h, r"^rider|^name|^cyclist") is None:
                continue
            s = score(heading, _text(node.css_first("caption")).lower())
            if s is not None:
                candidates.append((s, len(candidates), node))
    return sorted(candidates, key=lambda c: c[:2])[0][2] if candidates else None


def _with_time(rows: list[dict]) -> list[dict]:
    for r in rows:
        r["time_text"] = r.pop("value_text")
    return rows


def parse_final_gc(html: str, race_id: str) -> list[dict]:
    """Final GC (usually top 10) from a stage-race page.

    Picks, in order: a table captioned 'Final general classification', else
    the first Rank/Rider/Time table under a 'General classification' or
    'Final standings' heading."""
    def score(heading, cap):
        if cap.startswith("final general classification"):
            return 0
        if ("general classification" in heading or "final standings" in heading) and \
                ("general classification" in cap or not cap):
            return 1
        return None
    table = _pick_table(html, r"^time", score)
    return _with_time(_ranked_rows(table, race_id, r"^time")) if table is not None else []


ONE_DAY_HEADINGS = ("result", "results", "race result", "general classification",
                    "general standings", "final standings", "final classification", "classification")


def parse_one_day_result(html: str, race_id: str) -> list[dict]:
    """Result (usually top 10) of a one-day race page, e.g. '2023 Milan–San Remo'.

    Takes the first Rank/Rider/Time table that is captioned 'Result...' or sits
    under a 'Result(s)' / 'General classification' / 'General standings'
    heading; failing that, the first such table anywhere (some 2000s pages
    head it with the date and course). Ranking tables (UCI points standings)
    are skipped."""
    def score(heading, cap):
        if "ranking" in cap or "standings" in cap or "uci" in heading or "ranking" in heading:
            return None
        if cap.startswith(("result", "race result", "final result", "general classification")):
            return 0
        if heading in ONE_DAY_HEADINGS:
            return 1
        return 2
    table = _pick_table(html, r"^time", score)
    return _with_time(_ranked_rows(table, race_id, r"^time")) if table is not None else []


def parse_uci_ranking(html: str, year: int) -> list[dict]:
    """Season-end individual ranking from a '<year> UCI ProTour / World Ranking /
    World Tour' page: the Rank/Name/Points table under an 'Individual' heading."""
    def score(heading, cap):
        return 0 if "individual" in heading or "individual" in cap else None
    table = _pick_table(html, r"^points", score)
    if table is None:
        return []
    rows = _ranked_rows(table, f"uci-ranking_{year}", r"^points")
    for r in rows:
        txt = r.pop("value_text").replace(",", "")
        m = re.search(r"\d+(?:\.\d+)?", txt)
        r["points"] = float(m.group()) if m else None
        r["year"] = year
    return rows


# ---------------------------------------------------------------------------
# API client
# ---------------------------------------------------------------------------
class WikiCollector:
    def __init__(self, raw_dir: Path, offline: bool = False, refresh: bool = False,
                 delay_s: float = config.REQUEST_DELAY_S):
        raw_dir = Path(raw_dir)
        self.wp = CachedFetcher(raw_dir / "wikipedia", delay_s=delay_s, offline=offline, refresh=refresh)
        self.wd = CachedFetcher(raw_dir / "wikidata", delay_s=delay_s, offline=offline, refresh=refresh)
        self.missing: list[str] = []

    def page_html(self, title: str) -> str | None:
        return self.page(title)[1]

    def page(self, title: str) -> tuple[str | None, str | None]:
        """(title after redirects, html) or (None, None) when the page does not exist."""
        url = (f"{config.WIKIPEDIA_API}?action=parse&format=json&formatversion=2&redirects=1"
               f"&prop=text%7Crevid&maxlag=5&page={quote(title)}")
        try:
            data = json.loads(self.wp.get(url, title, ".json"))
        except FetchError as exc:
            log.warning("could not fetch %r: %s", title, exc)
            return None, None
        if "error" in data:
            self.missing.append(title)
            return None, None
        return data["parse"].get("title", title), data["parse"]["text"]

    def first_page(self, titles: list[str], year: int | None = None) -> tuple[str | None, str | None]:
        """First of several candidate titles that exists. With year, a page that
        redirects to an article not about that season (cancelled editions
        redirect to the race's main article) does not count."""
        for t in titles:
            resolved, html = self.page(t)
            if html and (year is None or (resolved or t).startswith(str(year))):
                return t, html
        return None, None

    # -- identifiers --------------------------------------------------------
    def resolve_titles(self, titles: list[str]) -> dict[str, dict]:
        """title -> {'canonical': title after redirects, 'qid': Wikidata id or None}."""
        out: dict[str, dict] = {}
        titles = sorted({t for t in titles if t})
        for i in range(0, len(titles), 50):
            batch = titles[i:i + 50]
            url = (f"{config.WIKIPEDIA_API}?action=query&format=json&formatversion=2&redirects=1"
                   f"&prop=pageprops&ppprop=wikibase_item&maxlag=5&titles={quote('|'.join(batch))}")
            key = f"pageprops_{i // 50:04d}_" + name_key("|".join(batch)[:60]) if batch else "empty"
            try:
                data = json.loads(self.wp.get(url, key, ".json"))
            except FetchError as exc:
                log.warning("pageprops batch failed: %s", exc)
                continue
            q = data.get("query", {})
            hop = {}
            for n in q.get("normalized", []):
                hop[n["from"]] = n["to"]
            for r in q.get("redirects", []):
                hop[r["from"]] = r["to"]
            pages = {p["title"]: p for p in q.get("pages", [])}
            for t in batch:
                cur, seen = t, set()
                while cur in hop and cur not in seen:
                    seen.add(cur)
                    cur = hop[cur]
                page = pages.get(cur, {})
                qid = (page.get("pageprops") or {}).get("wikibase_item")
                out[t] = {"canonical": cur if not page.get("missing") else None, "qid": qid}
        return out

    def wikidata_people(self, qids: list[str]) -> dict[str, dict]:
        """QID -> birthdate, height_m, weight_kg, wikidata_label."""
        out: dict[str, dict] = {}
        qids = sorted({q for q in qids if q})
        for i in range(0, len(qids), 50):
            batch = qids[i:i + 50]
            url = (f"{config.WIKIDATA_API}?action=wbgetentities&format=json&maxlag=5"
                   f"&props=claims%7Clabels&languages=en&ids={'%7C'.join(batch)}")
            try:
                data = json.loads(self.wd.get(url, f"entities_{batch[0]}_{batch[-1]}", ".json"))
            except FetchError as exc:
                log.warning("wikidata batch failed: %s", exc)
                continue
            for qid, ent in (data.get("entities") or {}).items():
                claims = ent.get("claims") or {}
                out[qid] = {
                    "birthdate_wd": _wd_date(claims.get("P569")),
                    "height_m": _wd_quantity(claims.get("P2048"), {"Q174728": 0.01, "Q11573": 1.0}),
                    "weight_kg": _wd_quantity(claims.get("P2067"), {"Q11570": 1.0}),
                    "wikidata_label": (ent.get("labels") or {}).get("en", {}).get("value"),
                }
        return out


def wikidata_coords(collector: "WikiCollector", qids: list[str]) -> dict[str, tuple[float, float]]:
    """QID -> (latitude, longitude) from Wikidata P625."""
    out: dict[str, tuple[float, float]] = {}
    qids = sorted({q for q in qids if q})
    for i in range(0, len(qids), 50):
        batch = qids[i:i + 50]
        url = (f"{config.WIKIDATA_API}?action=wbgetentities&format=json&maxlag=5"
               f"&props=claims&ids={'%7C'.join(batch)}")
        try:
            data = json.loads(collector.wd.get(url, f"places_{batch[0]}_{batch[-1]}", ".json"))
        except FetchError as exc:
            log.warning("wikidata places batch failed: %s", exc)
            continue
        for qid, ent in (data.get("entities") or {}).items():
            c = _best_claim((ent.get("claims") or {}).get("P625"))
            try:
                v = c["mainsnak"]["datavalue"]["value"]
                out[qid] = (float(v["latitude"]), float(v["longitude"]))
            except (TypeError, KeyError, ValueError):
                pass
    return out


def _best_claim(claims):
    if not claims:
        return None
    preferred = [c for c in claims if c.get("rank") == "preferred"]
    normal = [c for c in claims if c.get("rank") == "normal"]
    pool = preferred or normal
    return pool[0] if pool else None


def _wd_date(claims) -> str | None:
    c = _best_claim(claims)
    try:
        v = c["mainsnak"]["datavalue"]["value"]
        if v.get("precision", 0) < 11:  # year/month only
            return None
        return v["time"][1:11]
    except (TypeError, KeyError):
        return None


def _wd_quantity(claims, units: dict[str, float]) -> float | None:
    c = _best_claim(claims)
    try:
        v = c["mainsnak"]["datavalue"]["value"]
        factor = units.get(v["unit"].rsplit("/", 1)[-1])
        return round(float(v["amount"]) * factor, 3) if factor else None
    except (TypeError, KeyError, ValueError):
        return None
