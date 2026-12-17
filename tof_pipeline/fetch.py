"""Polite HTTP fetching with a permanent on-disk cache.

Every answer is downloaded once and stored under data/raw/. Re-running the
pipeline re-uses the cached copy, so runs are reproducible and resumable.
A manifest records what was fetched and when.
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import logging
import re
import time
from pathlib import Path

import requests

from . import config

log = logging.getLogger(__name__)


class FetchError(RuntimeError):
    pass


class CachedFetcher:
    def __init__(self, cache_dir: Path, delay_s: float = config.REQUEST_DELAY_S,
                 offline: bool = False, refresh: bool = False):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.delay_s = delay_s
        self.offline = offline      # never touch the network; cache only
        self.refresh = refresh      # ignore cache and re-download
        self._last_request = 0.0
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": config.USER_AGENT,
                                      "Accept-Encoding": "gzip"})
        self.manifest_path = self.cache_dir / "_manifest.csv"
        self.stats = {"cache_hits": 0, "downloads": 0, "failures": 0}

    @staticmethod
    def key_for(key: str, suffix: str) -> str:
        safe = re.sub(r"[^\w.-]+", "_", key.strip("/"))[:120]
        if len(key) > 120 or safe != key.replace(" ", "_"):
            safe += "_" + hashlib.md5(key.encode()).hexdigest()[:8]
        return f"{safe}{suffix}"

    def path_for(self, key: str, suffix: str = ".html") -> Path:
        return self.cache_dir / self.key_for(key, suffix)

    def _log_manifest(self, url: str, path: Path, status: str) -> None:
        new = not self.manifest_path.exists()
        with self.manifest_path.open("a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["fetched_at_utc", "url", "file", "status"])
            w.writerow([dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                        url, path.name, status])

    def get(self, url: str, key: str, suffix: str = ".html") -> str:
        """Return the text at `url`, from cache when available."""
        path = self.path_for(key, suffix)
        if path.exists() and not self.refresh:
            self.stats["cache_hits"] += 1
            return path.read_text(encoding="utf-8")
        if self.offline:
            raise FetchError(f"offline mode and not cached: {url}")

        last_exc: Exception | None = None
        for attempt in range(4):
            wait = self.delay_s - (time.monotonic() - self._last_request)
            if wait > 0:
                time.sleep(wait)
            try:
                self._last_request = time.monotonic()
                resp = self._session.get(url, timeout=config.REQUEST_TIMEOUT_S)
                if resp.status_code == 404:
                    self.stats["failures"] += 1
                    self._log_manifest(url, path, "404")
                    raise FetchError(f"404 Not Found: {url}")
                # Wikimedia asks clients to back off on 429 and on maxlag errors.
                if resp.status_code in (429, 503) or '"code":"maxlag"' in resp.text[:300]:
                    retry = float(resp.headers.get("Retry-After", 5 * (attempt + 1)))
                    log.warning("server busy, waiting %.0fs", retry)
                    time.sleep(retry)
                    last_exc = FetchError(f"HTTP {resp.status_code}")
                    continue
                resp.raise_for_status()
                text = resp.text
                path.write_text(text, encoding="utf-8")
                self.stats["downloads"] += 1
                self._log_manifest(url, path, "ok")
                return text
            except FetchError:
                raise
            except requests.RequestException as exc:
                last_exc = exc
                time.sleep(self.delay_s * (2 ** attempt))
        self.stats["failures"] += 1
        self._log_manifest(url, path, f"failed: {last_exc}")
        raise FetchError(str(last_exc))
