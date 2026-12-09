"""
Polite, robots.txt-aware HTTP session used by 01_scraper.py.

* checks robots.txt before every URL and refuses disallowed paths
* waits between requests (max of our own delay and the site's Crawl-delay)
* retries on timeouts, 429 and 5xx with exponential back-off
* identifies itself with a descriptive User-Agent (edit config.USER_AGENT)

Before running a scraper, also read the website's Terms of Use. robots.txt says
what crawlers may access; the terms may add conditions (e.g. non-commercial use
only). If in doubt, ask the site owner.
"""
from __future__ import annotations

import time
import urllib.robotparser
from urllib.parse import urljoin, urlparse

import requests

import config
from utils import get_logger

log = get_logger("scraper")


class RobotsDisallowed(Exception):
    pass


class PoliteSession:
    def __init__(self, base_url: str, delay: float = config.REQUEST_DELAY_SEC, max_retries: int = 4,
                 timeout: int = 30, user_agent: str = config.USER_AGENT):
        self.base_url = base_url.rstrip("/")
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": user_agent, "Accept-Language": "en-IN,en;q=0.9"})
        self.max_retries, self.timeout = max_retries, timeout
        self.robots = urllib.robotparser.RobotFileParser()
        self.robots.set_url(urljoin(self.base_url + "/", "robots.txt"))
        try:
            resp = self.session.get(self.robots.url, timeout=timeout)
            self.robots.parse(resp.text.splitlines() if resp.ok else [])
            log.info("robots.txt loaded from %s (HTTP %s)", self.robots.url, resp.status_code)
        except requests.RequestException as err:
            # Be conservative: if robots.txt cannot be read, do not crawl.
            raise RuntimeError(f"Could not read robots.txt ({err}); stopping to be safe.") from err
        crawl_delay = self.robots.crawl_delay(user_agent) or self.robots.crawl_delay("*") or 0
        self.delay = max(delay, float(crawl_delay))
        self._last = 0.0
        log.info("Delay between requests: %.1fs", self.delay)

    def allowed(self, url: str) -> bool:
        return self.robots.can_fetch(self.session.headers["User-Agent"], url)

    def get(self, url: str) -> str | None:
        url = urljoin(self.base_url + "/", url)
        if urlparse(url).netloc != urlparse(self.base_url).netloc:
            log.warning("Skipping off-site URL %s", url)
            return None
        if not self.allowed(url):
            raise RobotsDisallowed(f"robots.txt disallows {url}")
        for attempt in range(1, self.max_retries + 1):
            wait = self.delay - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            try:
                r = self.session.get(url, timeout=self.timeout)
            except requests.RequestException as err:
                log.warning("Attempt %d failed for %s: %s", attempt, url, err)
                time.sleep(2 ** attempt)
                continue
            if r.status_code == 200:
                return r.text
            if r.status_code == 404:
                log.warning("404 Not Found: %s", url)
                return None
            if r.status_code in (429, 500, 502, 503, 504):
                retry_after = r.headers.get("Retry-After")
                pause = int(retry_after) if (retry_after or "").isdigit() else 2 ** (attempt + 1)
                log.warning("HTTP %s for %s - waiting %ss", r.status_code, url, pause)
                time.sleep(pause)
                continue
            if r.status_code == 403:
                log.error("HTTP 403 for %s - the site is refusing automated access. Stopping.", url)
                return None
            log.warning("HTTP %s for %s", r.status_code, url)
            return None
        log.error("Giving up on %s after %d attempts", url, self.max_retries)
        return None


def save_outputs(df, csv_path, meta: dict, meta_path) -> None:
    import json
    df.to_csv(csv_path, index=False)
    try:
        df.to_excel(csv_path.with_suffix(".xlsx"), index=False)
    except Exception as err:  # openpyxl missing or very long cells
        log.warning("Excel export skipped: %s", err)
    meta_path.write_text(json.dumps(meta, indent=2, default=str))
    log.info("Saved %s rows -> %s (+ .xlsx)", f"{len(df):,}", csv_path)
