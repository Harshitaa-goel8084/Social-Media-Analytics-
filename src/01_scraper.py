"""
01 - Beautiful Soup scraper for SmartCustomer (formerly Sitejabber) marketplace reviews
=======================================================================================
Collects reviews of the Indian marketplaces listed in config.COMPANIES.

Page structure (inspected in a browser, December 2026)
------------------------------------------------------
Review page   https://www.smartcustomer.com/reviews/<domain>            (page 1)
              https://www.smartcustomer.com/reviews/<domain>?page=<n>   (20 reviews per page)
  <script type="application/ld+json">  schema.org Organization with "review": [
        {headline, reviewBody, datePublished, url "...#<id>", reviewRating.ratingValue, author}, ...]
  div.review-item                       one review in the HTML
    a.title[href*="#"]                  headline, anchor = review id
    div[data-rating]                    star rating, e.g. data-rating="1.0"
    "India · 7 reviews · 8 helpful votes" reviewer country and activity
    p.break-words                       review text (visually clamped, full text in the HTML)

The scraper reads the JSON-LD block first (structured, complete text) and
adds country / helpful votes from the HTML. If the JSON-LD is missing, it
falls back to parsing div.review-item.

Ethics and compliance
---------------------
* robots.txt allows /reviews/ pages (including ?page=N) and sets Crawl-delay: 1.
  The scraper checks every URL and waits 3 s by default.
* Read the site's Terms of Use before running. Use the data for academic,
  non-commercial work, and do not republish full reviews.
* Reviewer names and profile links are NOT collected (country only).

Usage
-----
    python src/01_scraper.py                                   # all configured marketplaces
    python src/01_scraper.py --companies Flipkart Myntra --max-pages 5
    python src/01_scraper.py --test-fixtures                   # parse the saved sample page offline
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone

import pandas as pd
from bs4 import BeautifulSoup

import config
from scraper_base import PoliteSession, RobotsDisallowed, save_outputs
from utils import get_logger

log = get_logger("01_scraper")
META_RE = re.compile(r"^\s*(?P<country>[A-Za-z][A-Za-z .'&()-]*?)?\s*(?P<n>\d+)\s+reviews?\s+(?P<h>\d+)\s+helpful", re.I)


def _anchor(url: str) -> str | None:
    return url.split("#", 1)[1] if url and "#" in url else None


def parse_html_meta(soup: BeautifulSoup) -> dict:
    """review anchor id -> {country, reviewer_review_count, helpful_votes} from div.review-item blocks."""
    out = {}
    for item in soup.select("div.review-item"):
        a = item.select_one('a.title[href*="#"]')
        if not a:
            continue
        info = {"reviewer_country": None, "reviewer_review_count": None, "helpful_votes": None}
        # The innermost (shortest) div matching "Country N reviews N helpful" holds only the meta line;
        # outer divs also contain the reviewer's name, which we do not collect.
        matches = [(len(t), m) for t, m in ((d.get_text(" ", strip=True), None) for d in item.find_all("div"))
                   for m in [META_RE.match(t)] if m]
        if matches:
            m = min(matches, key=lambda x: x[0])[1]
            info = {"reviewer_country": (m.group("country") or "").strip() or None,
                    "reviewer_review_count": int(m.group("n")), "helpful_votes": int(m.group("h"))}
        out[_anchor(a["href"])] = info
    return out


def parse_html_reviews(soup: BeautifulSoup) -> list[dict]:
    """Fallback when there is no JSON-LD: read the visible review blocks."""
    rows = []
    for item in soup.select("div.review-item"):
        a = item.select_one('a.title[href*="#"]')
        star = item.select_one("[data-rating]")
        if not a:
            continue
        date_txt = next((d.get_text(strip=True) for d in item.find_all("div")
                         if re.fullmatch(r"[A-Z][a-z]+ \d{1,2}, \d{4}", d.get_text(strip=True))), None)
        rows.append({"anchor": _anchor(a["href"]), "url": a["href"], "title": a.get_text(" ", strip=True),
                     "rating": float(star["data-rating"]) if star else None,
                     "date": datetime.strptime(date_txt, "%B %d, %Y").date().isoformat() if date_txt else None,
                     "text": " ".join(p.get_text(" ", strip=True) for p in item.select("p.break-words")
                                      if p.get("aria-hidden") != "true")})
    return rows


def parse_page(html: str, company: str) -> list[dict]:
    soup = BeautifulSoup(html, "html.parser")
    reviews = []
    for s in soup.select('script[type="application/ld+json"]'):
        try:
            data = json.loads(s.string or "")
        except json.JSONDecodeError:
            continue
        for obj in (data if isinstance(data, list) else [data]):
            for r in obj.get("review", []) if isinstance(obj, dict) else []:
                reviews.append({"anchor": _anchor(r.get("url", "")), "url": r.get("url"), "title": r.get("headline"),
                                "text": r.get("reviewBody"), "date": r.get("datePublished"),
                                "rating": float(r.get("reviewRating", {}).get("ratingValue") or "nan")})
    if not reviews:
        reviews = parse_html_reviews(soup)
    meta = parse_html_meta(soup)
    rows = []
    for r in reviews:
        if not r.get("text"):
            continue
        rows.append({"review_id": f"{company.replace(' ', '')}-{r['anchor']}", "company": company,
                     "title": r.get("title"), "text": r["text"], "rating": r.get("rating"), "date": r.get("date"),
                     **meta.get(r["anchor"], {"reviewer_country": None, "reviewer_review_count": None, "helpful_votes": None}),
                     "url": r.get("url")})
    return rows


def has_next(html: str, page: int) -> bool:
    soup = BeautifulSoup(html, "html.parser")
    return any(a["href"].endswith(f"page={page + 1}") for a in soup.select("a[href]"))


def scrape(companies, max_pages) -> pd.DataFrame:
    sess = PoliteSession(config.BASE_URL)
    out, failed = [], []
    for name in companies:
        slug = config.COMPANIES[name]
        for page in range(1, max_pages + 1):
            url = f"/reviews/{slug}" + (f"?page={page}" if page > 1 else "")
            try:
                html = sess.get(url)
            except RobotsDisallowed as err:
                log.error(str(err)); break
            if not html:
                failed.append(url); break
            rows = parse_page(html, name)
            log.info("%s page %d: %d reviews", name, page, len(rows))
            out.extend(rows)
            if not rows or not has_next(html, page):
                break
    df = pd.DataFrame(out)
    if df.empty:
        return df
    df["scraped_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    df["data_origin"] = "scraped"
    n0 = len(df)
    df = df.drop_duplicates("review_id")
    log.info("Collected %d reviews (%d duplicates removed, %d failed pages)", len(df), n0 - len(df), len(failed))
    df.attrs["failed"] = failed
    return df


def test_fixtures():
    html = (config.ROOT / "tests" / "fixtures" / "smartcustomer_reviews_page.html").read_text()
    rows = parse_page(html, "Myntra")
    print(pd.DataFrame(rows).to_string())
    print("has next page:", has_next(html, 1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--companies", nargs="+", default=list(config.COMPANIES), choices=list(config.COMPANIES))
    ap.add_argument("--max-pages", type=int, default=config.MAX_PAGES_PER_COMPANY)
    ap.add_argument("--test-fixtures", action="store_true")
    a = ap.parse_args()
    if a.test_fixtures:
        test_fixtures()
    else:
        data = scrape(a.companies, a.max_pages)
        if data.empty:
            log.error("No reviews collected - check the connection and the page structure.")
        else:
            cols = ["review_id", "company", "title", "text", "rating", "date", "reviewer_country",
                    "reviewer_review_count", "helpful_votes", "url", "scraped_at_utc", "data_origin"]
            save_outputs(data[cols], config.SCRAPED_CSV, {"source": config.BASE_URL, "companies": a.companies,
                                                          "rows": len(data), "failed_pages": data.attrs.get("failed", [])},
                         config.RAW_DIR / "scrape_log.json")
