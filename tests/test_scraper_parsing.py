"""Offline tests of the Beautiful Soup parsers against a sample page that copies the real
site's structure. Run:  python -m pytest -q"""
import importlib.util
import sys
from pathlib import Path

from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("scraper", ROOT / "src" / "01_scraper.py")
scraper = importlib.util.module_from_spec(spec); spec.loader.exec_module(scraper)
HTML = (ROOT / "tests" / "fixtures" / "smartcustomer_reviews_page.html").read_text()


def test_jsonld_parse_and_meta_join():
    rows = scraper.parse_page(HTML, "Myntra")
    assert [r["review_id"] for r in rows] == ["Myntra-293", "Myntra-288"]
    assert rows[0]["rating"] == 1.0 and rows[1]["rating"] == 4.0
    assert rows[0]["date"] == "2025-10-31"
    assert rows[0]["reviewer_country"] == "India"            # name is not captured
    assert rows[1]["reviewer_review_count"] == 7 and rows[1]["helpful_votes"] == 8
    assert "NAME" not in str(rows)


def test_html_fallback_without_jsonld():
    soup = BeautifulSoup(HTML, "html.parser")
    for s in soup.select("script"):
        s.decompose()
    rows = scraper.parse_page(str(soup), "Myntra")
    assert len(rows) == 2 and rows[0]["rating"] == 1.0 and rows[1]["date"] == "2025-09-02"
    assert "Aa Ww" not in rows[0]["text"]                    # hidden measuring paragraph ignored


def test_pagination():
    assert scraper.has_next(HTML, 1) is True
    assert scraper.has_next(HTML, 3) is False


if __name__ == "__main__":
    test_jsonld_parse_and_meta_join(); test_html_fallback_without_jsonld(); test_pagination(); print("ok")
