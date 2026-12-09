"""Offline tests for the polite HTTP session (robots.txt, retries) using a fake HTTP layer."""
import sys
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import scraper_base  # noqa: E402


class FakeResp:
    def __init__(self, code, text="", headers=None):
        self.status_code, self.text, self.headers, self.ok = code, text, headers or {}, code == 200


def make_session(responses):
    robots = FakeResp(200, "User-agent: *\nDisallow: /private\nCrawl-delay: 0\n")
    seq = iter([robots] + responses)
    with mock.patch("requests.Session.get", side_effect=lambda *a, **k: next(seq)):
        s = scraper_base.PoliteSession("https://example.com", delay=0)
    s.session.get = mock.Mock(side_effect=lambda *a, **k: next(seq))
    return s


def test_robots_disallow():
    s = make_session([])
    try:
        s.get("/private/page")
        assert False, "should have raised"
    except scraper_base.RobotsDisallowed:
        pass


def test_retry_then_success():
    with mock.patch("time.sleep"):
        s = make_session([FakeResp(503), FakeResp(200, "<html>ok</html>")])
        assert s.get("/public") == "<html>ok</html>"


def test_404_returns_none_and_offsite_skipped():
    s = make_session([FakeResp(404)])
    assert s.get("/missing") is None
    assert s.get("https://other-site.com/x") is None


if __name__ == "__main__":
    test_robots_disallow(); test_retry_then_success(); test_404_returns_none_and_offsite_skipped(); print("ok")
