"""
Configuration - Indian e-commerce marketplace reviews (SmartCustomer, formerly Sitejabber)
"""
import os
from pathlib import Path

PROJECT_TITLE = "E-commerce Customer Experience: What Drives 1-Star vs 5-Star Marketplace Reviews?"
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR, PROC_DIR = ROOT / "data" / "raw", ROOT / "data" / "processed"
FIG_DIR, REPORT_DIR = ROOT / "outputs" / "figures", ROOT / "outputs" / "reports"
for d in (RAW_DIR, PROC_DIR, FIG_DIR, REPORT_DIR):
    d.mkdir(parents=True, exist_ok=True)

SCRAPED_CSV = RAW_DIR / "scraped_reviews.csv"
SYNTHETIC_CSV = RAW_DIR / "synthetic_reviews.csv"
CLEAN_CSV = PROC_DIR / "reviews_clean.csv"
SCORED_CSV = PROC_DIR / "reviews_sentiment_scored.csv"
DATA_MODE = os.environ.get("DATA_MODE", "auto")


def input_csv() -> Path:
    if DATA_MODE == "scraped" or (DATA_MODE == "auto" and SCRAPED_CSV.exists()):
        return SCRAPED_CSV
    return SYNTHETIC_CSV


USING_SYNTHETIC = input_csv() == SYNTHETIC_CSV

# ---------------------------------------------------------------- scraping
# sitejabber.com now redirects to smartcustomer.com (same site, same robots.txt rules; Crawl-delay: 1)
BASE_URL = "https://www.smartcustomer.com"
# Review counts shown on the site in December 2026, for planning
COMPANIES = {
    "Flipkart": "flipkart.com",        # ~991 reviews
    "Snapdeal": "snapdeal.com",        # ~793
    "Nykaa": "nykaa.com",              # ~260
    "Myntra": "myntra.com",            # ~160
    "FirstCry": "firstcry.com",        # ~160
    "Meesho": "meesho.com",            # ~118
    "Amazon India": "amazon.in",       # ~114
    "Ajio": "ajio.com",                # ~31
}
USER_AGENT = "SMA-student-research-scraper/1.0 (academic project; contact: your-email@example.com)"
REQUEST_DELAY_SEC = 3.0
MAX_PAGES_PER_COMPANY = 60          # 20 reviews per page

# ---------------------------------------------------------------- columns
ITEM_NAME, ENTITY_COL, ENTITY_LABEL = "review", "company", "Marketplace"
ID_COL, TITLE_COL, TEXT_COL, DATE_COL = "review_id", "title", "text", "date"
RATING_COL, RATING_MIN, RATING_MAX = "rating", 1, 5
RATING_NEG_MAX, RATING_NEU_MAX = 2, 3          # 1-2 Negative, 3 Neutral, 4-5 Positive
INCLUDE_TITLE_IN_TEXT = True
REQUIRED_COLUMNS = ["review_id", "company", "title", "text", "rating", "date"]
CATEGORICAL_COLS = ["reviewer_country"]
DOMAIN_STOPWORDS = ["also", "would", "get", "got", "one", "us", "even", "really", "app"]

RANDOM_SEED = 42
LABELS = ["Negative", "Neutral", "Positive"]
SENTIMENT_COLORS = {"Positive": "#2E7D5B", "Neutral": "#9AA0A6", "Negative": "#C4473A"}

ASPECT_KEYWORDS = {
    "Delivery": ["delivery", "delivered", "courier", "shipping", "shipped", "late", "delay", "tracking", "dispatch"],
    "Returns & refunds": ["return", "returns", "refund", "refunded", "replacement", "exchange", "pickup"],
    "Product quality": ["quality", "material", "fabric", "defective", "damaged", "broken", "durable", "cheap quality"],
    "Authenticity": ["fake", "original", "genuine", "authentic", "duplicate", "counterfeit", "first copy"],
    "Customer support": ["customer care", "customer service", "support", "executive", "chat", "helpline", "agent"],
    "Price & offers": ["price", "prices", "discount", "offer", "offers", "sale", "deal", "deals", "cheap", "expensive", "coupon"],
    "App & payment": ["app", "website", "payment", "cod", "cash on delivery", "upi", "checkout", "wallet"],
    "Packaging": ["packaging", "packed", "package", "box", "packing"],
    "Size & fit": ["size", "fit", "fitting", "sizes", "small", "large", "length"],
}
