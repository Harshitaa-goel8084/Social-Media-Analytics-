# 🛒 E-commerce Customer Experience: What Drives 1-Star vs 5-Star Marketplace Reviews?
### Beautiful Soup web scraping + sentiment and aspect analysis of Indian marketplace reviews (SmartCustomer, formerly Sitejabber)

> ⚠️ **SYNTHETIC DATA NOTICE**: the dataset shipped here (`data/raw/synthetic_reviews.csv`) is **artificially generated** by `src/02_generate_synthetic_data.py`. It is **not** scraped and contains **no real customer reviews**. Marketplaces are named *Marketplace A–F* so that no real brand is described with invented reviews. All charts are stamped "SYNTHETIC DATA". Run the scraper to analyse real data: the pipeline switches automatically.

## Business problem
Online marketplaces compete on price, delivery and trust. Average star ratings hide *why* customers are unhappy.
**Questions:**
1. Which aspects (delivery, returns, quality, authenticity, support, price, app, packaging, size) push reviews to 1 star or 5 stars?
2. How do marketplaces compare aspect by aspect?
3. Do festive sales hurt delivery sentiment?
4. Which sentiment method can be trusted for monitoring?

## Data source and scraper
| | |
|---|---|
| Website | [SmartCustomer](https://www.smartcustomer.com) (sitejabber.com redirects there) |
| Marketplaces configured | Flipkart (~991 reviews), Snapdeal (~793), Nykaa (~260), Myntra (~160), FirstCry (~160), Meesho (~118), Amazon India (~114), Ajio (~31): counts as shown on the site in Dec 2026 |
| Pages | `/reviews/<domain>` and `?page=<n>` (20 reviews per page) |
| Fields | review_id, company, title, text, rating (1–5), date, reviewer country, reviewer review count, helpful votes, URL |
| Not collected | reviewer names and profile links |
| robots.txt | `/reviews/` pages are allowed; `Crawl-delay: 1` (checked Dec 2026). The scraper re-checks every URL and waits 3 s |

**How `src/01_scraper.py` works:** it reads each page's schema.org **JSON-LD** block (`<script type="application/ld+json">`, which holds headline, full review text, rating and date) with Beautiful Soup + `json`. It then joins country, review count and helpful votes from the `div.review-item` HTML. If the JSON-LD is missing, it falls back to the HTML (`a.title`, `[data-rating]`, `p.break-words`). Pagination stops at the last page or at `--max-pages`. `PoliteSession` (`src/scraper_base.py`) handles robots.txt, delays, retries and back-off. The selectors come from the live page structure (inspected December 2026). `tests/` checks them, including the HTML fallback, against a sample page that copies that structure with placeholder text.

**Before scraping:** read the site's Terms of Use and use the data for academic, non-commercial work only. Don't republish full reviews.

## Synthetic dataset
2,632 rows (2,513 after cleaning) with the scraper's columns. Each review has a latent satisfaction, which sets a J-shaped star rating (many 1s), and 1–3 aspects whose polarity usually agrees with the stars. Mixed 3-star reviews, sarcasm, negated praise ("not bad at all"), headlines that don't map 1:1 to stars, low-effort one-word reviews, ~5% rating/text mismatch, a festive-season delivery effect, duplicates, empty texts and missing countries make it realistic. `synthetic_truth_aspects` stores the true aspect polarities, so the aspect analysis can be scored.

## Methodology
`03` cleaning, light and full NLP preprocessing, EDA and word clouds → `04` TextBlob / VADER / AFINN vs the star label, plus TF-IDF + Logistic Regression (Naive Bayes baseline). Stars are mapped 1–2 Negative, 3 Neutral, 4–5 Positive. This is a **proxy label**: stratified 80/20 split, TF-IDF inside the pipeline, CV on train only → `05` aspect-based sentiment, star-rating drivers, marketplace benchmark, seasonality and reviewer behaviour.

## Results (synthetic run, illustrative only)
Full write-up in [`docs/insights.md`](docs/insights.md).
| Method (test n = 503) | Accuracy | Macro-F1 |
|---|---|---|
| Logistic Regression (TF-IDF) | 0.767 | 0.726 |
| Naive Bayes (TF-IDF) | 0.763 | 0.685 |
| TextBlob | 0.598 | 0.524 |
| VADER | 0.590 | 0.479 |
| AFINN | 0.571 | 0.487 |

* VADER calls **32% of the 1–2 star reviews** positive.
* Aspect polarity accuracy is 97–100% for delivery, returns, quality, packaging and size, but only 54% for support and price.
* Festive months: 9.9% of reviews have negative delivery mentions, against 5.5% in other months.

## How to run
```bash
pip install -r requirements.txt
python run_all.py                                   # synthetic → all outputs (about 1 minute)
python -m pytest -q                                 # offline parser + session tests
python src/01_scraper.py --companies Flipkart Myntra Nykaa --max-pages 10    # real data
python run_all.py                                   # now uses data/raw/scraped_reviews.csv
```
Notebook: `notebooks/ecommerce_reviews_analysis.ipynb` (already run). Force a source with `DATA_MODE=synthetic|scraped`.

## Structure
```
ecommerce-reviews-sentiment/
├── src/  config.py, utils.py, scraper_base.py, 01_scraper.py, 02_generate_synthetic_data.py,
│         03_preprocess_eda.py, 04_sentiment_models.py, 05_advanced_analysis.py
├── tests/  test_scraper_parsing.py, test_polite_session.py, fixtures/smartcustomer_reviews_page.html
├── data/raw, data/processed, outputs/figures, outputs/reports, notebooks/, docs/insights.md
```

## Limitations
Synthetic text comes from templates, so it is more regular than real reviews. Open review sites over-represent angry customers. Stars are proxy labels. Keyword aspects miss implicit mentions. The site's HTML can change; re-check the selectors if a run returns 0 rows.

## Upload to GitHub
```bash
git init && git add . && git commit -m "E-commerce review scraping + sentiment analysis"
git branch -M main && git remote add origin https://github.com/<your-username>/ecommerce-reviews-sentiment.git && git push -u origin main
```
