"""
Run the whole project.

    python run_all.py              # synthetic data (or scraped data if data/raw/scraped_*.csv exists)
    python run_all.py --scrape     # run the Beautiful Soup scraper first (needs internet), then analyse real data
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scrape", action="store_true", help="run src/01_scraper.py first")
    args = ap.parse_args()
    steps = (["01_scraper.py"] if args.scrape else []) + ["02_generate_synthetic_data.py", "03_preprocess_eda.py",
                                                         "04_sentiment_models.py", "05_advanced_analysis.py"]
    t0 = time.time()
    for s in steps:
        print(f"\n{'=' * 60}\n>>> {s}\n{'=' * 60}", flush=True)
        r = subprocess.run([sys.executable, str(ROOT / "src" / s)], cwd=ROOT)
        if r.returncode != 0:
            sys.exit(f"{s} failed - see the error above.")
    import config  # noqa: E402  (re-read after scraping)
    print(f"\nDone in {time.time() - t0:.0f}s. Data used: {config.input_csv().name} "
          f"({'SYNTHETIC' if config.input_csv().name.startswith('synthetic') else 'scraped'})")
