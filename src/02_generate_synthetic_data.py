"""
02 - Generate a SYNTHETIC marketplace review dataset
===================================================
!!!  Every review produced here is ARTIFICIAL.  !!!
It is not scraped, not written by real customers, and describes no real
company. Marketplaces are called "Marketplace A-F" so that no real brand is
described with invented reviews. Columns match 01_scraper.py exactly, so real
scraped data replaces this file with no code changes.

How it is generated (fixed seed)
--------------------------------
* each marketplace has a profile: volume, satisfaction level and the aspects
  customers tend to praise or criticise (delivery, returns, quality, ...)
* each review gets a latent satisfaction -> star rating (J-shaped: many 1s and
  5s, as on open review sites) -> 1-3 aspects, each with a polarity that
  usually, but not always, agrees with the rating (mixed reviews)
* sentences come from aspect phrase banks with slots (days, rupee amounts,
  order numbers); headlines, sarcasm, negations ("not bad") and short
  low-effort reviews add realism
* simulated festive-sale effect: more delivery complaints in Oct-Nov
* noise for the cleaning step: duplicates, empty texts, missing countries
* `synthetic_truth_aspects` records the aspect polarities used, so the
  aspect-based sentiment can be scored against known answers
"""
from __future__ import annotations

import random
from datetime import date, timedelta

import numpy as np
import pandas as pd

import config
from utils import get_logger

log = get_logger("02_synthetic")
rng = np.random.default_rng(config.RANDOM_SEED)
random.seed(config.RANDOM_SEED)
ASPECTS = list(config.ASPECT_KEYWORDS)

# name: (n reviews, beta(a,b) satisfaction, aspect weights in ASPECTS order, aspect "strengths" (+) / weaknesses (-))
PROFILES = {
    "Marketplace A": (900, (1.1, 1.6), [.22, .16, .14, .05, .14, .12, .08, .05, .04], {"Price & offers": .25, "Customer support": -.2}),
    "Marketplace B": (600, (0.9, 1.9), [.16, .14, .22, .14, .12, .12, .04, .04, .02], {"Price & offers": .3, "Product quality": -.3, "Authenticity": -.3}),
    "Marketplace C": (350, (1.6, 1.2), [.16, .10, .14, .22, .10, .14, .06, .08, .00], {"Authenticity": .3, "Packaging": .2}),
    "Marketplace D": (350, (1.2, 1.5), [.14, .24, .14, .04, .10, .10, .04, .04, .16], {"Returns & refunds": -.2, "Size & fit": -.15}),
    "Marketplace E": (250, (1.5, 1.2), [.20, .14, .18, .06, .12, .14, .06, .10, .00], {"Packaging": .2, "Delivery": .15}),
    "Marketplace F": (150, (1.3, 1.3), [.14, .20, .20, .08, .12, .10, .04, .04, .08], {"Product quality": .2}),
}

POS = {
    "Delivery": ["Delivery was quick, I got it in {d2} days.", "The order arrived before the promised date.",
                 "Delivery boy was polite and the tracking was accurate.", "Fast shipping even during the sale."],
    "Returns & refunds": ["Return pickup happened the next day and refund came in {d2} days.", "Exchange was smooth and hassle free.",
                          "Refund was credited to my account quickly.", "Easy returns, no questions asked."],
    "Product quality": ["The quality of the material is very good.", "Product is exactly as shown in the pictures.",
                        "Excellent build quality for the price.", "The fabric is soft and durable."],
    "Authenticity": ["All products were genuine and sealed.", "100% original products, I checked the batch codes.",
                     "Finally a site where I trust the products are authentic.", "Original brand items, no fake stuff."],
    "Customer support": ["Customer care resolved my issue in one call.", "The chat support agent was very helpful.",
                         "Support team called me back and fixed the problem.", "Very responsive customer service."],
    "Price & offers": ["Great discounts during the sale.", "Prices are lower than other sites.", "Good deals and coupon offers.",
                       "Value for money, I saved Rs {amt}."],
    "App & payment": ["The app is easy to use and payment via UPI was smooth.", "Checkout is quick and cash on delivery is available.",
                      "Website works well and I like the wishlist feature."],
    "Packaging": ["Packaging was neat and secure.", "Items were well packed in a sturdy box.", "Nice gift packaging."],
    "Size & fit": ["The size chart was accurate and it fits perfectly.", "Perfect fit, ordered my usual size.", "Fitting is great."],
}
NEG = {
    "Delivery": ["Delivery was delayed by {d} days without any update.", "The order shows delivered but I never received it.",
                 "Courier partner kept rescheduling the delivery.", "Tracking has not updated for a week."],
    "Returns & refunds": ["My return request was rejected for no reason.", "Refund of Rs {amt} still pending after {d} days.",
                          "Pickup was cancelled three times.", "They refused the exchange saying the product was used."],
    "Product quality": ["The product quality is very cheap and it broke in a week.", "Received a damaged item.",
                        "Material is nothing like the photos.", "Defective product, stopped working in {d2} days."],
    "Authenticity": ["I received a fake product with a wrong logo.", "The perfume smells like a duplicate.",
                     "Clearly a first copy, not original.", "Counterfeit item sold as genuine."],
    "Customer support": ["Customer care only gives copy-paste replies.", "Support agents disconnect the chat.",
                         "No one from customer service called back.", "Executives keep saying wait 48 hours."],
    "Price & offers": ["Prices were increased just before the sale.", "Coupon did not apply at checkout.",
                       "Same product is cheaper on other sites.", "Hidden charges added at payment."],
    "App & payment": ["The app keeps crashing at checkout.", "Payment failed but money was deducted from my UPI.",
                      "Cash on delivery option disappeared for my pincode."],
    "Packaging": ["Packaging was torn and the box was crushed.", "Items came in a plastic bag without any box.", "Poor packing, liquid leaked."],
    "Size & fit": ["The size is too small even though I ordered my usual size.", "Fitting is terrible, size chart is wrong.",
                   "Length is much shorter than mentioned."],
}
HEAD = {5: ["Excellent experience", "Highly recommended", "Very happy with my order", "Best shopping site", "Loved it"],
        4: ["Good overall", "Nice experience", "Satisfied", "Pretty good service", "Worth it"],
        3: ["Average experience", "Okay but could be better", "Mixed feelings", "Decent, some issues", "Not bad, not great"],
        2: ["Disappointed", "Poor experience", "Not satisfied", "Needs improvement", "Below average"],
        1: ["Worst experience ever", "Never ordering again", "Fraud and cheating", "Pathetic service", "Stay away", "Terrible"]}
OPEN = ["I ordered {item} last week.", "I have been shopping here for {y} years.", "Bought {item} during the sale.",
        "This was my first order from this site.", "Ordered {item} for my wife's birthday.", "Order number {ord}."]
CLOSE_POS = ["Will definitely order again.", "Keep it up!", "Highly recommend to everyone.", "Thank you!"]
CLOSE_NEG = ["Never ordering again.", "Totally disappointed.", "Please do something about it.", "Worst company ever!!",
             "I will raise a complaint with the consumer forum."]
CLOSE_MID = ["Overall it was okay.", "Hope they improve.", "Not bad, but not great either.", "Could be better."]
SARCASM = ["Wow, what an amazing service, waited {d} days for nothing.", "Great job, delivering an empty box. Brilliant!",
           "Thank you for teaching me patience, my refund is still pending."]
LOW_EFFORT = {5: ["Good", "Nice app", "Very good service", "Superb"], 4: ["Good", "Nice"], 3: ["Ok", "Average"],
              2: ["Not good", "Bad"], 1: ["Worst", "Fraud", "Very bad", "Pathetic"]}
ITEMS = ["a kurta", "running shoes", "a phone cover", "a lipstick", "earphones", "a saree", "a kids' toy", "a moisturiser",
         "jeans", "a mixer grinder", "a watch", "bedsheets"]


def fill(t):
    return t.format(d=int(rng.integers(4, 30)), d2=int(rng.integers(1, 5)), amt=int(rng.choice([199, 349, 499, 799, 1299, 2499])),
                    y=int(rng.integers(1, 9)), item=random.choice(ITEMS), ord="OD" + str(rng.integers(10**9, 10**10)))


def stars(sat: float) -> int:
    # J-shaped mapping with noise; ~5% of reviewers pick a rating that does not match their text
    if rng.random() < 0.05:
        return int(rng.integers(1, 6))
    x = sat + rng.normal(0, 0.16)
    return int(np.digitize(x, [0.28, 0.42, 0.58, 0.72]) + 1)


GENERIC_HEAD = ["My experience", "Review of my recent order", "About my order", "Read before you buy", "My two cents",
                "Delivery experience", "Product review", "Customer service experience", "Return experience"]


def headline(r: int) -> str:
    if rng.random() < 0.35:
        return random.choice(GENERIC_HEAD)
    rr = int(np.clip(r + rng.choice([-1, 0, 0, 0, 1]), 1, 5))     # headlines do not map 1:1 to stars
    return random.choice(HEAD[rr])


def review_date(aspects) -> date:
    start, end = date(2019, 1, 1), date(2026, 11, 30)
    if "Delivery" in aspects and rng.random() < 0.35:            # festive-sale scenario (Oct-Nov)
        y = int(rng.integers(2019, 2027))
        d = date(y, 10, 1) + timedelta(days=int(rng.integers(0, 61)))
        return min(d, end)
    return start + timedelta(days=int((end - start).days * rng.random() ** 0.7))


def main() -> pd.DataFrame:
    rows, k = [], 0
    for mp, (n, (a, b), w, bias) in PROFILES.items():
        w = np.array(w) / sum(w)
        for _ in range(n):
            sat = float(rng.beta(a, b))
            r = stars(sat)
            k += 1
            if rng.random() < 0.06:                              # short, low-effort reviews
                title, text, truth = headline(r), random.choice(LOW_EFFORT[r]), ""
            else:
                n_asp = int(rng.choice([1, 2, 3], p=[.35, .45, .20]))
                aspects = list(rng.choice(ASPECTS, size=n_asp, replace=False, p=w))
                parts, truth = ([fill(random.choice(OPEN))] if rng.random() < 0.6 else []), []
                for asp in aspects:
                    p_pos = np.clip(sat + bias.get(asp, 0) + rng.normal(0, 0.12), 0.03, 0.97)
                    if r == 3:
                        p_pos = 0.5 + bias.get(asp, 0)            # neutral reviews are typically mixed
                    pol = 1 if rng.random() < p_pos else -1
                    sent = fill(random.choice(POS[asp] if pol > 0 else NEG[asp]))
                    if pol > 0 and rng.random() < 0.08:          # negated phrasing
                        sent = random.choice(["Not bad at all, ", "No complaints, ", "Can't fault them, "]) + sent[0].lower() + sent[1:]
                    parts.append(sent)
                    truth.append(f"{asp}:{'+' if pol > 0 else '-'}")
                if r <= 2 and rng.random() < 0.06:
                    parts.append(fill(random.choice(SARCASM)))
                if rng.random() < 0.6:                           # closing line follows satisfaction, not the star value
                    sc = sat + rng.normal(0, 0.15)
                    parts.append(random.choice(CLOSE_POS if sc > 0.62 else CLOSE_NEG if sc < 0.38 else CLOSE_MID))
                title, text, truth = headline(r), " ".join(parts), "|".join(truth)
            asp_list = [t.split(":")[0] for t in truth.split("|")] if truth else []
            rows.append({"review_id": f"SYN-{k:05d}", "company": mp, "title": title, "text": text, "rating": float(r),
                         "date": review_date(asp_list).isoformat(),
                         "reviewer_country": ("India" if rng.random() < 0.93 else random.choice(["United States", "UAE", "United Kingdom"]))
                         if rng.random() > 0.05 else None,
                         "reviewer_review_count": int(rng.choice([1, 1, 1, 1, 2, 3, 5, 8, 12])),
                         "helpful_votes": int(rng.poisson(0.6 if r in (2, 3, 4) else 1.4)),
                         "url": None, "scraped_at_utc": None, "data_origin": "SYNTHETIC", "synthetic_truth_aspects": truth})
    df = pd.DataFrame(rows)
    dup = df.sample(frac=0.01, random_state=config.RANDOM_SEED)
    empty = df.sample(n=6, random_state=2).assign(text="", review_id=lambda x: x.review_id + "E")
    df = pd.concat([df, dup, empty]).sample(frac=1, random_state=config.RANDOM_SEED).reset_index(drop=True)
    df.to_csv(config.SYNTHETIC_CSV, index=False)
    log.info("SYNTHETIC dataset: %s rows -> %s", f"{len(df):,}", config.SYNTHETIC_CSV)
    return df


if __name__ == "__main__":
    main()
