"""
05 - Advanced analysis: aspect-based sentiment, drivers, benchmark, seasonality
==============================================================================
1. Aspect-Based Sentiment Analysis (ABSA): sentences mentioning an aspect
   (config.ASPECT_KEYWORDS) are scored with VADER. With synthetic data the
   result is checked against the known aspect polarities.
2. Rating drivers: linear regression of the star rating on "aspect praised" /
   "aspect criticised" indicators -> how many stars each one is worth.
3. Marketplace benchmark: rating, % 1-star, net aspect sentiment heatmap.
4. Seasonality: delivery complaints in the Oct-Nov festive-sale months vs the rest.
5. Reviewer behaviour: one-time vs repeat reviewers, helpful votes.
"""
from __future__ import annotations

import json
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from nltk import sent_tokenize
from sklearn.linear_model import LinearRegression
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

import config
from utils import ensure_nltk, get_logger, light_clean, save_fig, set_plot_style, set_seed

log = get_logger("05_advanced")
ASPECTS = list(config.ASPECT_KEYWORDS)
PATS = {a: re.compile(r"\b(" + "|".join(re.escape(k) for k in sorted(v, key=len, reverse=True)) + r")\b", re.I)
        for a, v in config.ASPECT_KEYWORDS.items()}
col = lambda a: "asp_" + re.sub(r"[^a-z]+", "_", a.lower()).strip("_")


def absa(texts: pd.Series) -> pd.DataFrame:
    vader = SentimentIntensityAnalyzer()
    recs = []
    for t in texts:
        sc = {}
        for s in sent_tokenize(t):
            hits = [a for a, p in PATS.items() if p.search(s)]
            if hits:
                c = vader.polarity_scores(s)["compound"]
                for a in hits:
                    sc.setdefault(a, []).append(c)
        recs.append({col(a): float(np.mean(v)) for a, v in sc.items()})
    return pd.DataFrame(recs, index=texts.index).reindex(columns=[col(a) for a in ASPECTS])


def main():
    set_seed(); set_plot_style(); ensure_nltk()
    df = pd.read_csv(config.SCORED_CSV, parse_dates=[config.DATE_COL])
    df["clean_text"] = (df.title.fillna("") + ". " + df.text).map(light_clean)
    A = absa(df.clean_text)
    df = pd.concat([df, A], axis=1)
    E, R = config.ENTITY_COL, config.RATING_COL
    ins = {"data_origin": "SYNTHETIC" if config.USING_SYNTHETIC else "scraped", "n": len(df),
           "mean_rating": float(df[R].mean()), "one_star_share": float((df[R] == 1).mean())}

    # 1. ABSA summary
    rows = []
    for a in ASPECTS:
        s = df[col(a)].dropna()
        rows.append({"aspect": a, "mention_rate": len(s) / len(df), "net_sentiment": (s >= .05).mean() - (s <= -.05).mean(),
                     "negative_share": (s <= -.05).mean(),
                     "avg_rating_when_negative": df.loc[df[col(a)] <= -.05, R].mean(),
                     "avg_rating_when_positive": df.loc[df[col(a)] >= .05, R].mean()})
    asp = pd.DataFrame(rows)
    asp["rating_gap"] = asp.avg_rating_when_positive - asp.avg_rating_when_negative

    if "synthetic_truth_aspects" in df.columns:          # validation only possible with synthetic data
        acc = []
        for a in ASPECTS:
            truth = df.synthetic_truth_aspects.fillna("").str.extract(re.escape(a) + r":([+-])")[0]
            m = truth.notna() & df[col(a)].notna() & (df[col(a)].abs() >= .05)
            if m.sum() > 20:
                pred = np.where(df.loc[m, col(a)] > 0, "+", "-")
                acc.append({"aspect": a, "absa_polarity_accuracy": float((pred == truth[m]).mean()),
                            "absa_recall_of_true_mentions": float((df.loc[truth.notna(), col(a)].notna()).mean())})
        asp = asp.merge(pd.DataFrame(acc), on="aspect", how="left")
    asp = asp.sort_values("mention_rate", ascending=False)
    asp.round(4).to_csv(config.REPORT_DIR / "absa_aspect_summary.csv", index=False)
    ins["absa"] = asp.round(3).to_dict("records")

    fig, ax = plt.subplots(figsize=(11, 6.5))
    ax.scatter(asp.mention_rate * 100, asp.net_sentiment * 100, s=asp.rating_gap.clip(lower=.1) * 260,
               c=asp.net_sentiment, cmap="RdYlGn", vmin=-.6, vmax=.6, edgecolor="k")
    for _, r in asp.iterrows():
        ax.annotate(r.aspect, (r.mention_rate * 100, r.net_sentiment * 100), xytext=(8, 5), textcoords="offset points")
    ax.axhline(0, c="grey", lw=.8)
    ax.set_xlabel("% of reviews mentioning"); ax.set_ylabel("Net sentiment (% positive - % negative mentions)")
    ax.set_title("Aspect-based sentiment (bubble = star gap between positive and negative mentions)")
    save_fig(fig, "05_absa_aspect_map")

    # 2. Drivers: stars ~ praised/criticised indicators
    X = pd.DataFrame({f"{a} +": (df[col(a)] >= .05).astype(int) for a in ASPECTS} |
                     {f"{a} -": (df[col(a)] <= -.05).astype(int) for a in ASPECTS})
    lr = LinearRegression().fit(X, df[R])
    drv = pd.DataFrame({"factor": X.columns, "stars_effect": lr.coef_, "share_of_reviews": X.mean().values})
    drv = drv[drv.share_of_reviews >= 0.01].sort_values("stars_effect")
    drv.round(4).to_csv(config.REPORT_DIR / "rating_drivers.csv", index=False)
    ins["drivers_r2"] = float(lr.score(X, df[R]))
    ins["drivers"] = drv.round(3).to_dict("records")
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(drv.factor, drv.stars_effect, color=np.where(drv.stars_effect > 0, "#2E7D5B", "#C4473A"))
    ax.axvline(0, c="k", lw=.8); ax.set_xlabel("Effect on star rating (linear regression coefficient)")
    ax.set_title(f"What moves the star rating? (R² = {ins['drivers_r2']:.2f})")
    save_fig(fig, "05_rating_drivers")

    # 3. Benchmark
    g = df.groupby(E)
    card = g.agg(reviews=(R, "size"), mean_rating=(R, "mean"), one_star_share=(R, lambda s: (s == 1).mean()),
                 five_star_share=(R, lambda s: (s == 5).mean()), mean_vader=("vader_compound", "mean")).round(3)
    for a in ASPECTS:
        card[a] = g[col(a)].apply(lambda s: ((s >= .05).sum() - (s <= -.05).sum()) / max(s.notna().sum(), 1)).round(3)
    card = card.sort_values("mean_rating", ascending=False)
    card.to_csv(config.REPORT_DIR / "marketplace_scorecard.csv")
    ins["scorecard"] = card.reset_index()[["company", "reviews", "mean_rating", "one_star_share"]].to_dict("records")
    fig, ax = plt.subplots(figsize=(13, 0.6 * len(card) + 2))
    sns.heatmap(card[ASPECTS] * 100, annot=True, fmt=".0f", cmap="RdYlGn", center=0, vmin=-80, vmax=80, ax=ax,
                cbar_kws={"label": "Net aspect sentiment"})
    ax.set_yticklabels([f"{i} ({r:.2f}★)" for i, r in zip(card.index, card.mean_rating)], rotation=0)
    ax.set_title("Marketplace benchmark - net sentiment by aspect (sorted by average rating)"); ax.set_ylabel("")
    save_fig(fig, "05_marketplace_benchmark")

    # 4. Seasonality of delivery complaints
    df["festive_season"] = df[config.DATE_COL].dt.month.isin([10, 11])
    deliv_neg = df[col("Delivery")] <= -.05
    seas = df.groupby("festive_season").apply(lambda x: pd.Series({
        "reviews": len(x), "delivery_negative_share": float((x[col("Delivery")] <= -.05).mean()),
        "mean_rating": float(x[R].mean())}), include_groups=False)
    seas.index = seas.index.map({True: "Oct-Nov (festive sales)", False: "Other months"})
    seas.round(4).to_csv(config.REPORT_DIR / "seasonality_delivery.csv")
    ins["seasonality"] = seas.round(3).to_dict("index")
    m = df.set_index(config.DATE_COL).sort_index()
    monthly = pd.DataFrame({"reviews": m.resample("MS").size(),
                            "delivery_complaints": deliv_neg.groupby(df[config.DATE_COL].dt.to_period("M").dt.to_timestamp()).sum()}).fillna(0)
    fig, ax = plt.subplots(figsize=(15, 4.8))
    ax.bar(monthly.index, monthly.reviews, width=25, color="#D3DEEB", label="All reviews")
    ax.plot(monthly.index, monthly.delivery_complaints, color="#C4473A", lw=2, label="Negative delivery mentions")
    ax.legend(); ax.set_title("Monthly reviews and delivery complaints"); ax.set_ylabel("Count")
    save_fig(fig, "05_delivery_seasonality")

    # 5. Reviewer behaviour
    df["reviewer_type"] = np.where(df.reviewer_review_count.fillna(1) > 1, "Repeat reviewer", "One-time reviewer")
    rb = df.groupby("reviewer_type").agg(reviews=(R, "size"), mean_rating=(R, "mean"),
                                         one_star_share=(R, lambda s: (s == 1).mean()), mean_helpful=("helpful_votes", "mean")).round(3)
    rb.to_csv(config.REPORT_DIR / "reviewer_behaviour.csv")
    ins["reviewer_behaviour"] = rb.to_dict("index")
    hv = df.groupby(R).helpful_votes.mean()
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    axes[0].bar(hv.index.astype(int).astype(str), hv.values, color="#6C8EBF"); axes[0].set_title("Helpful votes by rating")
    axes[0].set_xlabel("Stars"); axes[0].set_ylabel("Mean helpful votes")
    sns.barplot(data=df, x="reviewer_type", y=R, ax=axes[1], color="#A9C1E0"); axes[1].set_title("Average rating by reviewer type")
    axes[1].set_xlabel("")
    save_fig(fig, "05_reviewer_behaviour")

    df.drop(columns=["clean_text"]).to_csv(config.PROC_DIR / "reviews_final_with_aspects.csv", index=False)
    (config.REPORT_DIR / "insights.json").write_text(json.dumps(ins, indent=2, default=float))
    log.info("Advanced analysis complete.")


if __name__ == "__main__":
    main()
