"""
03 - Preprocessing and exploratory data analysis
================================================
Reads the scraped CSV (data/raw/scraped_*.csv) if it exists, otherwise the
SYNTHETIC dataset made by 02_generate_synthetic_data.py, then:

* missing values, duplicates, date parsing, rating checks
* clean_text (light cleaning: for lexicons) and processed_text (full NLP
  pipeline: lower-case, contractions, emoticons, tokenisation, negation
  marking, stopword removal, lemmatisation: for TF-IDF and word clouds)
* EDA charts -> outputs/figures/03_*.png, summary -> outputs/reports/eda_summary.json
"""
from __future__ import annotations

import json
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import config
from utils import ensure_nltk, full_preprocess, get_logger, light_clean, palette, save_fig, set_plot_style, set_seed

log = get_logger("03_preprocess_eda")


def rating_label(r):
    if pd.isna(r):
        return np.nan
    return "Negative" if r <= config.RATING_NEG_MAX else "Neutral" if r <= config.RATING_NEU_MAX else "Positive"


def preprocess() -> tuple[pd.DataFrame, dict]:
    src = config.input_csv()
    df = pd.read_csv(src)
    log.info("Input: %s (%s rows) - %s", src.name, f"{len(df):,}", "SYNTHETIC" if config.USING_SYNTHETIC else "SCRAPED")
    missing = [c for c in config.REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Input is missing required columns: {missing}")
    s = {"input_file": src.name, "data_origin": "synthetic" if config.USING_SYNTHETIC else "scraped",
         "input_rows": int(len(df))}

    txt = config.TEXT_COL
    empty = df[txt].fillna("").str.strip().str.len() < 5
    s["dropped_empty_or_under_5_chars"] = int(empty.sum())
    df = df[~empty].copy()
    n0 = len(df)
    df = df.drop_duplicates(subset=[config.ID_COL])
    # Same long text posted twice for the same company = duplicate/spam. Short generic texts
    # ("Very bad", "Superb") are legitimately identical across different customers, so they are kept.
    df["_norm"] = df[txt].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    long_text = df["_norm"].str.split().str.len() >= 6
    dup_text = df.duplicated(subset=["_norm", config.ENTITY_COL]) & long_text
    df = df[~dup_text].drop(columns="_norm")
    s["dropped_duplicates"] = int(n0 - len(df))

    df[config.DATE_COL] = pd.to_datetime(df[config.DATE_COL], errors="coerce")
    s["missing_dates"] = int(df[config.DATE_COL].isna().sum())
    df["year_month"] = df[config.DATE_COL].dt.to_period("M").astype(str).replace("NaT", np.nan)
    if config.RATING_COL:
        df[config.RATING_COL] = pd.to_numeric(df[config.RATING_COL], errors="coerce")
        out_of_range = ~df[config.RATING_COL].between(config.RATING_MIN, config.RATING_MAX) & df[config.RATING_COL].notna()
        df.loc[out_of_range, config.RATING_COL] = np.nan
        s["invalid_ratings_set_missing"] = int(out_of_range.sum())
        df["rating_sentiment"] = df[config.RATING_COL].map(rating_label)
    for c in config.CATEGORICAL_COLS:
        if c in df.columns:
            df[c] = df[c].fillna("Unknown")

    df["clean_text"] = (df[config.TITLE_COL].fillna("") + ". " + df[txt]).map(light_clean) \
        if config.TITLE_COL and config.INCLUDE_TITLE_IN_TEXT else df[txt].map(light_clean)
    log.info("Full NLP preprocessing ...")
    df["processed_text"] = df["clean_text"].map(full_preprocess)
    df["word_count"] = df["clean_text"].str.split().str.len()
    df = df[df["processed_text"].str.len() > 0].reset_index(drop=True)
    s["clean_rows"] = int(len(df))
    s["date_range"] = [str(df[config.DATE_COL].min().date()), str(df[config.DATE_COL].max().date())]
    s["entities"] = df[config.ENTITY_COL].value_counts().to_dict()
    return df, s


def examples(df: pd.DataFrame) -> None:
    rows, md = [], ["# Before-and-after preprocessing examples", ""]
    sample = df.sample(3, random_state=config.RANDOM_SEED)
    for _, r in sample.iterrows():
        out, steps = full_preprocess(r["clean_text"], return_steps=True)
        rows.append({"id": r[config.ID_COL], "before": r[config.TEXT_COL], "after": out})
        md += [f"## {r[config.ID_COL]}", "", f"**Before:** {r[config.TEXT_COL]}", "",
               f"**Tokens:** `{steps['tokens']}`", "",
               f"**Negation marked, stopwords removed:** `{steps['negation_marked_no_stopwords']}`", "",
               f"**After (lemmatised):** {out}", ""]
    pd.DataFrame(rows).to_csv(config.REPORT_DIR / "preprocessing_examples.csv", index=False)
    (config.REPORT_DIR / "preprocessing_examples.md").write_text("\n".join(md))


def eda(df: pd.DataFrame, s: dict) -> dict:
    from wordcloud import WordCloud
    set_plot_style()
    E = config.ENTITY_COL

    # Volume by entity + length
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    vc = df[E].value_counts()
    sns.barplot(x=vc.values, y=vc.index, ax=axes[0], color="#3B6EA8")
    axes[0].set_title(f"{config.ITEM_NAME.title()}s by {config.ENTITY_LABEL.lower()}"); axes[0].set_xlabel("Count"); axes[0].set_ylabel("")
    sns.histplot(df.word_count.clip(upper=df.word_count.quantile(0.99)), bins=40, ax=axes[1], color="#6C8EBF")
    axes[1].set_title(f"{config.ITEM_NAME.title()} length"); axes[1].set_xlabel("Words")
    save_fig(fig, "03_volume_and_length")
    s["median_words"] = float(df.word_count.median())

    # Ratings
    if config.RATING_COL:
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        rc = df[config.RATING_COL].round().value_counts().sort_index()
        cols = [config.SENTIMENT_COLORS[rating_label(r)] for r in rc.index]
        axes[0].bar(rc.index.astype(int).astype(str), rc.values, color=cols)
        axes[0].set_title("Rating distribution (colour = sentiment band)"); axes[0].set_xlabel("Rating"); axes[0].set_ylabel("Count")
        ct = pd.crosstab(df[E], df.rating_sentiment, normalize="index")[config.LABELS] * 100
        ct.sort_values("Positive").plot(kind="barh", stacked=True, ax=axes[1], color=palette(), width=0.7)
        axes[1].set_title(f"Rating-based sentiment by {config.ENTITY_LABEL.lower()}"); axes[1].set_xlabel("%"); axes[1].set_ylabel("")
        axes[1].legend(loc="lower center", bbox_to_anchor=(0.5, -0.25), ncol=3)
        save_fig(fig, "03_rating_distribution")
        s["rating_sentiment_pct"] = (df.rating_sentiment.value_counts(normalize=True) * 100).round(1).to_dict()
        s["mean_rating_by_entity"] = df.groupby(E)[config.RATING_COL].mean().round(2).to_dict()
        fig, ax = plt.subplots(figsize=(8, 4.5))
        sns.boxplot(data=df, x=config.RATING_COL, y="word_count", ax=ax, color="#A9C1E0", showfliers=False)
        ax.set_title("Length by rating"); ax.set_ylabel("Words")
        save_fig(fig, "03_length_by_rating")

    # Monthly trend
    m = df.dropna(subset=[config.DATE_COL]).set_index(config.DATE_COL).sort_index()
    monthly = m.groupby([pd.Grouper(freq="MS"), E]).size().unstack(fill_value=0)
    fig, ax = plt.subplots(figsize=(15, 5))
    monthly.plot(ax=ax, lw=1.8)
    ax.set_title(f"Monthly {config.ITEM_NAME} volume by {config.ENTITY_LABEL.lower()}"); ax.set_ylabel("Count"); ax.set_xlabel("")
    ax.legend(ncol=min(6, monthly.shape[1]), fontsize=9)
    save_fig(fig, "03_monthly_volume")
    monthly.to_csv(config.REPORT_DIR / "monthly_volume.csv")

    # Word frequencies
    toks = df.processed_text.str.split()
    uni = Counter(t for ts in toks for t in ts)
    bi = Counter(f"{a} {b}" for ts in toks for a, b in zip(ts, ts[1:]))
    pd.DataFrame(uni.most_common(50), columns=["term", "count"]).to_csv(config.REPORT_DIR / "top_words.csv", index=False)
    pd.DataFrame(bi.most_common(50), columns=["bigram", "count"]).to_csv(config.REPORT_DIR / "top_bigrams.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    tu, tb = pd.DataFrame(uni.most_common(20), columns=["t", "c"]), pd.DataFrame(bi.most_common(20), columns=["t", "c"])
    sns.barplot(data=tu, y="t", x="c", ax=axes[0], color="#3B6EA8"); axes[0].set_title("Top 20 words")
    sns.barplot(data=tb, y="t", x="c", ax=axes[1], color="#6C8EBF"); axes[1].set_title("Top 20 bigrams")
    for a in axes:
        a.set_xlabel("Occurrences"); a.set_ylabel("")
    save_fig(fig, "03_word_frequency")
    s["top_words"] = [w for w, _ in uni.most_common(15)]

    def cloud(texts, cmap):
        f = Counter(t for x in texts for t in x.split() if not t.startswith("not_"))
        return WordCloud(width=1200, height=600, background_color="white", colormap=cmap, max_words=120,
                         random_state=config.RANDOM_SEED).generate_from_frequencies(f)
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.imshow(cloud(df.processed_text, "viridis")); ax.axis("off"); ax.set_title(f"Word cloud - all {config.ITEM_NAME}s")
    save_fig(fig, "03_wordcloud_all")
    if config.RATING_COL:
        fig, axes = plt.subplots(1, 2, figsize=(16, 5))
        for a, lab, cm in zip(axes, ["Positive", "Negative"], ["Greens", "Reds"]):
            a.imshow(cloud(df.loc[df.rating_sentiment == lab, "processed_text"], cm)); a.axis("off")
            a.set_title(f"{lab} {config.ITEM_NAME}s (by rating)")
        save_fig(fig, "03_wordcloud_pos_neg")
    return s


def main():
    set_seed(); ensure_nltk()
    df, s = preprocess()
    out = df.drop(columns=["clean_text"])
    out.to_csv(config.CLEAN_CSV, index=False)
    out.assign(**{config.DATE_COL: out[config.DATE_COL].dt.date}).to_excel(config.CLEAN_CSV.with_suffix(".xlsx"), index=False)
    examples(df)
    s = eda(df, s)
    (config.REPORT_DIR / "eda_summary.json").write_text(json.dumps(s, indent=2, default=str))
    log.info("Clean rows: %s | duplicates dropped: %s", s["clean_rows"], s["dropped_duplicates"])


if __name__ == "__main__":
    main()
