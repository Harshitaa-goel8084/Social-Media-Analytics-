"""
04 - Sentiment analysis: lexicons + machine learning
====================================================
Lexicons (every record, input = clean_text):
    TextBlob polarity  >  0.05 Positive | < -0.05 Negative | else Neutral
    VADER compound    >=  0.05 Positive | <= -0.05 Negative | else Neutral
    AFINN sum           >  0   Positive | <  0    Negative | = 0 Neutral

Machine learning (only when the data has a rating): TF-IDF (1-2 grams) +
Logistic Regression, with Multinomial Naive Bayes as a baseline. Target = the
rating-based label. Ratings are proxy labels, not perfect sentiment labels: a
3-star review can be angry, a 5-star review can mention problems.
Leakage control: duplicates removed first, stratified 80/20 split (seed 42),
TF-IDF inside the Pipeline, C chosen by 5-fold CV on the training set only,
test set used once, digits removed in preprocessing.

Outputs: data/processed/*_sentiment_scored.csv/.xlsx, outputs/reports/*, outputs/figures/04_*.png
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from afinn import Afinn
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, cohen_kappa_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

import config
from utils import get_logger, load_clean, palette, save_fig, set_plot_style, set_seed

log = get_logger("04_sentiment")
L = config.LABELS


def lab(x, pos, neg, inclusive=False):
    if inclusive:
        return "Positive" if x >= pos else "Negative" if x <= neg else "Neutral"
    return "Positive" if x > pos else "Negative" if x < neg else "Neutral"


def lexicons(df: pd.DataFrame) -> pd.DataFrame:
    vader, afinn = SentimentIntensityAnalyzer(), Afinn()
    tb = df.clean_text.map(lambda t: TextBlob(t).sentiment)
    df["textblob_polarity"] = tb.map(lambda s: s.polarity)
    df["textblob_subjectivity"] = tb.map(lambda s: s.subjectivity)
    vs = df.clean_text.map(vader.polarity_scores)
    for k in ("compound", "pos", "neu", "neg"):
        df[f"vader_{k}"] = vs.map(lambda d: d[k])
    df["afinn_score"] = df.clean_text.map(afinn.score)
    df["afinn_per_100_words"] = df.afinn_score / df.word_count.clip(lower=1) * 100
    df["textblob_label"] = df.textblob_polarity.map(lambda x: lab(x, 0.05, -0.05))
    df["vader_label"] = df.vader_compound.map(lambda x: lab(x, 0.05, -0.05, True))
    df["afinn_label"] = df.afinn_score.map(lambda x: lab(x, 0, 0))
    return df


def metrics(y, p, name):
    prec, rec, f1, _ = precision_recall_fscore_support(y, p, labels=L, zero_division=0)
    return {"method": name, "n": len(y), "accuracy": accuracy_score(y, p),
            "precision_macro": prec.mean(), "recall_macro": rec.mean(),
            "f1_macro": f1_score(y, p, average="macro", labels=L), "cohen_kappa": cohen_kappa_score(y, p),
            **{f"f1_{l.lower()}": v for l, v in zip(L, f1)}}


def main():
    set_seed(); set_plot_style()
    df = lexicons(load_clean())
    methods = {"TextBlob": "textblob_label", "VADER": "vader_label", "AFINN": "afinn_label"}
    summary = {}

    # Distribution
    dist = pd.DataFrame({m: df[c].value_counts().reindex(L, fill_value=0) for m, c in methods.items()})
    if config.RATING_COL:
        dist["Rating (proxy)"] = df.rating_sentiment.value_counts().reindex(L, fill_value=0)
    pct = dist / dist.sum() * 100
    pd.concat({"count": dist, "percent": pct.round(2)}, axis=1).to_csv(config.REPORT_DIR / "sentiment_distribution.csv")
    summary["distribution_pct"] = pct.round(1).to_dict()
    fig, ax = plt.subplots(figsize=(10, 5.2))
    pct.T.plot(kind="bar", stacked=True, ax=ax, color=palette(), rot=0, width=0.65)
    for i, mth in enumerate(pct.columns):
        cum = 0
        for l in L:
            v = pct.loc[l, mth]
            if v > 4:
                ax.text(i, cum + v / 2, f"{v:.0f}%", ha="center", va="center", color="white", fontweight="bold")
            cum += v
    ax.set_ylabel("%"); ax.set_title(f"Sentiment distribution by method ({len(df):,} {config.ITEM_NAME}s)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3)
    save_fig(fig, "04_sentiment_distribution")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
    for a, (c, t) in zip(axes, [("textblob_polarity", "TextBlob polarity"), ("vader_compound", "VADER compound"),
                                ("afinn_per_100_words", "AFINN per 100 words")]):
        sns.histplot(df[c], bins=50, ax=a, color="#3B6EA8"); a.set_title(t); a.set_xlabel("Score")
    save_fig(fig, "04_score_histograms")

    comp = None
    if config.RATING_COL:
        r = df.dropna(subset=["rating_sentiment"])
        summary["spearman_with_rating"] = {c: float(spearmanr(r[c], r[config.RATING_COL])[0])
                                           for c in ["textblob_polarity", "vader_compound", "afinn_per_100_words"]}
        tr, te = train_test_split(r, test_size=0.2, random_state=config.RANDOM_SEED, stratify=r.rating_sentiment)
        rows = [metrics(te.rating_sentiment, te[c], m) for m, c in methods.items()]
        cv = StratifiedKFold(5, shuffle=True, random_state=config.RANDOM_SEED)
        tfidf = dict(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True)
        models = {"Naive Bayes (TF-IDF)": (MultinomialNB(), {"clf__alpha": [0.1, 0.5, 1.0]}),
                  "Logistic Regression (TF-IDF)": (LogisticRegression(max_iter=2000, class_weight="balanced",
                                                                      random_state=config.RANDOM_SEED),
                                                   {"clf__C": [0.5, 2.0, 8.0]})}
        fitted = {}
        for name, (est, grid) in models.items():
            gs = GridSearchCV(Pipeline([("tfidf", TfidfVectorizer(**tfidf)), ("clf", est)]), grid,
                              scoring="f1_macro", cv=cv, n_jobs=1).fit(tr.processed_text, tr.rating_sentiment)
            pred = gs.predict(te.processed_text)
            te = te.assign(**{f"pred_{name}": pred})
            rows.append({**metrics(te.rating_sentiment, pred, name), "best_params": json.dumps(gs.best_params_),
                         "cv_f1_macro": gs.best_score_})
            fitted[name] = gs.best_estimator_
            (config.REPORT_DIR / f"classification_report_{name.split()[0].lower()}.txt").write_text(
                f"{name}\nBest params: {gs.best_params_}  (5-fold CV macro-F1 {gs.best_score_:.3f})\n\n"
                + classification_report(te.rating_sentiment, pred, labels=L, digits=3, zero_division=0))
        comp = pd.DataFrame(rows).sort_values("f1_macro", ascending=False)
        comp.round(4).to_csv(config.REPORT_DIR / "model_comparison.csv", index=False)
        summary["model_comparison"] = comp[["method", "accuracy", "f1_macro", "cohen_kappa"]].round(3).to_dict("records")
        summary["n_train"], summary["n_test"] = len(tr), len(te)
        log.info("Test-set comparison:\n%s", comp[["method", "accuracy", "f1_macro", "cohen_kappa"]].round(3).to_string(index=False))

        # Charts
        fig, ax = plt.subplots(figsize=(11, 5))
        cm = comp.set_index("method")[["accuracy", "f1_macro", "cohen_kappa"]]
        cm.columns = ["Accuracy", "Macro-F1", "Cohen's kappa"]
        cm.plot(kind="bar", ax=ax, rot=0, color=["#3B6EA8", "#E39B3B", "#6C9A7B"], width=0.75)
        for c in ax.containers:
            ax.bar_label(c, fmt="%.2f", fontsize=8)
        ax.set_ylim(0, 1); ax.set_xlabel(""); ax.set_title(f"Lexicons vs ML on the same test set (n={len(te):,})")
        save_fig(fig, "04_model_comparison")
        show = {"VADER": "vader_label", "AFINN": "afinn_label", "TextBlob": "textblob_label",
                "Logistic Regression": "pred_Logistic Regression (TF-IDF)"}
        fig, axes = plt.subplots(1, 4, figsize=(21, 4.6))
        for a, (n, c) in zip(axes, show.items()):
            mtx = confusion_matrix(te.rating_sentiment, te[c], labels=L)
            p = mtx / mtx.sum(axis=1, keepdims=True) * 100
            sns.heatmap(p, annot=np.array([[f"{v}\n({q:.0f}%)" for v, q in zip(a1, b1)] for a1, b1 in zip(mtx, p)]),
                        fmt="", cmap="Blues", cbar=False, vmin=0, vmax=100, ax=a, xticklabels=L, yticklabels=L)
            a.set_title(n); a.set_xlabel("Predicted"); a.set_ylabel("Rating-based")
        save_fig(fig, "04_confusion_matrices")

        # Out-of-fold ML label for every rated record (no record scored by a model that saw it)
        best = fitted["Logistic Regression (TF-IDF)"]
        oof = cross_val_predict(best, r.processed_text, r.rating_sentiment, cv=cv)
        df.loc[r.index, "ml_label"] = oof
        vec, clf = best.named_steps["tfidf"], best.named_steps["clf"]
        terms = np.array(vec.get_feature_names_out())
        tf = []
        for i, c in enumerate(clf.classes_):
            for j in np.argsort(clf.coef_[i])[::-1][:15]:
                tf.append({"class": c, "term": terms[j], "weight": clf.coef_[i][j]})
        tf = pd.DataFrame(tf); tf.to_csv(config.REPORT_DIR / "top_features_logreg.csv", index=False)
        fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
        for a, c in zip(axes, L):
            s_ = tf[tf["class"] == c]
            a.barh(s_.term[::-1], s_.weight[::-1], color=config.SENTIMENT_COLORS[c]); a.set_title(f"Strongest {c.lower()} terms")
        save_fig(fig, "04_top_features")

        # Disagreements: low rating but lexicon positive, etc.
        d1 = df[(df[config.RATING_COL] <= config.RATING_MIN) & (df.vader_compound >= 0.5)]
        d2 = df[(df[config.RATING_COL] >= config.RATING_MAX) & (df.vader_compound <= -0.3)]
        ex = pd.concat([d1.head(6).assign(case="Lowest rating, VADER positive (irony / polite complaint)"),
                        d2.head(6).assign(case="Highest rating, VADER negative (problem resolved / negated negatives)")])
        ex[["case", config.ID_COL, config.ENTITY_COL, config.RATING_COL, "vader_compound", "ml_label", "clean_text"]] \
            .to_csv(config.REPORT_DIR / "disagreement_examples.csv", index=False)
        summary["low_rating_vader_positive_pct"] = float(((df[config.RATING_COL] <= config.RATING_NEG_MAX) &
                                                          (df.vader_label == "Positive")).sum()
                                                         / max((df[config.RATING_COL] <= config.RATING_NEG_MAX).sum(), 1) * 100)

    out = df.drop(columns=["clean_text"])
    out.to_csv(config.SCORED_CSV, index=False)
    out.assign(**{config.DATE_COL: out[config.DATE_COL].dt.date}).to_excel(config.SCORED_CSV.with_suffix(".xlsx"), index=False)
    (config.REPORT_DIR / "sentiment_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    log.info("Scored dataset -> %s", config.SCORED_CSV)


if __name__ == "__main__":
    main()
