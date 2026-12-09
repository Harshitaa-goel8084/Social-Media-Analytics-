"""
Shared helpers: logging, reproducibility, NLTK resources, text cleaning, charts.
"""
from __future__ import annotations

import html
import logging
import random
import re
import sys

import numpy as np

import config

# --------------------------------------------------------------------------- logging
def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter("%(asctime)s | %(name)s | %(levelname)s | %(message)s", "%H:%M:%S"))
        logger.addHandler(h)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def set_seed(seed: int = config.RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)


# --------------------------------------------------------------------------- NLTK
NLTK_RESOURCES = {
    "punkt": "tokenizers/punkt", "punkt_tab": "tokenizers/punkt_tab", "stopwords": "corpora/stopwords",
    "wordnet": "corpora/wordnet", "omw-1.4": "corpora/omw-1.4",
    "averaged_perceptron_tagger": "taggers/averaged_perceptron_tagger",
    "averaged_perceptron_tagger_eng": "taggers/averaged_perceptron_tagger_eng",
}


def ensure_nltk() -> None:
    import nltk
    for pkg, path in NLTK_RESOURCES.items():
        try:
            nltk.data.find(path)
        except LookupError:
            if not nltk.download(pkg, quiet=True):
                get_logger("nltk").warning("Could not download '%s'. Behind a proxy? Set "
                                           "NLTK_ALLOW_PROXIED_URLOPEN=1 and retry.", pkg)


# --------------------------------------------------------------------------- cleaning
URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.I)
TAG_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"\s+")
NON_ALPHA_RE = re.compile(r"[^a-z_\s]")
EMOTICONS = {r":-?\)+": " smile ", r":-?d\b": " laugh ", r";-?\)": " wink ", r":-?\(+": " sad ",
             r":'\(": " cry ", r":-?/": " skeptical ", r"<3": " love "}
EMOTICON_RES = [(re.compile(p, re.I), r) for p, r in EMOTICONS.items()]
CONTRACTIONS = {r"won't": "will not", r"can't": "can not", r"n't\b": " not", r"'re\b": " are",
                r"'s\b": " is", r"'d\b": " would", r"'ll\b": " will", r"'ve\b": " have", r"'m\b": " am"}
CONTRACTION_RES = [(re.compile(p, re.I), r) for p, r in CONTRACTIONS.items()]
NEGATIONS = {"not", "no", "never", "nor", "none", "nobody", "nothing", "neither", "cannot", "without"}
CLAUSE_BREAK = {".", ",", ";", ":", "!", "?", "and", "but", "however", "although", "though"}


def light_clean(text) -> str:
    """For lexicons: keep case, punctuation and negation; remove markup/URLs; emojis -> words."""
    import emoji
    if not isinstance(text, str):
        return ""
    t = html.unescape(text)
    t = TAG_RE.sub(" ", t)
    t = URL_RE.sub(" ", t)
    t = emoji.demojize(t, delimiters=(" ", " ")).replace("_", " ")
    t = t.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return WS_RE.sub(" ", t).strip()


_LEM, _STOP = None, None


def _resources():
    global _LEM, _STOP
    if _LEM is None:
        from nltk.corpus import stopwords
        from nltk.stem import WordNetLemmatizer
        _LEM = WordNetLemmatizer()
        _STOP = (set(stopwords.words("english")) | set(config.DOMAIN_STOPWORDS)) - NEGATIONS
    return _LEM, _STOP


def full_preprocess(text: str, return_steps: bool = False):
    """lower -> contractions -> emoticons -> tokenise -> negation marking -> stopwords -> lemmatise."""
    from nltk import pos_tag, word_tokenize
    lem, stops = _resources()
    steps = {}
    t = light_clean(text).lower()
    for rx, rep in CONTRACTION_RES:
        t = rx.sub(rep, t)
    for rx, rep in EMOTICON_RES:
        t = rx.sub(rep, t)
    steps["lower_contractions_emoticons"] = t
    tokens = word_tokenize(t)
    steps["tokens"] = tokens[:30]
    marked, negate = [], 0
    for tok in tokens:
        if tok in CLAUSE_BREAK:
            negate = 0
            continue
        if tok in NEGATIONS:
            negate = 2
            continue
        if negate and re.fullmatch(r"[a-z]+", tok):
            if tok not in stops:
                marked.append("not_" + tok)
                negate -= 1
            continue
        marked.append(tok)
    tokens = [NON_ALPHA_RE.sub("", x) for x in marked]
    tokens = [x for x in tokens if len(x) > 1 and x not in stops]
    steps["negation_marked_no_stopwords"] = tokens[:30]
    plain = [x for x in tokens if not x.startswith("not_")]
    tags = dict(zip(plain, (g for _, g in pos_tag(plain)))) if plain else {}
    wn = lambda g: {"J": "a", "V": "v", "R": "r"}.get(g[:1], "n")
    out = []
    for x in tokens:
        if x.startswith("not_"):
            out.append("not_" + lem.lemmatize(lem.lemmatize(x[4:], "n"), "a"))
        else:
            out.append(lem.lemmatize(x, wn(tags.get(x, "N"))))
    res = " ".join(out)
    steps["lemmatized"] = out[:30]
    return (res, steps) if return_steps else res


# --------------------------------------------------------------------------- charts
def set_plot_style() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
                         "axes.titleweight": "bold", "axes.titlesize": 13, "axes.spines.top": False,
                         "axes.spines.right": False})


def save_fig(fig, name: str):
    import matplotlib.pyplot as plt
    p = config.FIG_DIR / f"{name}.png"
    fig.text(0.995, 0.005, "SYNTHETIC DATA - illustrative only" if config.USING_SYNTHETIC else "",
             ha="right", va="bottom", fontsize=8, color="#B04A3A", alpha=0.8)
    fig.savefig(p)
    plt.close(fig)
    return p


def palette(order=None):
    order = order or config.LABELS
    return [config.SENTIMENT_COLORS[o] for o in order]


def load_clean():
    """Load the cleaned dataset and rebuild `clean_text` (not stored, to keep files small)."""
    import pandas as pd
    df = pd.read_csv(config.CLEAN_CSV, parse_dates=[config.DATE_COL])
    if config.TITLE_COL and config.INCLUDE_TITLE_IN_TEXT:
        df["clean_text"] = (df[config.TITLE_COL].fillna("") + ". " + df[config.TEXT_COL]).map(light_clean)
    else:
        df["clean_text"] = df[config.TEXT_COL].map(light_clean)
    return df
