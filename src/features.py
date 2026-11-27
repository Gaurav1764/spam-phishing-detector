"""
Layer 4: Feature Representation Layer
Implements:
1. Bag-of-Words (CountVectorizer)
2. TF-IDF (unigram + bigram)
3. Dense Semantic Embeddings via TruncatedSVD (LSA) on TF-IDF
4. Handcrafted Phishing Risk Signals (interpretable heuristics)
"""

import re
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
import config


URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
IP_URL_RE = re.compile(r"https?://\d{1,3}(?:\.\d{1,3}){3}", re.IGNORECASE)
SHORTENER_DOMAINS = (
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly", "rb.gy"
)
URGENCY_WORDS = {
    "urgent", "immediately", "verify", "suspended", "suspend", "expires", "expire",
    "act now", "alert", "security", "unauthorized", "limited time", "action required"
}
MONEY_PRIZE_WORDS = {
    "free", "win", "winner", "prize", "cash", "gift", "reward", "claim",
    "bonus", "lottery", "million", "dollar", "congratulations"
}
CREDENTIAL_PHRASES = {
    "password", "login", "sign in", "ssn", "bank", "account", "credit card",
    "pin", "confirm your", "verify your", "social security"
}


def build_bow_vectorizer() -> CountVectorizer:
    """Create a Bag-of-Words vectorizer."""
    return CountVectorizer(
        max_features=config.MAX_FEATURES_BOW,
        ngram_range=(1, 1),
        token_pattern=r"(?u)\b\w+\b|<\w+>",
    )


def build_tfidf_vectorizer() -> TfidfVectorizer:
    """Create a unigram + bigram TF-IDF vectorizer."""
    return TfidfVectorizer(
        max_features=config.MAX_FEATURES_TFIDF,
        ngram_range=config.NGRAM_RANGE,
        sublinear_tf=True,
        token_pattern=r"(?u)\b\w+\b|<\w+>",
    )


def build_svd_embedder() -> TruncatedSVD:
    """Create a TruncatedSVD (LSA) dense embedding transformer."""
    return TruncatedSVD(
        n_components=config.SVD_COMPONENTS,
        random_state=config.RANDOM_SEED,
    )


def extract_phishing_signals(raw_text: str) -> dict:
    """
    Extract interpretable phishing risk signals from raw (uncleaned) text.
    Returns a dictionary of counts, ratios, and boolean flags.
    """
    if not isinstance(raw_text, str):
        raw_text = ""

    lower = raw_text.lower()
    urls = URL_RE.findall(raw_text)
    has_shortener = any(dom in lower for dom in SHORTENER_DOMAINS)
    has_ip_url = bool(IP_URL_RE.search(raw_text))

    urgency_hits = [w for w in URGENCY_WORDS if w in lower]
    money_hits = [w for w in MONEY_PRIZE_WORDS if w in lower]
    cred_hits = [w for w in CREDENTIAL_PHRASES if w in lower]

    alpha_chars = [c for c in raw_text if c.isalpha()]
    upper_chars = [c for c in alpha_chars if c.isupper()]
    caps_ratio = round(len(upper_chars) / max(len(alpha_chars), 1), 3)

    excl_q_count = raw_text.count("!") + raw_text.count("?")

    return {
        "num_urls": len(urls),
        "has_url_shortener": int(has_shortener),
        "has_ip_url": int(has_ip_url),
        "urgency_count": len(urgency_hits),
        "money_prize_count": len(money_hits),
        "credential_count": len(cred_hits),
        "caps_ratio": caps_ratio,
        "excessive_punctuation": excl_q_count,
        "matched_urgency": urgency_hits,
        "matched_money": money_hits,
        "matched_credentials": cred_hits,
    }
