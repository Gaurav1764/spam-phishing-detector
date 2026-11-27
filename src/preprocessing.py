"""
Layer 3: Preprocessing Layer
Implements text cleaning, HTML stripping, entity masking (<URL>, <EMAIL>, <PHONE>, <NUM>),
lowercasing, tokenization, stop-word policy, and lemmatization.
"""

import re
import nltk
from nltk.stem import WordNetLemmatizer, PorterStemmer
from nltk.corpus import stopwords

# Ensure required NLTK data is available
for _pkg in ["wordnet", "omw-1.4", "stopwords"]:
    try:
        nltk.data.find(f"corpora/{_pkg}")
    except LookupError:
        nltk.download(_pkg, quiet=True)

_LEMMATIZER = WordNetLemmatizer()
_STEMMER = PorterStemmer()
_STOPWORDS = set(stopwords.words("english"))

# Compiled regex patterns
HTML_TAG_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b")
NUM_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")
NON_ALNUM_RE = re.compile(r"[^a-z0-9<>\s]")
WHITESPACE_RE = re.compile(r"\s+")


def preprocess_text(
    text: str,
    use_lemmatization: bool = True,
    use_stemming: bool = False,
    remove_stopwords: bool = False,
) -> str:
    """
    Clean and normalize raw email/SMS text.

    Stop-word policy:
        By default, `remove_stopwords=False` because function words such as
        "you", "your", "not", "now", "free" carry strong spam/phishing signal.

    Lemmatization vs Stemming:
        Lemmatization is preferred over stemming because it preserves valid
        dictionary words, which improves human-readable explainability.
    """
    if not isinstance(text, str) or not text.strip():
        return ""

    # 1. Strip HTML tags
    cleaned = HTML_TAG_RE.sub(" ", text)

    # 2. Replace structured entities with special tokens
    cleaned = URL_RE.sub(" <URL> ", cleaned)
    cleaned = EMAIL_RE.sub(" <EMAIL> ", cleaned)
    cleaned = PHONE_RE.sub(" <PHONE> ", cleaned)
    cleaned = NUM_RE.sub(" <NUM> ", cleaned)

    # 3. Lowercase
    cleaned = cleaned.lower()

    # 4. Remove punctuation & special characters (keep < and > for placeholder tokens)
    cleaned = NON_ALNUM_RE.sub(" ", cleaned)
    cleaned = WHITESPACE_RE.sub(" ", cleaned).strip()

    # 5. Tokenize
    tokens = cleaned.split()

    # 6. Optional stop-word removal
    if remove_stopwords:
        tokens = [t for t in tokens if t not in _STOPWORDS]

    # 7. Lemmatization or Stemming (skip placeholder tokens)
    if use_lemmatization:
        tokens = [
            t if (t.startswith("<") and t.endswith(">")) else _LEMMATIZER.lemmatize(t)
            for t in tokens
        ]
    elif use_stemming:
        tokens = [
            t if (t.startswith("<") and t.endswith(">")) else _STEMMER.stem(t)
            for t in tokens
        ]

    return " ".join(tokens)


def preprocess_series(texts, **kwargs) -> list[str]:
    """Apply `preprocess_text` to an iterable of strings."""
    return [preprocess_text(t, **kwargs) for t in texts]
