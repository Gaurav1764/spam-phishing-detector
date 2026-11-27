"""
Explainability Module (Part 3)
Provides global feature importance (LR coefficients, NB log-prob ratios)
and local per-prediction explanations (token contributions + LIME for DistilBERT).
"""

from pathlib import Path
import numpy as np
from lime.lime_text import LimeTextExplainer

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.preprocessing import preprocess_text


def get_top_lr_features(lr_model, vectorizer, top_n: int = 15) -> dict:
    """Return top positive (Spam) and negative (Not Spam) coefficients for Logistic Regression."""
    feature_names = np.array(vectorizer.get_feature_names_out())
    coefs = lr_model.coef_[0]
    top_spam_idx = np.argsort(coefs)[-top_n:][::-1]
    top_ham_idx = np.argsort(coefs)[:top_n]
    return {
        "spam": list(zip(feature_names[top_spam_idx], np.round(coefs[top_spam_idx], 4))),
        "ham": list(zip(feature_names[top_ham_idx], np.round(coefs[top_ham_idx], 4))),
    }


def get_top_nb_features(nb_model, vectorizer, top_n: int = 15) -> dict:
    """Return top spam and ham words by Naive Bayes log-probability ratio."""
    feature_names = np.array(vectorizer.get_feature_names_out())
    log_ratio = nb_model.feature_log_prob_[1] - nb_model.feature_log_prob_[0]
    top_spam_idx = np.argsort(log_ratio)[-top_n:][::-1]
    top_ham_idx = np.argsort(log_ratio)[:top_n]
    return {
        "spam": list(zip(feature_names[top_spam_idx], np.round(log_ratio[top_spam_idx], 4))),
        "ham": list(zip(feature_names[top_ham_idx], np.round(log_ratio[top_ham_idx], 4))),
    }


def explain_linear_prediction(raw_text: str, model, vectorizer, model_type: str = "lr", top_n: int = 10) -> list[tuple[str, float]]:
    """
    Compute per-token contribution for a single text:
    - For LR: feature_value * coef
    - For NB: feature_value * (log_prob_spam - log_prob_ham)
    Returns list of (token, contribution) sorted by |contribution| descending.
    """
    cleaned = preprocess_text(raw_text)
    if not cleaned:
        return []

    vec = vectorizer.transform([cleaned])
    feature_names = np.array(vectorizer.get_feature_names_out())
    nonzero_idx = vec.nonzero()[1]
    if len(nonzero_idx) == 0:
        return []

    if model_type == "lr":
        weights = model.coef_[0]
    elif model_type == "nb":
        weights = model.feature_log_prob_[1] - model.feature_log_prob_[0]
    else:
        # Fallback for calibrated SVM: use average of base estimator coefs if available
        try:
            coefs = np.mean([c.estimator.coef_[0] for c in model.calibrated_classifiers_], axis=0)
            weights = coefs
        except Exception:
            return []

    contributions = []
    for idx in nonzero_idx:
        val = vec[0, idx]
        contrib = float(val * weights[idx])
        contributions.append((str(feature_names[idx]), round(contrib, 4)))

    contributions.sort(key=lambda x: abs(x[1]), reverse=True)
    return contributions[:top_n]


def explain_with_lime(raw_text: str, predict_proba_fn, num_features: int = 10, num_samples: int = 150) -> list[tuple[str, float]]:
    """
    Use LIME to explain a single prediction (used for DistilBERT).
    Returns list of (token, weight) where positive weight pushes toward Spam.
    """
    explainer = LimeTextExplainer(class_names=["Not Spam", "Spam"])
    exp = explainer.explain_instance(
        raw_text,
        predict_proba_fn,
        num_features=num_features,
        num_samples=num_samples,
    )
    return [(tok, round(float(w), 4)) for tok, w in exp.as_list()]
