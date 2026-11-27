"""
Inference & Prediction Module
Unified prediction interface for both classical models and DistilBERT.
"""

from pathlib import Path
import joblib
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
from src.preprocessing import preprocess_text
from src.features import extract_phishing_signals
from src.explain import explain_linear_prediction, explain_with_lime


class SpamPredictor:
    """Loads saved models and provides unified prediction + explanation."""

    def __init__(self):
        self.bow_vec = joblib.load(config.CLASSICAL_MODELS_DIR / "bow_vectorizer.joblib")
        self.tfidf_vec = joblib.load(config.CLASSICAL_MODELS_DIR / "tfidf_vectorizer.joblib")
        self.models = {
            "Naive Bayes (BoW)": joblib.load(config.CLASSICAL_MODELS_DIR / "nb_bow.joblib"),
            "Naive Bayes (TF-IDF)": joblib.load(config.CLASSICAL_MODELS_DIR / "nb_tfidf.joblib"),
            "Logistic Regression (TF-IDF)": joblib.load(config.CLASSICAL_MODELS_DIR / "lr_tfidf.joblib"),
            "Linear SVM (TF-IDF)": joblib.load(config.CLASSICAL_MODELS_DIR / "svm_tfidf.joblib"),
        }
        self.transformer_loaded = False
        self.tokenizer = None
        self.transformer_model = None
        if (config.TRANSFORMER_MODEL_DIR / "config.json").exists():
            self.tokenizer = AutoTokenizer.from_pretrained(config.TRANSFORMER_MODEL_DIR)
            self.transformer_model = AutoModelForSequenceClassification.from_pretrained(
                config.TRANSFORMER_MODEL_DIR
            )
            self.transformer_model.eval()
            self.transformer_loaded = True

    def _predict_proba_transformer(self, texts: list[str]) -> np.ndarray:
        """Return [N, 2] probabilities from DistilBERT."""
        if not self.transformer_loaded:
            raise RuntimeError("DistilBERT model is not trained/saved yet.")
        enc = self.tokenizer(
            list(texts),
            truncation=True,
            padding=True,
            max_length=config.TRANSFORMER_MAX_LENGTH,
            return_tensors="pt",
        )
        with torch.no_grad():
            logits = self.transformer_model(**enc).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
        return probs

    def predict_single(self, raw_text: str, model_name: str = "Logistic Regression (TF-IDF)", explain: bool = True) -> dict:
        """Predict Spam/Not Spam with confidence, phishing signals, and explanation."""
        signals = extract_phishing_signals(raw_text)

        if model_name == "DistilBERT (Transformer)":
            probs = self._predict_proba_transformer([raw_text])[0]
            explanation = (
                explain_with_lime(raw_text, self._predict_proba_transformer, num_features=10, num_samples=100)
                if explain
                else []
            )
        else:
            cleaned = preprocess_text(raw_text)
            if model_name == "Naive Bayes (BoW)":
                vec = self.bow_vec
                m_type = "nb"
            elif model_name == "Naive Bayes (TF-IDF)":
                vec = self.tfidf_vec
                m_type = "nb"
            elif model_name == "Logistic Regression (TF-IDF)":
                vec = self.tfidf_vec
                m_type = "lr"
            else:
                vec = self.tfidf_vec
                m_type = "svm"

            X_vec = vec.transform([cleaned])
            model = self.models[model_name]
            probs = model.predict_proba(X_vec)[0]
            explanation = (
                explain_linear_prediction(raw_text, model, vec, model_type=m_type, top_n=10)
                if explain
                else []
            )

        ham_prob, spam_prob = float(probs[0]), float(probs[1])
        pred_label = "Spam" if spam_prob >= 0.5 else "Not Spam"
        confidence = max(ham_prob, spam_prob)

        return {
            "label": pred_label,
            "confidence": round(confidence, 4),
            "spam_prob": round(spam_prob, 4),
            "ham_prob": round(ham_prob, 4),
            "signals": signals,
            "explanation": explanation,
        }

    def predict_batch(self, texts: list[str], model_name: str = "Logistic Regression (TF-IDF)") -> list[dict]:
        """Run fast batch prediction without per-row LIME overhead."""
        results = []
        for t in texts:
            res = self.predict_single(str(t), model_name=model_name, explain=False)
            results.append({
                "text": str(t)[:200],
                "prediction": res["label"],
                "confidence": res["confidence"],
                "spam_probability": res["spam_prob"],
            })
        return results
