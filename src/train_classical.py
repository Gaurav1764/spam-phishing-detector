"""
Layer 5: Classical Modeling Layer
Trains Multinomial Naive Bayes, Logistic Regression, and Linear SVM
on BoW, TF-IDF, and SVD Dense Embeddings with cross-validated hyperparameter tuning.
Also runs a cross-dataset generalization experiment (SMS <-> Email).
"""

from pathlib import Path
import joblib
import pandas as pd
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import f1_score, recall_score, precision_score, accuracy_score

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
from src.preprocessing import preprocess_series
from src.features import build_bow_vectorizer, build_tfidf_vectorizer, build_svd_embedder


def train_all_classical():
    """Train and save all classical models and vectorizers."""
    train_df = pd.read_csv(config.PROCESSED_DATA_DIR / "train.csv")

    print("Preprocessing training texts...")
    X_train_clean = preprocess_series(
        train_df["text"],
        use_lemmatization=config.USE_LEMMATIZATION,
        remove_stopwords=config.REMOVE_STOPWORDS,
    )
    y_train = train_df["label"].values

    # Fit vectorizers on training data ONLY
    print("Fitting BoW, TF-IDF, and SVD embedders on training data...")
    bow_vec = build_bow_vectorizer()
    X_train_bow = bow_vec.fit_transform(X_train_clean)

    tfidf_vec = build_tfidf_vectorizer()
    X_train_tfidf = tfidf_vec.fit_transform(X_train_clean)

    svd = build_svd_embedder()
    X_train_svd = svd.fit_transform(X_train_tfidf)

    joblib.dump(bow_vec, config.CLASSICAL_MODELS_DIR / "bow_vectorizer.joblib")
    joblib.dump(tfidf_vec, config.CLASSICAL_MODELS_DIR / "tfidf_vectorizer.joblib")
    joblib.dump(svd, config.CLASSICAL_MODELS_DIR / "svd_embedder.joblib")

    # 1. Multinomial NB (BoW)
    print("Tuning Multinomial NB (BoW)...")
    nb_bow_gs = GridSearchCV(
        MultinomialNB(),
        param_grid={"alpha": [0.1, 0.5, 1.0]},
        cv=3,
        scoring="f1",
        n_jobs=-1,
    )
    nb_bow_gs.fit(X_train_bow, y_train)
    joblib.dump(nb_bow_gs.best_estimator_, config.CLASSICAL_MODELS_DIR / "nb_bow.joblib")
    print(f"  Best NB (BoW) params: {nb_bow_gs.best_params_}, CV F1: {nb_bow_gs.best_score_:.4f}")

    # 2. Multinomial NB (TF-IDF)
    print("Tuning Multinomial NB (TF-IDF)...")
    nb_tfidf_gs = GridSearchCV(
        MultinomialNB(),
        param_grid={"alpha": [0.1, 0.5, 1.0]},
        cv=3,
        scoring="f1",
        n_jobs=-1,
    )
    nb_tfidf_gs.fit(X_train_tfidf, y_train)
    joblib.dump(nb_tfidf_gs.best_estimator_, config.CLASSICAL_MODELS_DIR / "nb_tfidf.joblib")
    print(f"  Best NB (TF-IDF) params: {nb_tfidf_gs.best_params_}, CV F1: {nb_tfidf_gs.best_score_:.4f}")

    # 3. Logistic Regression (TF-IDF, class_weight='balanced')
    print("Tuning Logistic Regression (TF-IDF)...")
    lr_gs = GridSearchCV(
        LogisticRegression(class_weight="balanced", max_iter=1000, random_state=config.RANDOM_SEED),
        param_grid={"C": [0.5, 1.0, 2.0, 5.0]},
        cv=3,
        scoring="f1",
        n_jobs=-1,
    )
    lr_gs.fit(X_train_tfidf, y_train)
    joblib.dump(lr_gs.best_estimator_, config.CLASSICAL_MODELS_DIR / "lr_tfidf.joblib")
    print(f"  Best LR (TF-IDF) params: {lr_gs.best_params_}, CV F1: {lr_gs.best_score_:.4f}")

    # 4. Linear SVM (TF-IDF, class_weight='balanced', calibrated for probabilities)
    print("Tuning Linear SVM (TF-IDF)...")
    svm_gs = GridSearchCV(
        LinearSVC(class_weight="balanced", random_state=config.RANDOM_SEED, max_iter=2000),
        param_grid={"C": [0.5, 1.0, 2.0]},
        cv=3,
        scoring="f1",
        n_jobs=-1,
    )
    svm_gs.fit(X_train_tfidf, y_train)
    calibrated_svm = CalibratedClassifierCV(svm_gs.best_estimator_, cv=3)
    calibrated_svm.fit(X_train_tfidf, y_train)
    joblib.dump(calibrated_svm, config.CLASSICAL_MODELS_DIR / "svm_tfidf.joblib")
    print(f"  Best SVM (TF-IDF) params: {svm_gs.best_params_}, CV F1: {svm_gs.best_score_:.4f}")

    # 5. Logistic Regression on SVD Dense Embeddings
    print("Training Logistic Regression (SVD Dense Embeddings)...")
    lr_svd = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=config.RANDOM_SEED)
    lr_svd.fit(X_train_svd, y_train)
    joblib.dump(lr_svd, config.CLASSICAL_MODELS_DIR / "lr_svd.joblib")

    # Cross-dataset generalization experiment (SMS <-> Email)
    run_cross_dataset_experiment()
    print("All classical models trained and saved.")


def run_cross_dataset_experiment():
    """Train on one source (e.g., uci_sms) and test on the other (enron_email) to measure domain shift."""
    unified = pd.read_csv(config.PROCESSED_DATA_DIR / "unified_dataset.csv")
    sources = unified["source"].unique()
    if len(sources) < 2:
        print("Skipping cross-dataset experiment (fewer than 2 sources).")
        return

    rows = []
    for train_src, test_src in [("uci_sms", "enron_email"), ("enron_email", "uci_sms")]:
        tr = unified[unified["source"] == train_src]
        te = unified[unified["source"] == test_src]
        if tr.empty or te.empty:
            continue

        X_tr = preprocess_series(tr["text"], use_lemmatization=True, remove_stopwords=False)
        X_te = preprocess_series(te["text"], use_lemmatization=True, remove_stopwords=False)

        vec = build_tfidf_vectorizer()
        X_tr_vec = vec.fit_transform(X_tr)
        X_te_vec = vec.transform(X_te)

        clf = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=config.RANDOM_SEED)
        clf.fit(X_tr_vec, tr["label"].values)
        preds = clf.predict(X_te_vec)
        y_te = te["label"].values

        rows.append({
            "Train Source": train_src,
            "Test Source": test_src,
            "Accuracy": round(accuracy_score(y_te, preds), 4),
            "Spam Precision": round(precision_score(y_te, preds, zero_division=0), 4),
            "Spam Recall": round(recall_score(y_te, preds, zero_division=0), 4),
            "Spam F1": round(f1_score(y_te, preds, zero_division=0), 4),
        })

    if rows:
        cross_df = pd.DataFrame(rows)
        cross_df.to_csv(config.REPORTS_DIR / "cross_dataset_results.csv", index=False)
        print("Cross-dataset generalization results saved:")
        print(cross_df.to_string(index=False))


if __name__ == "__main__":
    train_all_classical()
