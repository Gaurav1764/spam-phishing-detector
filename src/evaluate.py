"""
Layers 7, 8 & 10: Evaluation, Error Analysis, and Visualization
Evaluates all classical models and DistilBERT on the held-out test set,
generates all required charts in reports/figures/, saves results_table.csv,
and writes error_analysis.md with real false positives and false negatives.
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from sklearn.manifold import TSNE
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
)
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
from src.preprocessing import preprocess_series
from src.explain import get_top_lr_features


def evaluate_all():
    """Run full evaluation, visualization, and error analysis."""
    unified_df = pd.read_csv(config.PROCESSED_DATA_DIR / "unified_dataset.csv")
    test_df = pd.read_csv(config.PROCESSED_DATA_DIR / "test.csv")

    print(f"Evaluating on held-out test set ({len(test_df)} samples)...")
    X_test_clean = preprocess_series(
        test_df["text"],
        use_lemmatization=config.USE_LEMMATIZATION,
        remove_stopwords=config.REMOVE_STOPWORDS,
    )
    y_test = test_df["label"].values

    # Load vectorizers & classical models
    bow_vec = joblib.load(config.CLASSICAL_MODELS_DIR / "bow_vectorizer.joblib")
    tfidf_vec = joblib.load(config.CLASSICAL_MODELS_DIR / "tfidf_vectorizer.joblib")
    svd = joblib.load(config.CLASSICAL_MODELS_DIR / "svd_embedder.joblib")

    X_test_bow = bow_vec.transform(X_test_clean)
    X_test_tfidf = tfidf_vec.transform(X_test_clean)
    X_test_svd = svd.transform(X_test_tfidf)

    model_specs = [
        ("Naive Bayes (BoW)", joblib.load(config.CLASSICAL_MODELS_DIR / "nb_bow.joblib"), X_test_bow),
        ("Naive Bayes (TF-IDF)", joblib.load(config.CLASSICAL_MODELS_DIR / "nb_tfidf.joblib"), X_test_tfidf),
        ("Logistic Regression (TF-IDF)", joblib.load(config.CLASSICAL_MODELS_DIR / "lr_tfidf.joblib"), X_test_tfidf),
        ("Linear SVM (TF-IDF)", joblib.load(config.CLASSICAL_MODELS_DIR / "svm_tfidf.joblib"), X_test_tfidf),
        ("Logistic Regression (SVD)", joblib.load(config.CLASSICAL_MODELS_DIR / "lr_svd.joblib"), X_test_svd),
    ]

    results = []
    probs_dict = {}
    preds_dict = {}

    for name, model, X_mat in model_specs:
        probs = model.predict_proba(X_mat)[:, 1]
        preds = (probs >= 0.5).astype(int)
        probs_dict[name] = probs
        preds_dict[name] = preds
        results.append(_compute_metrics(name, y_test, preds, probs))

    # Evaluate DistilBERT if available
    if (config.TRANSFORMER_MODEL_DIR / "config.json").exists():
        print("Evaluating DistilBERT on test set...")
        tokenizer = AutoTokenizer.from_pretrained(config.TRANSFORMER_MODEL_DIR)
        t_model = AutoModelForSequenceClassification.from_pretrained(config.TRANSFORMER_MODEL_DIR)
        t_model.eval()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        t_model.to(device)

        all_probs = []
        texts = test_df["text"].astype(str).tolist()
        batch_size = 32
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i : i + batch_size]
                enc = tokenizer(
                    batch_texts,
                    truncation=True,
                    padding=True,
                    max_length=config.TRANSFORMER_MAX_LENGTH,
                    return_tensors="pt",
                ).to(device)
                logits = t_model(**enc).logits
                p = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
                all_probs.extend(p.tolist())

        t_probs = np.array(all_probs)
        t_preds = (t_probs >= 0.5).astype(int)
        probs_dict["DistilBERT (Transformer)"] = t_probs
        preds_dict["DistilBERT (Transformer)"] = t_preds
        results.append(_compute_metrics("DistilBERT (Transformer)", y_test, t_preds, t_probs))

    results_df = pd.DataFrame(results)
    results_df.to_csv(config.REPORTS_DIR / "results_table.csv", index=False)
    print("\n=== MODEL COMPARISON TABLE ===")
    print(results_df.to_string(index=False))

    # Generate all visualizations
    _plot_dataset_eda(unified_df, X_test_svd, y_test)
    _plot_top_features(
        joblib.load(config.CLASSICAL_MODELS_DIR / "lr_tfidf.joblib"),
        tfidf_vec,
    )
    _plot_model_comparison(results_df)
    _plot_confusion_matrices(y_test, preds_dict)
    _plot_roc_pr_curves(y_test, probs_dict)

    # Error analysis
    _write_error_analysis(test_df, y_test, preds_dict, probs_dict)
    print("Evaluation, visualizations, and error analysis complete.")


def _compute_metrics(name: str, y_true, y_pred, y_prob) -> dict:
    return {
        "Model": name,
        "Accuracy": round(accuracy_score(y_true, y_pred), 4),
        "Macro F1": round(f1_score(y_true, y_pred, average="macro", zero_division=0), 4),
        "Spam Precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "Spam Recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "Spam F1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "ROC-AUC": round(roc_auc_score(y_true, y_prob), 4),
        "PR-AUC": round(average_precision_score(y_true, y_prob), 4),
    }


def _plot_dataset_eda(unified_df: pd.DataFrame, X_test_svd: np.ndarray, y_test: np.ndarray):
    """Generate class distribution, text length distribution, word clouds, and t-SNE plot."""
    # 1. Class distribution by source
    plt.figure(figsize=(7, 4.5))
    sns.countplot(data=unified_df, x="source", hue="label_name", palette="Set2")
    plt.title("Class Distribution by Dataset Source")
    plt.xlabel("Source")
    plt.ylabel("Message Count")
    plt.legend(title="Class")
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "class_distribution.png", dpi=150)
    plt.close()

    # 2. Text length distribution
    df_len = unified_df.copy()
    df_len["word_count"] = df_len["text"].astype(str).apply(lambda x: len(x.split()))
    df_len["word_count_clipped"] = df_len["word_count"].clip(upper=300)
    plt.figure(figsize=(7, 4.5))
    sns.histplot(data=df_len, x="word_count_clipped", hue="label_name", bins=40, kde=True, palette="Set1")
    plt.title("Message Word Count Distribution (Clipped at 300 words)")
    plt.xlabel("Word Count")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "text_length_distribution.png", dpi=150)
    plt.close()

    # 3. Word Clouds (Spam vs Ham)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, lbl, title, cmap in [
        (axes[0], "ham", "Not Spam (Ham) Word Cloud", "Blues"),
        (axes[1], "spam", "Spam / Phishing Word Cloud", "Reds"),
    ]:
        text_blob = " ".join(unified_df[unified_df["label_name"] == lbl]["text"].astype(str).tolist()[:3000])
        wc = WordCloud(width=600, height=400, background_color="white", colormap=cmap, max_words=100).generate(text_blob)
        ax.imshow(wc, interpolation="bilinear")
        ax.set_title(title, fontsize=13)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "wordclouds_spam_ham.png", dpi=150)
    plt.close()

    # 4. t-SNE of SVD Embeddings (sample up to 1000 test points for speed)
    n_pts = min(1000, len(X_test_svd))
    tsne = TSNE(n_components=2, random_state=config.RANDOM_SEED, perplexity=30)
    emb_2d = tsne.fit_transform(X_test_svd[:n_pts])
    plt.figure(figsize=(7, 5))
    scatter = plt.scatter(emb_2d[:, 0], emb_2d[:, 1], c=y_test[:n_pts], cmap="coolwarm", alpha=0.65, s=18)
    plt.colorbar(scatter, ticks=[0, 1], label="0 = Not Spam, 1 = Spam")
    plt.title("t-SNE Projection of SVD (LSA) Text Embeddings")
    plt.xlabel("t-SNE Dim 1")
    plt.ylabel("t-SNE Dim 2")
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "embedding_tsne.png", dpi=150)
    plt.close()


def _plot_top_features(lr_model, tfidf_vec):
    """Plot top positive (Spam) and negative (Ham) Logistic Regression coefficients."""
    feats = get_top_lr_features(lr_model, tfidf_vec, top_n=12)
    spam_words, spam_vals = zip(*feats["spam"])
    ham_words, ham_vals = zip(*feats["ham"])

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].barh(list(spam_words)[::-1], list(spam_vals)[::-1], color="#d9534f")
    axes[0].set_title("Top Spam / Phishing Features (LR Coef)")
    axes[0].set_xlabel("Coefficient Weight")

    axes[1].barh(list(ham_words)[::-1], [abs(v) for v in ham_vals][::-1], color="#5bc0de")
    axes[1].set_title("Top Not Spam (Ham) Features (|LR Coef|)")
    axes[1].set_xlabel("|Coefficient Weight|")

    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "top_features_lr.png", dpi=150)
    plt.close()


def _plot_model_comparison(results_df: pd.DataFrame):
    """Bar chart comparing Accuracy, Spam F1, Spam Recall, and ROC-AUC across models."""
    melted = results_df.melt(
        id_vars="Model",
        value_vars=["Accuracy", "Spam Precision", "Spam Recall", "Spam F1", "ROC-AUC"],
        var_name="Metric",
        value_name="Score",
    )
    plt.figure(figsize=(11, 5.5))
    sns.barplot(data=melted, x="Model", y="Score", hue="Metric", palette="viridis")
    plt.ylim(0.7, 1.02)
    plt.xticks(rotation=20, ha="right")
    plt.title("Model Performance Comparison on Held-Out Test Set")
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "model_comparison.png", dpi=150)
    plt.close()


def _plot_confusion_matrices(y_test, preds_dict: dict):
    """Grid of confusion matrices for all evaluated models."""
    n = len(preds_dict)
    cols = 3
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 4 * rows))
    axes = np.array(axes).reshape(-1)

    for idx, (name, y_pred) in enumerate(preds_dict.items()):
        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Not Spam", "Spam"],
            yticklabels=["Not Spam", "Spam"],
            ax=axes[idx],
            cbar=False,
        )
        axes[idx].set_title(name, fontsize=10)
        axes[idx].set_xlabel("Predicted")
        axes[idx].set_ylabel("Actual")

    for j in range(idx + 1, len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "confusion_matrices.png", dpi=150)
    plt.close()


def _plot_roc_pr_curves(y_test, probs_dict: dict):
    """Plot ROC and Precision-Recall curves for all models."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for name, probs in probs_dict.items():
        fpr, tpr, _ = roc_curve(y_test, probs)
        roc_auc = roc_auc_score(y_test, probs)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={roc_auc:.3f})")

        prec, rec, _ = precision_recall_curve(y_test, probs)
        pr_auc = average_precision_score(y_test, probs)
        axes[1].plot(rec, prec, label=f"{name} (AP={pr_auc:.3f})")

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_title("ROC Curves")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=8)

    axes[1].set_title("Precision-Recall Curves")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "roc_pr_curves.png", dpi=150)
    plt.close()


def _write_error_analysis(test_df: pd.DataFrame, y_test, preds_dict: dict, probs_dict: dict):
    """Extract real False Positives and False Negatives and save error_analysis.md."""
    lines = [
        "# Error Analysis Report",
        "",
        "This report inspects real False Positives (Ham predicted as Spam) and False Negatives (Spam predicted as Ham) on the held-out test set.",
        "",
    ]

    models_to_inspect = ["Logistic Regression (TF-IDF)"]
    if "DistilBERT (Transformer)" in preds_dict:
        models_to_inspect.append("DistilBERT (Transformer)")

    for m_name in models_to_inspect:
        y_pred = preds_dict[m_name]
        y_prob = probs_dict[m_name]

        fp_idx = np.where((y_test == 0) & (y_pred == 1))[0]
        fn_idx = np.where((y_test == 1) & (y_pred == 0))[0]

        lines.append(f"## {m_name}")
        lines.append(f"- **Total False Positives (Ham -> Spam):** {len(fp_idx)}")
        lines.append(f"- **Total False Negatives (Spam -> Ham):** {len(fn_idx)}")
        lines.append("")

        lines.append("### Sample False Positives")
        for i in fp_idx[:3]:
            snippet = str(test_df.iloc[i]["text"]).replace("\n", " ")[:220]
            src = test_df.iloc[i]["source"]
            lines.append(f"- **[{src}] (P(Spam)={y_prob[i]:.3f}):** \"{snippet}...\"")
            lines.append("  - *Likely Cause:* Transactional/promotional-sounding vocabulary (e.g., numbers, links, or formal phrasing) overlapping with spam patterns.")

        lines.append("")
        lines.append("### Sample False Negatives")
        for i in fn_idx[:3]:
            snippet = str(test_df.iloc[i]["text"]).replace("\n", " ")[:220]
            src = test_df.iloc[i]["source"]
            lines.append(f"- **[{src}] (P(Spam)={y_prob[i]:.3f}):** \"{snippet}...\"")
            lines.append("  - *Likely Cause:* Short or conversational phrasing, subtle social engineering, or domain shift between SMS and email.")
        lines.append("")

    (config.REPORTS_DIR / "error_analysis.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    evaluate_all()
