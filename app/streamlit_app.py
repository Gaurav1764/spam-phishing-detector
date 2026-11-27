"""
Layer 9: Application Layer (Streamlit UI)
Interactive Spam & Phishing Email Detection System.
"""

import io
import email
from email import policy
from pathlib import Path
import html
import re
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
import config
from src.predict import SpamPredictor

st.set_page_config(
    page_title="Spam & Phishing Detector | ETMMTI303",
    page_icon="🛡️",
    layout="wide",
)

MODEL_NOTES = {
    "Logistic Regression (TF-IDF)": "Fast, interpretable linear model on unigram+bigram TF-IDF with balanced class weights.",
    "Naive Bayes (BoW)": "Probabilistic generative baseline using Bag-of-Words token counts.",
    "Naive Bayes (TF-IDF)": "Multinomial Naive Bayes on TF-IDF features.",
    "Linear SVM (TF-IDF)": "Calibrated Linear Support Vector Machine on TF-IDF features.",
    "DistilBERT (Transformer)": "Fine-tuned DistilBERT neural transformer with LIME word-level explanations.",
}


@st.cache_resource
def load_predictor() -> SpamPredictor:
    return SpamPredictor()


def render_highlighted_text(raw_text: str, explanation: list[tuple[str, float]]) -> str:
    """Highlight influential words in HTML: red = Spam, blue = Not Spam."""
    if not explanation:
        return f"<div style='padding:12px;border-radius:8px;background:#f8f9fa;'>{html.escape(raw_text)}</div>"

    weight_map = {tok.lower(): w for tok, w in explanation}
    tokens = re.split(r"(\s+)", raw_text)
    out = []
    for tok in tokens:
        clean_tok = re.sub(r"[^a-zA-Z0-9]", "", tok).lower()
        w = weight_map.get(clean_tok, 0.0)
        escaped = html.escape(tok)
        if w > 0.01:
            out.append(f"<span style='background-color:#ffcccc;color:#900;padding:2px 4px;border-radius:4px;font-weight:600;' title='Spam +{w:.3f}'>{escaped}</span>")
        elif w < -0.01:
            out.append(f"<span style='background-color:#cce5ff;color:#004085;padding:2px 4px;border-radius:4px;font-weight:600;' title='Ham {w:.3f}'>{escaped}</span>")
        else:
            out.append(escaped)
    return f"<div style='padding:12px;border-radius:8px;background:#f8f9fa;line-height:1.7;'>{''.join(out)}</div>"


def extract_text_from_eml(file_bytes: bytes) -> str:
    """Parse subject and plain-text body from an .eml file."""
    msg = email.message_from_bytes(file_bytes, policy=policy.default)
    subject = msg.get("subject", "")
    body = ""
    if msg.is_multipart():
        for part in msg.walk():
            if part.get_content_type() == "text/plain":
                body += part.get_content()
    else:
        body = msg.get_content()
    return f"{subject}\n{body}".strip()


def main():
    st.title("🛡️ Spam & Phishing Email Detection System")
    st.caption("ETMMTI303 – Language Technologies and Text Intelligence | K.R. Mangalam University")

    predictor = load_predictor()

    # Sidebar
    st.sidebar.header("⚙️ Model Selection")
    available_models = list(predictor.models.keys())
    if predictor.transformer_loaded:
        available_models.append("DistilBERT (Transformer)")

    selected_model = st.sidebar.selectbox("Choose a model", available_models, index=2 if len(available_models) > 2 else 0)
    st.sidebar.info(MODEL_NOTES.get(selected_model, ""))
    st.sidebar.markdown("---")
    st.sidebar.warning(
        "**Disclaimer:** Predictions are probabilistic estimates based on historical SMS/email patterns. "
        "Always verify suspicious links or requests independently."
    )

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🔍 Check a Message",
        "📁 Upload File",
        "📊 Model Performance",
        "🔬 Error Analysis",
        "ℹ️ About",
    ])

    # ------------------------------------------------------------------
    # TAB 1: Check a Message
    # ------------------------------------------------------------------
    with tab1:
        st.subheader("Analyze a Single Email or SMS")
        demo_path = config.DEMO_SAMPLES_DIR / "unseen_samples.csv"
        sample_text = ""
        if demo_path.exists():
            demo_df = pd.read_csv(demo_path)
            options = ["(Write your own message)"] + [
                f"[{row['expected_label']}] {row['text'][:70]}..." for _, row in demo_df.iterrows()
            ]
            choice = st.selectbox("Load an unseen demo sample (never seen in train/val/test):", options)
            if choice != "(Write your own message)":
                idx = options.index(choice) - 1
                sample_text = demo_df.iloc[idx]["text"]

        user_text = st.text_area("Paste email or SMS text here:", value=sample_text, height=160)

        if st.button("Analyze Message", type="primary"):
            if not user_text or not user_text.strip():
                st.error("Please enter a non-empty message to analyze.")
            else:
                if len(user_text) > 10000:
                    st.warning("Input is very long (>10,000 chars); truncating for display/transformer efficiency.")
                with st.spinner(f"Analyzing with {selected_model}..."):
                    res = predictor.predict_single(user_text[:10000], model_name=selected_model, explain=True)

                col1, col2 = st.columns([1, 2])
                with col1:
                    if res["label"] == "Spam":
                        st.error(f"### 🚨 Prediction: **SPAM / PHISHING**")
                    else:
                        st.success(f"### ✅ Prediction: **NOT SPAM (HAM)**")
                    st.metric("Confidence", f"{res['confidence']*100:.2f}%")
                    st.progress(res["spam_prob"], text=f"Spam Probability: {res['spam_prob']*100:.1f}%")

                with col2:
                    st.markdown("**Highlighted Influential Words** *(Red = pushes toward Spam, Blue = pushes toward Not Spam)*")
                    st.markdown(render_highlighted_text(user_text[:2000], res["explanation"]), unsafe_allow_html=True)

                st.markdown("---")
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown("**Top Contributing Tokens**")
                    if res["explanation"]:
                        exp_df = pd.DataFrame(res["explanation"], columns=["Token", "Contribution"])
                        exp_df = exp_df.sort_values("Contribution")
                        fig, ax = plt.subplots(figsize=(5, 3.5))
                        colors = ["#d9534f" if v > 0 else "#5bc0de" for v in exp_df["Contribution"]]
                        ax.barh(exp_df["Token"], exp_df["Contribution"], color=colors)
                        ax.axvline(0, color="black", linewidth=0.8)
                        ax.set_xlabel("Weight (+ Spam / - Ham)")
                        plt.tight_layout()
                        st.pyplot(fig)
                        plt.close(fig)
                    else:
                        st.info("No significant token contributions found.")

                with c2:
                    st.markdown("**Phishing Risk-Signals Panel**")
                    sig = res["signals"]
                    s_col1, s_col2 = st.columns(2)
                    s_col1.metric("URLs Detected", sig["num_urls"])
                    s_col1.metric("URL Shortener", "Yes" if sig["has_url_shortener"] else "No")
                    s_col1.metric("IP-Based URL", "Yes" if sig["has_ip_url"] else "No")
                    s_col1.metric("ALL-CAPS Ratio", f"{sig['caps_ratio']*100:.1f}%")

                    s_col2.metric("Urgency Words", sig["urgency_count"])
                    s_col2.metric("Money/Prize Words", sig["money_prize_count"])
                    s_col2.metric("Credential Requests", sig["credential_count"])
                    s_col2.metric("Excessive ! / ?", sig["excessive_punctuation"])

    # ------------------------------------------------------------------
    # TAB 2: Upload File
    # ------------------------------------------------------------------
    with tab2:
        st.subheader("Batch Prediction from File (.txt, .eml, .csv)")
        uploaded = st.file_uploader("Upload a .txt, .eml, or .csv (must have a 'text' column)", type=["txt", "eml", "csv"])
        if uploaded is not None:
            texts = []
            if uploaded.name.endswith(".txt"):
                content = uploaded.read().decode("utf-8", errors="ignore")
                texts = [line.strip() for line in content.splitlines() if line.strip()]
            elif uploaded.name.endswith(".eml"):
                texts = [extract_text_from_eml(uploaded.read())]
            elif uploaded.name.endswith(".csv"):
                df_up = pd.read_csv(uploaded)
                if "text" not in df_up.columns:
                    st.error("CSV must contain a 'text' column.")
                else:
                    texts = df_up["text"].dropna().astype(str).tolist()

            if texts:
                st.write(f"Loaded **{len(texts)}** message(s). Running `{selected_model}`...")
                batch_res = predictor.predict_batch(texts, model_name=selected_model)
                res_df = pd.DataFrame(batch_res)
                st.dataframe(res_df, use_container_width=True)

                csv_bytes = res_df.to_csv(index=False).encode("utf-8")
                st.download_button("Download Predictions CSV", data=csv_bytes, file_name="spam_predictions.csv", mime="text/csv")

                st.markdown("**Predicted Class Distribution**")
                counts = res_df["prediction"].value_counts()
                st.bar_chart(counts)

    # ------------------------------------------------------------------
    # TAB 3: Model Performance
    # ------------------------------------------------------------------
    with tab3:
        st.subheader("Model Evaluation & Comparison (Held-Out Test Set)")
        res_path = config.REPORTS_DIR / "results_table.csv"
        if res_path.exists():
            st.dataframe(pd.read_csv(res_path), use_container_width=True)

        cross_path = config.REPORTS_DIR / "cross_dataset_results.csv"
        if cross_path.exists():
            st.markdown("**Cross-Dataset Generalization (Domain Shift: SMS ↔ Email)**")
            st.dataframe(pd.read_csv(cross_path), use_container_width=True)

        for img_name, caption in [
            ("model_comparison.png", "Model Comparison Bar Chart"),
            ("confusion_matrices.png", "Confusion Matrices"),
            ("roc_pr_curves.png", "ROC and Precision-Recall Curves"),
            ("top_features_lr.png", "Top Spam & Ham Features (Logistic Regression)"),
            ("embedding_tsne.png", "t-SNE Projection of SVD Embeddings"),
        ]:
            img_path = config.FIGURES_DIR / img_name
            if img_path.exists():
                st.image(str(img_path), caption=caption, use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 4: Error Analysis
    # ------------------------------------------------------------------
    with tab4:
        st.subheader("Error Analysis (False Positives & False Negatives)")
        ea_path = config.REPORTS_DIR / "error_analysis.md"
        if ea_path.exists():
            st.markdown(ea_path.read_text(encoding="utf-8"))
        else:
            st.info("Run `python src/evaluate.py` to generate the error analysis report.")

    # ------------------------------------------------------------------
    # TAB 5: About
    # ------------------------------------------------------------------
    with tab5:
        st.subheader("About This Project")
        st.markdown("""
        **Course:** ETMMTI303 – Language Technologies and Text Intelligence (MCA AI & ML, Sem III, K.R. Mangalam University)  
        **Topic:** Spam and Phishing Email Detection System

        ### Architecture Pipeline
        `Raw Text / Dataset` → `Preprocessing (<URL>, <EMAIL>, <NUM>, Lemmatization)` → `Feature Representation (BoW, TF-IDF, SVD Embeddings)` → `Classical ML (NB, LR, SVM)` & `DistilBERT Transformer` → `Evaluation & Error Analysis` → `Explainable Streamlit UI`

        ### Unseen Demo Data
        All samples in `data/demo_samples/unseen_samples.csv` are strictly separated from `train.csv`, `val.csv`, and `test.csv` to guarantee an unbiased live demonstration.

        ### Limitations
        - Trained on English SMS and Enron email corpora; non-English or image-only spam is not supported.
        - DistilBERT was fine-tuned on a CPU-friendly subsample (2,500 samples, 2 epochs, max_length=128).
        """)


if __name__ == "__main__":
    main()
