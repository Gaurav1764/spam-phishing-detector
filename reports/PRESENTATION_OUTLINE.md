# Presentation Outline: Spam & Phishing Email Detection System
**Course:** ETMMTI303 – Language Technologies and Text Intelligence (MCA AI & ML, Sem III)

---

## Slide 1: Title Slide
- **Title:** Spam & Phishing Email Detection System with Explainable AI
- **Course:** ETMMTI303 – Language Technologies and Text Intelligence
- **Institution:** K.R. Mangalam University

## Slide 2: Problem Definition
- **Use Case:** Automated filtering of spam and phishing messages for university students, staff, and general email/SMS users.
- **Input:** Raw email/SMS text or uploaded `.txt`, `.eml`, `.csv` files.
- **Output:** `Spam` / `Not Spam` label, confidence score, highlighted influential words, and phishing risk signals.
- **Success Criteria:** High Spam Recall (don't let phishing through) and high Spam Precision (don't block legitimate mail).

## Slide 3: System Architecture (11-Layer Pipeline)
- `Raw Text / Dataset` → `Data Layer (Deduplication + Stratified 70/15/15 Split)` → `Preprocessing` → `Feature Representation (BoW, TF-IDF, SVD)` → `Classical ML (NB, LR, SVM)` & `DistilBERT` → `Evaluation & Error Analysis` → `Explainable Streamlit UI`

## Slide 4: Dataset & Preprocessing
- **Dataset:** UCI SMS Spam Collection (5,572 raw → 5,158 unique messages after deduplication).
- **Preprocessing:** HTML stripping, entity masking (`<URL>`, `<EMAIL>`, `<PHONE>`, `<NUM>`), lowercasing, lemmatization, and keeping stop-words (`you`, `your`, `not`, `free`) for spam signal preservation.

## Slide 5: Feature Representations & Classical Models
- **Representations:** Bag-of-Words, TF-IDF (unigram + bigram), and TruncatedSVD (LSA) dense embeddings.
- **Models:** Multinomial Naive Bayes, Logistic Regression (`class_weight='balanced'`), and Calibrated Linear SVM, tuned via 3-fold `GridSearchCV`.

## Slide 6: Transformer Component (DistilBERT)
- Fine-tuned `distilbert-base-uncased` on CPU-friendly configuration (`max_length=128`, 2 epochs, 2,500 stratified training samples).
- Trade-off discussion: latency and model size vs. contextual understanding.

## Slide 7: Evaluation & Model Comparison
- Present `reports/results_table.csv` (Accuracy, Macro F1, Spam Precision, Spam Recall, Spam F1, ROC-AUC, PR-AUC).
- Show `reports/figures/model_comparison.png`, `confusion_matrices.png`, and `roc_pr_curves.png`.

## Slide 8: Explainability & Phishing Risk Signals
- Global feature weights (top Spam vs. Ham words).
- Local per-prediction word highlighting (red = Spam, blue = Ham) + LIME for DistilBERT.
- Handcrafted Phishing Risk-Signals Panel (URLs, shorteners, IP URLs, urgency, money/prize, ALL-CAPS, credential requests).

## Slide 9: Error Analysis & Limitations
- Real False Positives and False Negatives from `reports/error_analysis.md`.
- Limitations: English-only training data, short-message ambiguity, CPU-subsampled transformer.

## Slide 10: Live Demo Script
1. Launch `streamlit run app/streamlit_app.py`.
2. In **Tab 1**, select an unseen phishing sample (e.g., university portal password expiry with IP URL).
3. Click **Analyze Message** → show `SPAM / PHISHING` label, confidence bar, red/blue word highlights, and Risk Signals panel.
4. Switch model in sidebar to **DistilBERT (Transformer)** and re-analyze to show LIME explanation.
5. In **Tab 2**, upload a `.csv` or `.txt` file and download batch predictions.
