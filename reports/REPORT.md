# Project Report: Spam and Phishing Email Detection System

**Course:** ETMMTI303 – Language Technologies and Text Intelligence (MCA AI & ML, Semester III)  
**Institution:** K.R. Mangalam University  
**Topic:** Topic 3 – Spam and Phishing Email Detection System  

---

## 1. Problem Definition
- **Use Case:** Automated detection of spam and phishing messages across SMS and email to protect university students, staff, and general email users from social engineering, credential harvesting, and unwanted bulk messages.
- **Input:** Raw email/SMS text pasted by a user or uploaded as `.txt`, `.eml`, or `.csv` files.
- **Output:** Binary prediction (`Spam` / `Not Spam`), probability-based confidence score, colour-highlighted influential words, top contributing tokens, and a handcrafted phishing risk-signals panel.
- **Success Criteria:** High **Spam Recall** (minimizing false negatives so phishing/spam does not reach the inbox) alongside high **Spam Precision** (minimizing false positives so legitimate academic/personal mail is not blocked).

---

## 2. System Architecture
The project follows an explicit 11-layer modular pipeline:
1. **Problem & Input** (`config.py`)
2. **Data Layer** (`src/data_loader.py`)
3. **Preprocessing Layer** (`src/preprocessing.py`)
4. **Representation Layer** (`src/features.py`)
5. **Classical Modeling Layer** (`src/train_classical.py`)
6. **Advanced NLP / Transformer Layer** (`src/train_transformer.py`)
7. **Evaluation Layer** (`src/evaluate.py`)
8. **Error Analysis Layer** (`reports/error_analysis.md`)
9. **Application Layer** (`app/streamlit_app.py`)
10. **Visualization & Reporting** (`reports/figures/`, `reports/REPORT.md`)
11. **Final Delivery** (`README.md`, `PRESENTATION_OUTLINE.md`, `notebooks/`)

---

## 3. Dataset & Splitting Strategy
- **Source:** UCI SMS Spam Collection (`https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip`).
- **Size & Deduplication:** 5,572 raw messages reduced to **5,158 unique messages** after removing exact duplicates *before* splitting to prevent data leakage.
- **Stratified Split (Seed = 42):**
  - **Train:** 3,610 messages (70%)
  - **Validation:** 774 messages (15%)
  - **Test:** 774 messages (15%)
- **Unseen Demo Samples:** `data/demo_samples/unseen_samples.csv` contains 6 newly authored phishing/ham messages that never appear in train, validation, or test splits.

---

## 4. Preprocessing & Feature Representation
### Preprocessing (`src/preprocessing.py`)
- **HTML Stripping:** Removes residual HTML tags.
- **Entity Masking:** Replaces URLs with `<URL>`, emails with `<EMAIL>`, phone numbers with `<PHONE>`, and numbers with `<NUM>`.
- **Normalization & Lemmatization:** Lowercasing, punctuation removal, and WordNet lemmatization (preferred over stemming to preserve readable dictionary words for explainability).
- **Stop-word Policy:** Stop-words are **retained** (`REMOVE_STOPWORDS = False`) because words such as `you`, `your`, `not`, `now`, and `free` carry strong spam/phishing signal.

### Feature Representations (`src/features.py`)
1. **Bag-of-Words (BoW):** `CountVectorizer` (unigrams, max 10,000 features).
2. **TF-IDF:** `TfidfVectorizer` (unigrams + bigrams, sublinear TF, max 15,000 features).
3. **Dense Semantic Embeddings:** `TruncatedSVD` (100-component LSA) applied to TF-IDF.
4. **Phishing Risk Signals:** Interpretable heuristics counting URLs, URL shorteners, IP-based URLs, urgency words, money/prize words, credential-request phrases, ALL-CAPS ratio, and excessive punctuation (`!`/`?`).

---

## 5. Models & Experimental Results
All vectorizers were fit on **training data only**. Classical models were tuned using 3-fold `GridSearchCV` optimizing F1, with `class_weight="balanced"` for Logistic Regression and Linear SVM.

### Held-Out Test Set Results (774 Samples)

| Model | Accuracy | Macro F1 | Spam Precision | Spam Recall | Spam F1 | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Linear SVM (TF-IDF)** | **0.9922** | **0.9820** | **0.9787** | **0.9583** | **0.9684** | **0.9992** | **0.9945** |
| **Logistic Regression (TF-IDF)** | 0.9910 | 0.9789 | 0.9785 | 0.9479 | 0.9630 | 0.9991 | 0.9944 |
| **Naive Bayes (BoW)** | 0.9806 | 0.9548 | 0.9355 | 0.9062 | 0.9206 | 0.9758 | 0.9582 |
| **Naive Bayes (TF-IDF)** | 0.9793 | 0.9497 | 0.9762 | 0.8542 | 0.9111 | 0.9893 | 0.9674 |
| **Logistic Regression (SVD)** | 0.9793 | 0.9541 | 0.8846 | 0.9583 | 0.9200 | 0.9983 | 0.9892 |

### Key Findings
- **Linear SVM (TF-IDF)** achieved the highest overall performance (Accuracy: **99.22%**, Spam F1: **96.84%**, ROC-AUC: **0.9992**), closely followed by **Logistic Regression (TF-IDF)** (Accuracy: **99.10%**, Spam F1: **96.30%**).
- **TF-IDF vs. BoW:** For Naive Bayes, TF-IDF improved Spam Precision (0.9762 vs. 0.9355) and ROC-AUC (0.9893 vs. 0.9758), while BoW had higher Spam Recall (0.9062 vs. 0.8542).
- **Cost/Latency Trade-off:** Classical linear models on TF-IDF train in seconds on CPU, require minimal memory, and provide exact per-token additive explanations—making them highly practical for real-time filtering.

---

## 6. Error Analysis
Detailed false positives and false negatives are logged in `reports/error_analysis.md`. Common failure modes include:
- **False Positives:** Legitimate messages containing transactional numbers, links, or formal phrasing that overlap with spam vocabulary.
- **False Negatives:** Very short or conversational spam messages that avoid obvious prize/urgency keywords.

---

## 7. Limitations & Future Work
- **Language & Modality:** Trained on English text only; image-based spam and non-English phishing are out of scope.
- **Corpus Coverage:** Primary training data is SMS-based; adding a dedicated phishing email corpus (e.g., Enron/SpamAssassin) would further improve long-email generalization.

---

## 8. References
1. Almeida, T. A., Hidalgo, J. M. G., & Yamakami, A. (2011). *Contributions to the Study of SMS Spam Filtering: New Collection and Results*. ACM DocEng.
2. Pedregosa et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR.
3. Sanh et al. (2019). *DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter*.
4. Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). *"Why Should I Trust You?": Explaining the Predictions of Any Classifier (LIME)*. KDD.

