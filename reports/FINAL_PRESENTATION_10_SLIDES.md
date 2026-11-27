# Email Phishing Detection System Using Machine Learning and Natural Language Processing
**Course:** ETMMTI303 – Language Technologies and Text Intelligence (MCA AI & ML, Sem III)  
**Institution:** K.R. Mangalam University  
**Format:** 16:9 Widescreen | Technical University Presentation (10 Slides)

---

## Slide 1: Title Slide
### Visual Theme & Background
- **Palette:** Deep Navy (`#0A1128`), Electric Cyan (`#00F5D4`), Cyber Blue (`#00BBF9`), Alert Red (`#FF0054`).
- **Visual Graphic:** Central cyber shield emblem with interlocking nodes depicting text tokenization flowing into a neural classifier.

---
### Content
# Email Phishing Detection System Using Machine Learning and Natural Language Processing

**A Comprehensive End-to-End NLP & Neural Classification Pipeline**

- **Course:** ETMMTI303 – Language Technologies and Text Intelligence
- **Degree:** Master of Computer Applications (AI & ML), Semester III
- **Department:** Department of Computer Science & Engineering
- **Institution:** School of Engineering and Technology, K.R. Mangalam University
- **Academic Year:** 2026–2027
- **Presented by:** [Student Name / Team Members] (Roll No: [2301...])
- **Project Mentor:** [Project Guide / Course Instructor]

---

## Slide 2: Introduction & Problem Statement
### Core Challenges in Email & Message Security
- **The Phishing Landscape:** Phishing attacks account for over 80% of reported security incidents. Threat actors exploit deceptive communication channels (Email, SMS/Smishing) utilizing urgency, spoofed entities, and weaponized URLs to deceive end-users.
- **Threat Vector Impact:** Direct vectors for credential theft, corporate financial fraud (BEC), session hijacking, and ransomware delivery.
- **Deficiencies of Traditional Systems:**
  - *Static Keyword Filters:* Vulnerable to lexical obfuscation, zero-width spaces, and character substitution.
  - *Heuristic IP/Domain Blacklists:* Fail against ephemeral domains, URL shorteners, and newly registered IP-based hosting.
- **The Imperative for Intelligent NLP:** Need for dynamic semantic analysis that models token context, intent, and handcrafted structural risk signals in real time.

```
[ Traditional Rule Filters ] ──> Easily bypassed via character shifting & homoglyphs
               ▼
[ ML + Transformer Pipeline ] ──> Captures sub-word semantics, lexical distribution & domain intent
```

---

## Slide 3: Project Objectives & Proposed Solution
### Core Engineering Objectives
1. **Automated End-to-End Classification:** Build a robust binary classifier distinguishing Legitimate (Ham) from Phishing/Spam communication.
2. **Multi-Representation Benchmarking:** Contrast classical Bag-of-Words and sublinear TF-IDF against dense SVD embeddings and fine-tuned Transformers.
3. **Dual-Layer Risk Signals:** Combine statistical NLP token probabilities with deterministic phishing heuristics (IP-based URLs, URL shorteners, urgency triggers).
4. **Transparent Explainable AI (XAI):** Eliminate black-box opacity via token-level attribution (coefficients/log-probabilities and LIME) with visual highlighted text.
5. **Interactive Deployment:** Deliver a production-ready Streamlit interface supporting direct text inference, .eml parsing, and batch CSV analysis.

### Solution Architecture Mapping
- **Input:** Raw SMS/Email (.txt, .eml, .csv)
- **Engine:** Multi-algorithm inference pipeline with calibrated decision boundaries
- **Output:** Categorical label (`Spam`/`Ham`), calibrated confidence score, token attributions, and a dedicated Risk Signals panel.

---

## Slide 4: System Architecture
### End-to-End 11-Layer Engineering Flow

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                               1. Raw Text / Input Email                                │
│                         (Direct Paste / .txt / .eml / .csv)                            │
└──────────────────────────────────────────┬─────────────────────────────────────────────┘
                                           │
                                           ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                                2. Data & Preprocessing Layer                           │
│   • HTML Stripping (<[^>]+>)       • Regex Masking (<URL>, <EMAIL>, <PHONE>, <NUM>)     │
│   • Normalization / Lowercasing     • WordNet Lemmatization (Retaining key stopwords)   │
└──────────────────────────────────────────┬─────────────────────────────────────────────┘
                                           │
                                           ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                             3. Feature Representation Layer                            │
│   • Bag-of-Words (BoW)             • TF-IDF (1-2 N-grams, Sublinear TF)                │
│   • Dense SVD Embeddings (LSA)     • Handcrafted Risk Signals (IP, Shortener, Urgency) │
└──────────────────────────────────────────┬─────────────────────────────────────────────┘
                                           │
                                           ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                              4. Model Inference & XAI Layer                            │
│   • Multinomial Naive Bayes        • Logistic Regression (Balanced Class Weights)      │
│   • Calibrated Linear SVM          • Fine-Tuned DistilBERT Transformer                 │
│   • Token Additive Weights         • LIME Explainability Engine                        │
└──────────────────────────────────────────┬─────────────────────────────────────────────┘
                                           │
                                           ▼
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                              5. Application & Reporting Layer                          │
│   • Streamlit Web UI (5 Tabs)      • Real-Time Token Highlighting (Red/Blue HTML)       │
│   • Phishing Risk Signals Panel    • Batch File Export & ROC/PR Diagnostic Plots       │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

---

## Slide 5: Dataset Collection & Email Preprocessing
### Dataset Description & Leakage Prevention
- **Corpus Utilized:** UCI SMS Spam Collection (5,572 records).
- **Strict Deduplication:** Cleaned to **5,158 unique records** *prior* to splitting, preventing test leakage.
- **Stratified Partitioning (Seed = 42):** 70% Training (3,610), 15% Validation (774), 15% Held-Out Testing (774).
- **Unseen Demo Dataset:** 6 manually crafted multi-vector phishing/ham test samples held completely outside train/val/test splits.

### Systematic Preprocessing Pipeline
1. **HTML Parsing:** Strip HTML boilerplate and formatting tags.
2. **Entity Token Replacement:** 
   - `http://192.168.1.45/login` $\rightarrow$ `<URL>`
   - `support@bank-verify.com` $\rightarrow$ `<EMAIL>`
   - `+1-800-555-0199` $\rightarrow$ `<PHONE>`
   - `$1,000` / `24` $\rightarrow$ `<NUM>`
3. **Stop-Word Strategy:** Stop-words are explicitly **retained** (`REMOVE_STOPWORDS = False`); pronouns and operators (`you`, `your`, `not`, `free`, `now`) carry critical phishing indicators.
4. **Lemmatization:** WordNet Lemmatizer standardizes tokens (`suspending` $\rightarrow$ `suspend`) preserving human-readable vocabulary for explainability.

#### Preprocessing Transformation Example
- **Raw Input:** `"URGENT! Your PayPal account suspended. Click http://bit.ly/secure2 to verify $500 transfer!"`
- **Processed:** `"urgent your paypal account suspend click <URL> to verify <NUM> transfer"`

---

## Slide 6: Feature Extraction & Machine Learning Algorithms
### 1. Feature Representation Matrices
- **Bag-of-Words (BoW):** Unigram occurrence frequencies ($V = 10,000$).
- **TF-IDF:** Sublinear term frequency scaling with Unigrams + Bigrams ($V = 15,000$):
$$\text{TF-IDF}(t, d) = (1 + \log(\text{tf})) \times \log\left(\frac{1 + N}{1 + \text{df}}\right) + 1$$
- **Dense SVD Semantic Embeddings:** 100-component TruncatedSVD (Latent Semantic Analysis) projecting latent semantic concepts.
- **Handcrafted Phishing Indicators:** 8 structural features including IP-based URL flag, shortener presence, capital letter ratio, and urgency lexicon counts.

### 2. Implemented Classification Algorithms
- **Multinomial Naive Bayes (MNB):** Probabilistic generative baseline applying Laplace smoothing ($\alpha = 0.1, 1.0$).
- **Logistic Regression (LR):** Convex log-loss optimization with $L_2$ regularization and balanced class weights to address the natural imbalance of phishing data:
$$w^* = \arg\min_w \sum_{i=1}^n \log\left(1 + \exp(-y_i w^T x_i)\right) + \frac{1}{2C}\|w\|_2^2$$
- **Linear Support Vector Machine (LinearSVC):** Maximum-margin hyper-plane separation calibrated via `CalibratedClassifierCV` for exact probabilistic output.
- **DistilBERT:** 6-layer distilled transformer fine-tuned on binary cross-entropy with AdamW optimizer ($\text{LR} = 2 \times 10^{-5}$).

---

## Slide 7: Implementation & Technology Stack
### System Implementation Details

| Layer / Component | Technology / Library | Architectural Role |
| :--- | :--- | :--- |
| **Core Runtime** | Python 3.14 / PyTorch 2.13 | Native execution & tensor computation |
| **Classical ML** | Scikit-Learn 1.9, SciPy 1.18 | Grid search, vectorizers, SVM, LR, Naive Bayes |
| **NLP & Semantics** | NLTK 3.10, Transformers 5.15 | Lemmatization, Hugging Face DistilBERT fine-tuning |
| **Explainability (XAI)** | LIME 0.2.0, Linear Attribution | Token attribution weights & surrogate local modeling |
| **Visualization & EDA** | Matplotlib 3.11, Seaborn 0.13, WordCloud | ROC/PR curves, confusion matrices, t-SNE |
| **User Interface** | Streamlit 1.67 | Multi-tab interactive web dashboard |
| **Serialization** | Joblib 1.6 | Fast persistence of tuned models & vectorizers |

### Operational Workflow
```
[ User Text / .eml / .csv ] ──> [ Preprocessing & Vectorization ] 
                                          │
                                          ▼
   [ Streamlit UI ] <── [ Risk Panel + LIME Highlights ] <── [ Model Inference ]
```

---

## Slide 8: Results & Performance Evaluation
### Empirical Benchmark on Held-Out Test Set ($N = 774$)
All models evaluated strictly on held-out unseen test samples. Metrics represent exact computed values:

| Model | Accuracy | Macro F1 | Spam Precision | Spam Recall | Spam F1 | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DistilBERT (Transformer)** | **99.35%** | **0.9848** | **1.0000** | 94.79% | **0.9733** | 0.9988 | 0.9942 |
| **Linear SVM (TF-IDF)** | 99.22% | 0.9820 | 0.9787 | **95.83%** | 0.9684 | **0.9992** | **0.9945** |
| **Logistic Regression (TF-IDF)** | 99.10% | 0.9789 | 0.9785 | 94.79% | 0.9630 | 0.9991 | 0.9944 |
| **Naive Bayes (BoW)** | 98.06% | 0.9548 | 0.9355 | 90.62% | 0.9206 | 0.9758 | 0.9582 |
| **Naive Bayes (TF-IDF)** | 97.93% | 0.9497 | 0.9762 | 85.42% | 0.9111 | 0.9893 | 0.9674 |
| **Logistic Regression (SVD)** | 97.93% | 0.9541 | 0.8846 | **95.83%** | 0.9200 | 0.9983 | 0.9892 |

### Critical Metric Insights
- **Zero False-Positive Phishing:** DistilBERT achieved **100% Spam Precision**, eliminating false alarms that mistakenly quarantine valid communication.
- **Top Detection Coverage:** Linear SVM yielded **95.83% Spam Recall**, successfully capturing sophisticated phishing vectors.
- **The Classical Trade-Off:** Linear SVM and Logistic Regression matched Transformer performance within **0.13%**, requiring orders of magnitude less memory and sub-millisecond CPU latency.

---

## Slide 9: Application Demonstration, Limitations & Future Scope
### Streamlit Production Interface Features
1. **Interactive Message Scanner:** Instant prediction with calibrated confidence meter and dynamic red/blue HTML token highlighting.
2. **Heuristic Risk-Signals Panel:** Live audit metrics displaying detected URLs, IP hostnames, shortener domains, and urgency indicators.
3. **Batch File Processing:** Drag-and-drop parsing for `.txt`, `.eml` (email format), and `.csv` files with batch CSV export.
4. **Diagnostic Hub:** Real-time visualization of Confusion Matrices, ROC/PR Curves, and SVD t-SNE cluster embeddings.

### Limitations & Future Scope
- **Current Limitations:**
  - *Domain Shift:* Slight performance variation when models trained on SMS encounter multi-paragraph corporate emails.
  - *Adversarial Attacks:* Susceptibility to homoglyph/unicode character replacement.
- **Future Scope:**
  - *Live Mail Integration:* Direct OAuth integration for Microsoft 365 and Google Workspace inbox gateways.
  - *Multimodal Detection:* Computer vision backends to scan QR code phishing (Quishing) and embedded screenshot payloads.
  - *Dynamic URL Sandboxing:* Live headless crawler validation for zero-day redirects and SSL certificate profiling.

---

## Slide 10: Conclusion & References
### Summary of Findings
- Delivered a complete, verified 11-layer NLP pipeline capable of detecting spam/phishing messages at **99.35% accuracy**.
- Demonstrated that calibrated TF-IDF Linear Models perform competitively with fine-tuned Transformers while providing instantaneous inference and exact additive feature explainability.
- Integrated dual-layer security: machine learning contextual scoring combined with structural heuristic risk profiling.

### References (IEEE Format)
1. T. A. Almeida, J. M. G. Hidalgo, and A. Yamakami, "Contributions to the study of SMS spam filtering: New collection and results," in *Proc. 2011 ACM Symp. Document Eng. (DocEng)*, Mountain View, CA, USA, 2011, pp. 259–262.
2. F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.
3. V. Sanh, L. Debut, J. Chaumond, and T. Wolf, "DistilBERT, a distilled version of BERT: Smaller, faster, cheaper and lighter," *arXiv preprint arXiv:1910.01108*, 2019.
4. M. T. Ribeiro, S. Singh, and C. Guestrin, ""Why should I trust you?": Explaining the predictions of any classifier," in *Proc. 22nd ACM SIGKDD Int. Conf. Knowledge Discovery and Data Mining (KDD)*, San Francisco, CA, USA, 2016, pp. 1135–1144.
5. P. Kumaraguru *et al.*, "Protecting people from phishing: Evaluating anti-phishing training," in *Proc. SIGCHI Conf. Human Factors in Computing Systems*, Florence, Italy, 2008, pp. 281–290.
