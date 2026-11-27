# Spam & Phishing Email Detection System

**Course:** ETMMTI303 – Language Technologies and Text Intelligence (MCA AI & ML, Semester III)  
**Institution:** K.R. Mangalam University  
**Topic:** Topic 3 – Spam and Phishing Email Detection System  

---

## 1. Project Overview

This project implements a complete, end-to-end NLP pipeline for detecting **Spam and Phishing** messages (SMS and email) and explaining the key words and risk signals behind each prediction.

### Architecture Pipeline
`Raw Text / Dataset` → `Preprocessing` → `Feature Representation` → `Classical Baseline` → `DistilBERT Transformer` → `Evaluation` → `Error Analysis` → `Explainable Streamlit UI`

---

## 2. Folder Structure

```
spam-phishing-detector/
├── README.md
├── requirements.txt
├── config.py                  # Paths, seeds, split ratios, hyperparameters
├── data/
│   ├── raw/                   # Downloaded datasets & DATA_SOURCES.md
│   ├── processed/             # unified_dataset.csv, train.csv, val.csv, test.csv
│   └── demo_samples/          # unseen_samples.csv (strictly excluded from train/val/test)
├── notebooks/                 # 5 step-by-step Jupyter notebooks
├── src/
│   ├── data_loader.py         # Download, unify, deduplicate, stratified 70/15/15 split
│   ├── preprocessing.py       # HTML strip, <URL>/<EMAIL>/<PHONE>/<NUM>, lemmatization
│   ├── features.py            # BoW, TF-IDF (1-2 gram), SVD embeddings, phishing signals
│   ├── train_classical.py     # NB, Logistic Regression, Linear SVM + GridSearchCV
│   ├── train_transformer.py   # CPU-friendly DistilBERT fine-tuning
│   ├── evaluate.py            # Metrics, plots, ROC/PR curves, error_analysis.md
│   ├── explain.py             # Global & local explanations (LR/NB weights + LIME)
│   └── predict.py             # Unified inference API
├── models/                    # Saved vectorizers, classical models, DistilBERT
├── reports/
│   ├── figures/               # EDA, confusion matrices, ROC/PR, t-SNE, feature plots
│   ├── results_table.csv
│   ├── error_analysis.md
│   ├── REPORT.md
│   └── PRESENTATION_OUTLINE.md
└── app/
    └── streamlit_app.py       # Interactive 5-tab Streamlit web application
```

---

## 3. Setup & Run Instructions

### 1. Create & Activate Virtual Environment
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Download & Prepare Dataset
```bash
python src/data_loader.py
```
This downloads the **UCI SMS Spam Collection**, deduplicates it before splitting, and creates stratified `train.csv` (70%), `val.csv` (15%), and `test.csv` (15%) in `data/processed/`.

### 4. Train Classical Models
```bash
python src/train_classical.py
```

### 5. Fine-Tune DistilBERT (CPU-Friendly)
```bash
python src/train_transformer.py
```

### 6. Run Evaluation, Visualizations & Error Analysis
```bash
python src/evaluate.py
```
Outputs are saved to `reports/results_table.csv`, `reports/error_analysis.md`, and `reports/figures/`.

### 7. Launch the Streamlit App
```bash
streamlit run app/streamlit_app.py
```

---

## 4. Unseen Demo Data
The file `data/demo_samples/unseen_samples.csv` contains newly authored phishing/spam and legitimate messages that **never appear** in `train.csv`, `val.csv`, or `test.csv`, ensuring an honest live demonstration.
