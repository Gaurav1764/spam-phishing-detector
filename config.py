"""
Configuration file for the Spam & Phishing Email Detection System.
Contains paths, random seeds, dataset split ratios, and model hyperparameters.
"""

from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
DEMO_SAMPLES_DIR = DATA_DIR / "demo_samples"

MODELS_DIR = BASE_DIR / "models"
CLASSICAL_MODELS_DIR = MODELS_DIR / "classical"
TRANSFORMER_MODEL_DIR = MODELS_DIR / "distilbert_spam"

REPORTS_DIR = BASE_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Ensure directories exist
for _dir in [
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    DEMO_SAMPLES_DIR,
    CLASSICAL_MODELS_DIR,
    TRANSFORMER_MODEL_DIR,
    FIGURES_DIR,
]:
    _dir.mkdir(parents=True, exist_ok=True)

# Reproducibility
RANDOM_SEED = 42

# Dataset split ratios (70% train, 15% validation, 15% test)
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Preprocessing settings
USE_LEMMATIZATION = True
REMOVE_STOPWORDS = False  # Keep stopwords like 'not', 'you', 'your', 'free' which carry spam/phishing signal

# Feature representation settings
MAX_FEATURES_BOW = 10000
MAX_FEATURES_TFIDF = 15000
NGRAM_RANGE = (1, 2)
SVD_COMPONENTS = 100  # For LSA/dense embedding representation

# Transformer settings (CPU-friendly)
TRANSFORMER_MODEL_NAME = "distilbert-base-uncased"
TRANSFORMER_MAX_LENGTH = 128
TRANSFORMER_BATCH_SIZE = 16
TRANSFORMER_EPOCHS = 2
TRANSFORMER_LR = 2e-5
TRANSFORMER_TRAIN_SUBSAMPLE = 2500  # Subsample for CPU-friendly fine-tuning
TRANSFORMER_VAL_SUBSAMPLE = 500

# Label mapping
LABEL_MAP = {"ham": 0, "spam": 1}
INV_LABEL_MAP = {0: "Not Spam", 1: "Spam"}
