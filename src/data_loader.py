"""
Layer 2: Data Layer
Downloads, loads, unifies, deduplicates, and splits the datasets into
stratified train (70%), validation (15%), and test (15%) sets.
Deduplication is performed BEFORE splitting to prevent data leakage.
"""

import io
import zipfile
import urllib.request
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
import config


UCI_SMS_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
ENRON_EMAIL_URL = "https://raw.githubusercontent.com/MWiechmann/enron_spam_data/master/enron_spam_data.csv"


def download_uci_sms(raw_dir: Path) -> pd.DataFrame:
    """Download and parse the UCI SMS Spam Collection."""
    sms_path = raw_dir / "SMSSpamCollection"
    if not sms_path.exists():
        print(f"Downloading UCI SMS Spam Collection from {UCI_SMS_URL}...")
        req = urllib.request.Request(UCI_SMS_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            with zipfile.ZipFile(io.BytesIO(resp.read())) as zf:
                zf.extract("SMSSpamCollection", path=raw_dir)
    df = pd.read_csv(sms_path, sep="\t", header=None, names=["label_name", "text"], encoding="utf-8")
    df["label"] = df["label_name"].map(config.LABEL_MAP)
    df["source"] = "uci_sms"
    return df[["text", "label", "label_name", "source"]]


def download_enron_email(raw_dir: Path, max_rows: int = 6000) -> pd.DataFrame:
    """Download and parse a subset of the Enron-Spam email dataset."""
    email_path = raw_dir / "enron_spam_data.csv"
    if not email_path.exists():
        print(f"Downloading Enron-Spam dataset from {ENRON_EMAIL_URL}...")
        req = urllib.request.Request(ENRON_EMAIL_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            email_path.write_bytes(resp.read())

    df = pd.read_csv(email_path, encoding="utf-8", on_bad_lines="skip")
    # Combine Subject and Message into a single text field
    subject = df.get("Subject", pd.Series([""] * len(df))).fillna("").astype(str)
    message = df.get("Message", pd.Series([""] * len(df))).fillna("").astype(str)
    df["text"] = (subject + " " + message).str.strip()
    df["label_name"] = df["Spam/Ham"].astype(str).str.lower().str.strip()
    df = df[df["label_name"].isin(["ham", "spam"])].copy()
    df["label"] = df["label_name"].map(config.LABEL_MAP)
    df["source"] = "enron_email"

    # Stratified subsample so total dataset size is fast for CPU training
    if len(df) > max_rows:
        df, _ = train_test_split(
            df, train_size=max_rows, stratify=df["label"], random_state=config.RANDOM_SEED
        )
    return df[["text", "label", "label_name", "source"]]


def load_and_prepare_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load both datasets, unify schema, remove missing/duplicate texts,
    and perform stratified 70/15/15 train/val/test split.
    """
    frames = []
    try:
        sms_df = download_uci_sms(config.RAW_DATA_DIR)
        print(f"Loaded UCI SMS: {len(sms_df)} rows")
        frames.append(sms_df)
    except Exception as e:
        print(f"Warning: Could not download UCI SMS ({e})")

    try:
        email_df = download_enron_email(config.RAW_DATA_DIR, max_rows=6000)
        print(f"Loaded Enron Email: {len(email_df)} rows")
        frames.append(email_df)
    except Exception as e:
        print(f"Warning: Could not download Enron Email ({e})")

    if not frames:
        raise RuntimeError("No datasets could be loaded. Check internet connection or data/raw/.")

    unified = pd.concat(frames, ignore_index=True)
    unified["text"] = unified["text"].astype(str).str.strip()
    unified = unified[unified["text"].str.len() > 0].dropna(subset=["text", "label"])

    # Deduplicate BEFORE splitting to prevent data leakage
    before_dedup = len(unified)
    unified = unified.drop_duplicates(subset=["text"]).reset_index(drop=True)
    print(f"Unified dataset: {before_dedup} -> {len(unified)} rows after deduplication.")

    unified.to_csv(config.PROCESSED_DATA_DIR / "unified_dataset.csv", index=False)

    # Stratified split: 70% train, 15% val, 15% test
    train_df, temp_df = train_test_split(
        unified,
        test_size=(config.VAL_RATIO + config.TEST_RATIO),
        stratify=unified["label"],
        random_state=config.RANDOM_SEED,
    )
    val_rel = config.VAL_RATIO / (config.VAL_RATIO + config.TEST_RATIO)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=(1.0 - val_rel),
        stratify=temp_df["label"],
        random_state=config.RANDOM_SEED,
    )

    train_df.to_csv(config.PROCESSED_DATA_DIR / "train.csv", index=False)
    val_df.to_csv(config.PROCESSED_DATA_DIR / "val.csv", index=False)
    test_df.to_csv(config.PROCESSED_DATA_DIR / "test.csv", index=False)

    print(f"Saved splits -> Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    return unified, train_df, val_df, test_df


if __name__ == "__main__":
    load_and_prepare_data()
