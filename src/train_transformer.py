"""
Layer 6: Advanced NLP / Transformer Layer
Fine-tunes DistilBERT (distilbert-base-uncased) for binary Spam/Not Spam classification
using a CPU-friendly configuration (subsampling, max_length=128, 2 epochs).
"""

from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.optim import AdamW

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
import config


class SpamTextDataset(Dataset):
    """PyTorch Dataset for tokenized spam/ham texts."""

    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.encodings = tokenizer(
            list(texts),
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = torch.tensor(list(labels), dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def train_distilbert():
    """Fine-tune DistilBERT and save the model and tokenizer."""
    torch.manual_seed(config.RANDOM_SEED)
    np.random.seed(config.RANDOM_SEED)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training DistilBERT on device: {device}")

    train_df = pd.read_csv(config.PROCESSED_DATA_DIR / "train.csv")
    val_df = pd.read_csv(config.PROCESSED_DATA_DIR / "val.csv")

    # CPU-friendly stratified subsample
    if len(train_df) > config.TRANSFORMER_TRAIN_SUBSAMPLE:
        train_df, _ = train_test_split(
            train_df,
            train_size=config.TRANSFORMER_TRAIN_SUBSAMPLE,
            stratify=train_df["label"],
            random_state=config.RANDOM_SEED,
        )
        train_df = train_df.reset_index(drop=True)
    if len(val_df) > config.TRANSFORMER_VAL_SUBSAMPLE:
        val_df, _ = train_test_split(
            val_df,
            train_size=config.TRANSFORMER_VAL_SUBSAMPLE,
            stratify=val_df["label"],
            random_state=config.RANDOM_SEED,
        )
        val_df = val_df.reset_index(drop=True)

    print(f"DistilBERT Train size: {len(train_df)}, Val size: {len(val_df)}")

    tokenizer = AutoTokenizer.from_pretrained(config.TRANSFORMER_MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        config.TRANSFORMER_MODEL_NAME, num_labels=2
    )
    model.to(device)

    train_dataset = SpamTextDataset(
        train_df["text"].astype(str).tolist(),
        train_df["label"].tolist(),
        tokenizer,
        max_length=config.TRANSFORMER_MAX_LENGTH,
    )
    val_dataset = SpamTextDataset(
        val_df["text"].astype(str).tolist(),
        val_df["label"].tolist(),
        tokenizer,
        max_length=config.TRANSFORMER_MAX_LENGTH,
    )

    train_loader = DataLoader(train_dataset, batch_size=config.TRANSFORMER_BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.TRANSFORMER_BATCH_SIZE, shuffle=False)

    optimizer = AdamW(model.parameters(), lr=config.TRANSFORMER_LR)

    for epoch in range(config.TRANSFORMER_EPOCHS):
        model.train()
        total_loss = 0.0
        for step, batch in enumerate(train_loader):
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

            if (step + 1) % 50 == 0:
                print(f"  Epoch {epoch+1}/{config.TRANSFORMER_EPOCHS} | Step {step+1}/{len(train_loader)} | Loss: {loss.item():.4f}")

        # Validation accuracy
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
                preds = torch.argmax(logits, dim=-1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        val_acc = correct / max(total, 1)
        print(f"Epoch {epoch+1} complete | Avg Loss: {total_loss/len(train_loader):.4f} | Val Acc: {val_acc:.4f}")

    model.save_pretrained(config.TRANSFORMER_MODEL_DIR)
    tokenizer.save_pretrained(config.TRANSFORMER_MODEL_DIR)
    print(f"Saved fine-tuned DistilBERT to {config.TRANSFORMER_MODEL_DIR}")


if __name__ == "__main__":
    train_distilbert()
