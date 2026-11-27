# Dataset Sources & Data Dictionary

## 1. Sources

1. **UCI SMS Spam Collection**
   - **URL:** `https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip`
   - **Description:** A public set of 5,574 SMS messages tagged as `ham` (legitimate) or `spam`.
   - **Source tag in unified schema:** `uci_sms`

2. **Enron-Spam / Public Email Spam & Phishing Corpus**
   - **URL:** `https://raw.githubusercontent.com/MWiechmann/enron_spam_data/master/enron_spam_data.csv` (or fallback/supplemental phishing email corpus)
   - **Description:** Real-world email messages (subject + body) labeled as `ham` or `spam`.
   - **Source tag in unified schema:** `enron_email`

## 2. Unified Schema & Data Dictionary

All datasets are normalized into a single unified CSV (`data/processed/unified_dataset.csv`) before deduplication and splitting:

| Column | Type | Description | Values / Format |
| :--- | :--- | :--- | :--- |
| `text` | `string` | Raw message text (SMS body or Email subject + body) | Non-empty UTF-8 text |
| `label` | `int` | Binary target class | `0` = Not Spam (Ham), `1` = Spam / Phishing |
| `label_name` | `string` | Human-readable class label | `"ham"` or `"spam"` |
| `source` | `string` | Origin dataset identifier | `"uci_sms"` or `"enron_email"` |
