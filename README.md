# Credit Card Fraud Detection
### Imbalanced Classification · Feature Engineering · SMOTE · XGBoost · Isolation Forest

---

## Overview

A complete, end-to-end machine learning pipeline for detecting credit card fraud on a severely
imbalanced real-world dataset (0.58% fraud rate). The project compares three approaches —
a naive baseline, a supervised SMOTE + XGBoost pipeline, and an unsupervised Isolation Forest —
and frames the results in terms of business impact.

**Core problem:** A model that predicts "not fraud" for every transaction achieves 99.4% accuracy
but catches zero fraud. This project demonstrates why accuracy is a misleading metric on
imbalanced data, and how to fix it.

---

## Results

| Model | Fraud Recall | PR-AUC | Frauds Caught | False Alarms | Labels needed? |
|---|---|---|---|---|---|
| Baseline Logistic Regression | 0.00% | 0.1816 | 0 / 2,145 | — | Yes |
| **XGBoost + SMOTE** | **74.80%** | **0.8690** | **1,605 / 2,145** | **191** | Yes |
| Isolation Forest | 19.90% | 0.0490 | 427 / 2,145 | 4,900 | **No** |

**Best supervised model:** XGBoost + SMOTE — 378% improvement in PR-AUC over baseline
**Key engineered feature:** `is_night` — the single most important predictor (importance ~0.54)

---

## Dataset

**Source:** [Simulated Credit Card Transactions — Kaggle (kartik2112)](https://www.kaggle.com/datasets/kartik2112/fraud-detection)

Generated using the Sparknov simulation tool. Covers 1,000 customers across 800 merchants over 6 months.

| | Train | Test |
|---|---|---|
| Total rows | 1,296,675 | 555,719 |
| Fraud rows | 7,506 (0.58%) | 2,145 (0.39%) |
| Features | 23 readable columns | same |

Unlike the standard ULB creditcard.csv dataset (which anonymises features as V1–V28),
this dataset has fully readable columns — enabling real feature engineering.

**Key columns:**
```
trans_date_trans_time   transaction timestamp
merchant                merchant name
category                grocery_pos, entertainment, travel etc.
amt                     transaction amount in USD
gender, dob, job        customer profile
lat, long               customer home coordinates
merch_lat, merch_long   merchant coordinates
is_fraud                target (0 = legit, 1 = fraud)
```

---

## Engineered Features

Six new features were created from raw data. The top two by model importance
were both engineered — not present in the original dataset.

| Feature | Source | Importance | Insight |
|---|---|---|---|
| `is_night` | hour of trans_date_trans_time | **#1 (0.54)** | Fraud spikes 10pm–5am |
| `amt` | raw column | #2 (0.19) | Fraud amounts differ from legit |
| `is_weekend` | day of week | #3 (0.10) | Weekend fraud pattern |
| `hour` | trans_date_trans_time | #4 | Time-of-day signal |
| `age` | dob vs transaction date | #7 | Customer age at transaction time |
| `distance` | √((lat−merch_lat)² + (long−merch_long)²) | #11 | Distance from home to merchant |

---

## Project Structure

```
fraud-detection/
├── fraudTrain.csv              ← download from Kaggle
├── fraudTest.csv               ← download from Kaggle
├── 01_eda.py                   ← exploratory data analysis
├── 02_baseline.py              ← logistic regression baseline
├── 03_smote_xgboost.py         ← SMOTE oversampling + XGBoost
├── 04_isolation_forest.py      ← unsupervised anomaly detection
├── 05_report.py                ← final comparison + business impact
├── requirements.txt
└── README.md
```

---

## Setup & Run

**1. Install dependencies**
```bash
pip install -r requirements.txt
```

**2. Download dataset**

Go to https://www.kaggle.com/datasets/kartik2112/fraud-detection
Download and unzip — place `fraudTrain.csv` and `fraudTest.csv` in the project folder.

**3. Run in order**
```bash
python 01_eda.py
python 02_baseline.py
python 03_smote_xgboost.py
python 04_isolation_forest.py
python 05_report.py
```

Each script saves charts as `.png` files in the same folder.

---

## Methodology

### Why not accuracy?
With 0.58% fraud, a model that always predicts "not fraud" gets 99.4% accuracy
and catches zero fraud. **PR-AUC** is the primary metric here — it measures only
how well the model finds the minority class, ignoring the easy majority.

### Why SMOTE?
The training set has 1,289,169 legitimate vs 7,506 fraud transactions (ratio 172:1).
SMOTE (Synthetic Minority Over-sampling Technique) creates synthetic fraud samples
by interpolating between existing fraud examples in feature space, giving XGBoost
enough fraud signal to learn from.

> Critical implementation note: SMOTE is applied **after** the train/test split —
> never before. Applying it before would leak synthetic samples derived from test
> data into training, inflating scores artificially.

### Why XGBoost?
Fraud patterns are non-linear — a $500 transaction at 2am from a merchant
300km away is suspicious *in combination*, not individually. XGBoost captures
these feature interactions through gradient boosted trees; Logistic Regression cannot.

### Why Isolation Forest?
Isolation Forest detects anomalies without any labels. It asks "how unusual is
this transaction?" by measuring how quickly it gets isolated in a random tree.
Lower recall than XGBoost is expected — the tradeoff is zero label dependency,
making it useful for detecting new, unseen fraud patterns.

---

## Business Impact

At the XGBoost + SMOTE optimal threshold (0.90):

- **1,605 frauds caught** out of 2,145 in the test set
- Only **191 false alarms** across 553,574 legitimate transactions
- False alarm rate: **0.03%** — 99.97% of legitimate transactions pass through untouched
- Estimated fraud recovered vs review cost: strongly net positive

---

## Key Learnings

- Accuracy is a useless metric on imbalanced data — always report PR-AUC, Recall, F1
- Feature engineering matters more than model choice — `is_night` outweighed all raw features
- SMOTE must only be applied on training data — before splitting is data leakage
- Threshold tuning is not optional — the default 0.5 is rarely optimal for fraud
- Supervised and unsupervised approaches solve different real-world problems

---

## Tech Stack

| Tool | Purpose |
|---|---|
| `pandas` | Data loading and feature engineering |
| `scikit-learn` | Logistic Regression, Isolation Forest, metrics |
| `imbalanced-learn` | SMOTE oversampling |
| `xgboost` | Gradient boosted classifier |
| `matplotlib / seaborn` | Visualisations |

---


## Author

**Md Ferdous Rahman** — Data Science Portfolio Project, April 2026
