"""Train the lightweight TF-IDF + Logistic Regression safety classifier.

Reads synthetic labeled examples from `ml/training_data.csv`, splits into
disjoint training and test sets (preventing data leakage), trains a scikit-learn
Pipeline, evaluates held-out metrics, and persists the model and metrics JSON
under `ml/saved_model/`.

Note:
    The included dataset is synthetic and small; evaluation metrics reflect only
    this synthetic benchmark and must not be claimed as real-world performance.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "training_data.csv"
SAVED_MODEL_DIR = BASE_DIR / "saved_model"
MODEL_PATH = SAVED_MODEL_DIR / "safety_classifier.joblib"
METRICS_PATH = SAVED_MODEL_DIR / "metrics.json"


def train_and_save(
    data_path: Path = DATA_PATH,
    model_path: Path = MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
) -> dict:
    """Train the TF-IDF + LogisticRegression pipeline and persist artifacts."""
    df = pd.read_csv(data_path)
    df = df.dropna(subset=["text", "label"]).drop_duplicates(subset=["text"]).reset_index(drop=True)

    texts = df["text"].astype(str).tolist()
    labels = df["label"].astype(int).tolist()

    # Split BEFORE vectorization to guarantee zero leakage between train and test sets.
    x_train, x_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.25,
        random_state=42,
        stratify=labels,
    )

    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    max_features=3000,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )

    pipeline.fit(x_train, y_train)

    y_pred = pipeline.predict(x_test)
    y_prob = pipeline.predict_proba(x_test)[:, 1]

    metrics = {
        "model_type": "TfidfVectorizer + LogisticRegression",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_unique_samples": len(texts),
        "train_samples": len(x_train),
        "test_samples": len(x_test),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "disclaimer": (
            "Trained on a small synthetic labeled dataset for supplementary risk "
            "scoring only; metrics do not represent real-world call performance."
        ),
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    results = train_and_save()
    print(json.dumps(results, indent=2))
