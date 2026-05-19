"""
evaluate_model.py
Evaluates the fuzzy sentiment analysis system on the IMDB dataset.
Saves results to models/evaluation_report.json
"""

import os, json
import pandas as pd
import numpy as np
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score
)
from sklearn.model_selection import train_test_split

from download_dataset import ensure_dataset
from utils.preprocessor import full_pipeline
from utils.feature_extractor import extract_features
from utils.fuzzy_engine import infer, score_to_label

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
REPORT_PATH = os.path.join(MODELS_DIR, "evaluation_report.json")


def fuzzy_predict(text: str) -> str:
    prep = full_pipeline(text)
    feats = extract_features(prep)
    result = infer(
        feats["sentiment_score"],
        feats["negation_density"],
        feats["intensifier_ratio"],
    )
    # Map to binary for IMDB evaluation
    if result.label in ("Very Positive", "Positive"):
        return "positive"
    elif result.label in ("Very Negative", "Negative"):
        return "negative"
    else:
        return "neutral"


def run_evaluation(sample_size: int = 500):
    os.makedirs(MODELS_DIR, exist_ok=True)

    csv_path = ensure_dataset()
    df = pd.read_csv(csv_path)
    df = df.dropna(subset=["review", "sentiment"])
    df["sentiment"] = df["sentiment"].str.lower().str.strip()

    # Use a stratified sample for speed
    pos = df[df["sentiment"] == "positive"].sample(
        min(sample_size // 2, len(df[df["sentiment"] == "positive"])),
        random_state=42
    )
    neg = df[df["sentiment"] == "negative"].sample(
        min(sample_size // 2, len(df[df["sentiment"] == "negative"])),
        random_state=42
    )
    sample = pd.concat([pos, neg]).sample(frac=1, random_state=42)

    print(f"Evaluating on {len(sample)} samples …")
    y_true, y_pred = [], []
    for i, (_, row) in enumerate(sample.iterrows()):
        if i % 50 == 0:
            print(f"  {i}/{len(sample)}")
        y_true.append(row["sentiment"])
        y_pred.append(fuzzy_predict(row["review"]))

    # Only evaluate on positive/negative (ignore neutral predictions)
    labels = ["positive", "negative"]
    acc = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred,
                                   labels=labels, output_dict=True,
                                   zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()

    result = {
        "accuracy": round(acc, 4),
        "classification_report": report,
        "confusion_matrix": cm,
        "labels": labels,
        "sample_size": len(sample),
    }

    with open(REPORT_PATH, "w") as f:
        json.dump(result, f, indent=2)

    print(f"\nAccuracy: {acc:.4f}")
    print(classification_report(y_true, y_pred, labels=labels, zero_division=0))
    print(f"Report saved → {REPORT_PATH}")
    return result


if __name__ == "__main__":
    run_evaluation(sample_size=500)
