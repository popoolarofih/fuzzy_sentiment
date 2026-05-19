"""
download_dataset.py
Downloads the IMDB 50K Movie Reviews dataset.
Primary source: Hugging Face datasets (no login required)
Fallback: generates a synthetic sample for testing
"""

import os
import pandas as pd
import urllib.request
import zipfile
import io

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
CSV_PATH = os.path.join(DATA_DIR, "IMDB_Dataset.csv")

HF_URL = (
    "https://huggingface.co/datasets/ajaykarthick/imdb-movie-reviews"
    "/resolve/main/train.csv"
)

def download_imdb_huggingface():
    """Try to pull train.csv from Hugging Face."""
    print("Attempting download from Hugging Face …")
    os.makedirs(DATA_DIR, exist_ok=True)
    try:
        req = urllib.request.Request(HF_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read()
        df = pd.read_csv(io.StringIO(data.decode("utf-8")))
        # Normalise column names
        df.columns = [c.lower().strip() for c in df.columns]
        if "review" not in df.columns:
            # try renaming
            df = df.rename(columns={df.columns[0]: "review", df.columns[1]: "sentiment"})
        df["sentiment"] = df["sentiment"].astype(str).str.lower().str.strip()
        df = df[["review", "sentiment"]]
        df.to_csv(CSV_PATH, index=False)
        print(f"  Saved {len(df):,} rows → {CSV_PATH}")
        return True
    except Exception as e:
        print(f"  HF download failed: {e}")
        return False


def build_synthetic_dataset(n=5000):
    """
    Build a small synthetic dataset so the system works even offline.
    Words drawn from AFINN lexicon extremes to give realistic signals.
    """
    import random, re
    random.seed(42)

    pos_phrases = [
        "absolutely wonderful film", "brilliant acting throughout",
        "loved every moment of it", "fantastic storyline and great performances",
        "highly recommended masterpiece", "truly outstanding movie",
        "incredible visuals and superb direction", "heartwarming and inspiring story",
        "one of the best films I have ever seen", "perfectly crafted cinema",
        "delightful and engaging from start to finish", "exceptional script",
        "phenomenal cast delivering powerful performances", "beautiful and moving",
    ]
    neg_phrases = [
        "terrible waste of time", "awful acting throughout",
        "boring and completely pointless movie", "dreadful storyline with no depth",
        "poorly directed garbage", "worst film I have ever seen",
        "horrific script and bad special effects", "absolutely dreadful",
        "disappointing and frustrating experience", "badly written and confusing",
        "unwatchable and tedious production", "dull and lifeless performance",
        "horrible dialogue and zero chemistry", "complete disaster of a film",
    ]
    hedged_pos = [
        "fairly good movie overall though slightly slow at parts",
        "quite interesting but not perfect by any means",
        "somewhat enjoyable but could be better",
        "decent enough film with minor flaws",
    ]
    hedged_neg = [
        "not very good and rather disappointing overall",
        "not quite what I expected and somewhat boring",
        "not really impressive and slightly tedious",
    ]

    rows = []
    for _ in range(n // 2):
        p = random.choice(pos_phrases) + ". " + random.choice(pos_phrases + hedged_pos) + "."
        rows.append({"review": p, "sentiment": "positive"})
    for _ in range(n // 2):
        n_ = random.choice(neg_phrases) + ". " + random.choice(neg_phrases + hedged_neg) + "."
        rows.append({"review": n_, "sentiment": "negative"})

    random.shuffle(rows)
    df = pd.DataFrame(rows)
    os.makedirs(DATA_DIR, exist_ok=True)
    df.to_csv(CSV_PATH, index=False)
    print(f"  Synthetic dataset: {len(df):,} rows → {CSV_PATH}")
    return True


def ensure_dataset():
    if os.path.exists(CSV_PATH):
        df = pd.read_csv(CSV_PATH)
        print(f"Dataset already present: {len(df):,} rows")
        return CSV_PATH

    success = download_imdb_huggingface()
    if not success:
        print("Falling back to synthetic dataset …")
        build_synthetic_dataset()
    return CSV_PATH


if __name__ == "__main__":
    path = ensure_dataset()
    df = pd.read_csv(path)
    print(df.head(3))
    print("Sentiment counts:\n", df["sentiment"].value_counts())
