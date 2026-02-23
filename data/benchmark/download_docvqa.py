"""
Download DocVQA validation split from HuggingFace (pixparse/docvqa-single-page-questions).
1,401 validation samples with embedded images (invoices, forms, reports).
We sample N_SAMPLES for evaluation.

Columns: image, question_id, question, answers (list), data_split, ocr_results, other_metadata
Evaluation metric: ANLS-like normalized match (GT in prediction, case-insensitive)
"""

import io
import json
import random
import time
import urllib.request
from pathlib import Path

import pandas as pd
from PIL import Image

BASE_DIR   = Path("/Users/xiafan/vlmb/data/benchmark/docvqa")
IMAGE_DIR  = BASE_DIR / "images"
META_PATH  = BASE_DIR / "metadata.json"

N_SAMPLES  = 200
SEED       = 42

BASE_DIR.mkdir(parents=True, exist_ok=True)
IMAGE_DIR.mkdir(parents=True, exist_ok=True)

PARQUET_URL = (
    "https://huggingface.co/datasets/pixparse/docvqa-single-page-questions"
    "/resolve/refs%2Fconvert%2Fparquet/default/validation/0000.parquet"
)


def download_bytes(url: str, retries: int = 3) -> bytes:
    headers = {"User-Agent": "Mozilla/5.0"}
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.read()
        except Exception as e:
            if attempt == retries - 1:
                raise
            print(f"    Retry {attempt+1}/{retries} after error: {e}")
            time.sleep(2 ** attempt)


print("Downloading parquet ...")
parquet_bytes = download_bytes(PARQUET_URL)
df = pd.read_parquet(io.BytesIO(parquet_bytes))
print(f"Rows: {len(df)}  Columns: {list(df.columns)}")

# Sample N_SAMPLES from validation split
random.seed(SEED)
sample_df = df.sample(n=min(N_SAMPLES, len(df)), random_state=SEED).reset_index(drop=True)
print(f"Sampled: {len(sample_df)} rows")

metadata = []
for i, row in sample_df.iterrows():
    qid      = str(row["question_id"])
    question = row["question"]
    answers  = list(row["answers"])  # multiple valid answers

    # Image stored as dict {"bytes": b"...", "path": "..."} or raw bytes
    img_data = row["image"]
    if isinstance(img_data, dict):
        img_bytes = img_data.get("bytes") or img_data.get("data")
    else:
        img_bytes = bytes(img_data)

    local_path = IMAGE_DIR / f"{qid}.png"
    if not local_path.exists():
        try:
            img = Image.open(io.BytesIO(img_bytes))
            img.save(str(local_path))
        except Exception as e:
            print(f"  [WARN] {qid}: failed to save image: {e}")
            continue

    metadata.append({
        "image_path":  str(local_path),
        "question_id": qid,
        "question":    question,
        "answers":     answers,
    })

    if (i + 1) % 20 == 0 or i + 1 == len(sample_df):
        print(f"  {i+1}/{len(sample_df)} done", flush=True)

with open(META_PATH, "w") as f:
    json.dump(metadata, f, indent=2)

print(f"\nDone. {len(metadata)} samples → {META_PATH}")
print(f"Images: {len(list(IMAGE_DIR.glob('*.png')))} PNG files in {IMAGE_DIR}")
