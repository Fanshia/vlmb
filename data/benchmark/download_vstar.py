"""
Download V*Bench from HuggingFace (craigwu/vstar_bench).
191 high-resolution image VQA pairs, two categories:
  - direct_attributes (115): attribute recognition (color, material, etc.)
  - relative_position (76): spatial relationship (left/right of)

Parquet contains image filenames; images are downloaded separately.
"""

import io
import json
import os
import time
import urllib.request
from pathlib import Path

import pandas as pd

BASE_DIR   = Path("/Users/xiafan/vlmb/data/benchmark/vstar")
IMAGE_DIR  = BASE_DIR / "images"
META_PATH  = BASE_DIR / "metadata.json"

PARQUET_URL = (
    "https://huggingface.co/datasets/craigwu/vstar_bench"
    "/resolve/refs%2Fconvert%2Fparquet/default/test/0000.parquet"
)
IMAGE_BASE_URL = (
    "https://huggingface.co/datasets/craigwu/vstar_bench/resolve/main/"
)

BASE_DIR.mkdir(parents=True, exist_ok=True)
IMAGE_DIR.mkdir(parents=True, exist_ok=True)


def download_bytes(url: str, retries: int = 3) -> bytes:
    headers = {"User-Agent": "Mozilla/5.0"}
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=30) as resp:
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
print(f"Categories: {df['category'].value_counts().to_dict()}")

metadata = []
for i, row in df.iterrows():
    img_rel   = row["image"]          # e.g. "direct_attributes/sa_4690.jpg"
    category  = row["category"]
    question  = row["text"]
    label     = row["label"]
    qid       = row["question_id"]

    # Local save path: flatten to images/<category>_<filename>
    fname     = img_rel.replace("/", "_")
    local_path = IMAGE_DIR / fname

    if not local_path.exists():
        img_url = IMAGE_BASE_URL + img_rel
        try:
            img_bytes = download_bytes(img_url)
            local_path.write_bytes(img_bytes)
        except Exception as e:
            print(f"  [WARN] row {i}: failed to download {img_url}: {e}")
            continue

    metadata.append({
        "image_path":  str(local_path),
        "category":    category,
        "question_id": qid,
        "question":    question,
        "label":       label,
    })

    if (i + 1) % 20 == 0 or i + 1 == len(df):
        print(f"  {i+1}/{len(df)} done", flush=True)

with open(META_PATH, "w") as f:
    json.dump(metadata, f, indent=2)

print(f"\nDone. {len(metadata)} samples → {META_PATH}")
for cat in df["category"].unique():
    n = sum(1 for m in metadata if m["category"] == cat)
    print(f"  {cat}: {n}")
