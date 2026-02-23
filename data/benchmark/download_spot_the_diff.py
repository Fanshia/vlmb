"""
Download and process nimapourjafar/mm_spot_the_diff from HuggingFace.
Builds a balanced evaluation set (~306 items: ~153 no-diff + ~153 has-diff).
"""

import os
import io
import json
import random
import urllib.request

import numpy as np
import pandas as pd
from PIL import Image

PARQUET_API  = "https://datasets-server.huggingface.co/parquet?dataset=nimapourjafar/mm_spot_the_diff"
BASE_DIR     = "/Users/xiafan/vlmb/data/benchmark/spot_the_diff"
IMAGE_DIR    = os.path.join(BASE_DIR, "images")
META_PATH    = os.path.join(BASE_DIR, "metadata.json")
STD_QUESTION = "Are these two images identical? If not, describe what changed."
RANDOM_SEED  = 42

random.seed(RANDOM_SEED)

print("Fetching parquet file list ...")
with urllib.request.urlopen(PARQUET_API) as resp:
    api_data = json.loads(resp.read().decode())

parquet_urls = [e["url"] for e in api_data["parquet_files"]]
print(f"Found {len(parquet_urls)} file(s)")

dfs = []
for url in parquet_urls:
    print(f"  Downloading {url.split('/')[-1][:40]} ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as resp:
        buf = io.BytesIO(resp.read())
    dfs.append(pd.read_parquet(buf))

df = pd.concat(dfs, ignore_index=True)
print(f"Total rows: {len(df)}")

def extract_images(images_field):
    imgs = []
    for item in images_field:
        if isinstance(item, dict):
            raw = item.get("bytes") or item.get("path")
        else:
            raw = bytes(item)
        imgs.append(Image.open(io.BytesIO(raw)).convert("RGB"))
    return imgs[0], imgs[1]

def extract_qa(data_field):
    question = answer = None
    for entry in data_field:
        r, m, c = entry.get("role",""), entry.get("modality",""), entry.get("data","")
        if r == "user" and m == "text":
            question = c
        elif r == "assistant" and m == "text":
            answer = c
    return question, answer

print("Parsing rows ...")
no_diff_recs, has_diff_recs = [], []

for idx, row in df.iterrows():
    try:
        img_a, img_b = extract_images(row["images"])
        question, answer = extract_qa(row["data"])
        if not question or not answer:
            continue
        has_diff = "no difference" not in answer.lower()
        rec = dict(img_a=img_a, img_b=img_b,
                   original_question=question, original_answer=answer, has_diff=has_diff)
        (has_diff_recs if has_diff else no_diff_recs).append(rec)
    except Exception as e:
        print(f"  [WARN] row {idx}: {e}")

print(f"  no-diff: {len(no_diff_recs)}  has-diff: {len(has_diff_recs)}")

n = min(len(no_diff_recs), len(has_diff_recs))
random.shuffle(has_diff_recs)
balanced = no_diff_recs[:n] + has_diff_recs[:n]
random.shuffle(balanced)
print(f"Balanced set: {len(balanced)} ({n} each)")

os.makedirs(IMAGE_DIR, exist_ok=True)
metadata = []
for i, rec in enumerate(balanced):
    pa = os.path.join(IMAGE_DIR, f"{i:05d}_a.png")
    pb = os.path.join(IMAGE_DIR, f"{i:05d}_b.png")
    rec["img_a"].save(pa)
    rec["img_b"].save(pb)
    metadata.append({
        "image_path_a": pa, "image_path_b": pb,
        "has_diff": rec["has_diff"],
        "original_question": rec["original_question"],
        "original_answer": rec["original_answer"],
        "question": STD_QUESTION,
        "answer": rec["original_answer"] if rec["has_diff"] else "Yes",
    })
    if (i + 1) % 50 == 0:
        print(f"  Saved {i+1}/{len(balanced)} ...", flush=True)

with open(META_PATH, "w") as f:
    json.dump(metadata, f, indent=2)

print(f"\nDone. {len(metadata)} pairs → {META_PATH}")
print(f"  no-diff: {sum(1 for m in metadata if not m['has_diff'])}")
print(f"  has-diff: {sum(1 for m in metadata if m['has_diff'])}")
