"""
Download the VLMs-Are-Blind benchmark dataset from HuggingFace.
Uses direct parquet download (bypasses datasets library) to avoid _lzma dependency.

Saves images to data/benchmark/<task_slug>/images/ and metadata.json per task.

Usage:
    python data/benchmark/download.py
"""

import io
import json
import re
import urllib.request
from pathlib import Path

import pandas as pd
from PIL import Image
from tqdm import tqdm

OUT_DIR = Path(__file__).parent

PARQUET_URLS = [
    "https://huggingface.co/datasets/XAI/vlmsareblind/resolve/main/data/valid-00000-of-00001.parquet",
]


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def download_parquet(url: str) -> pd.DataFrame:
    print(f"Downloading {url} ...")
    with urllib.request.urlopen(url) as resp:
        data = resp.read()
    return pd.read_parquet(io.BytesIO(data))


def main():
    frames = [download_parquet(url) for url in PARQUET_URLS]
    df = pd.concat(frames, ignore_index=True)
    print(f"Total rows: {len(df)}")
    print("Columns:", list(df.columns))
    print("Tasks:", df["task"].unique().tolist())

    records_by_task: dict[str, list] = {}

    for i, row in tqdm(df.iterrows(), total=len(df), desc="Saving images"):
        task_slug = slugify(row["task"])
        img_dir   = OUT_DIR / task_slug / "images"
        img_dir.mkdir(parents=True, exist_ok=True)

        img_path = img_dir / f"{i:05d}.png"

        # image column is a dict with {"bytes": b"...", "path": "..."}
        img_bytes = row["image"]
        if isinstance(img_bytes, dict):
            img_bytes = img_bytes.get("bytes") or img_bytes.get("path")
        if isinstance(img_bytes, bytes):
            Image.open(io.BytesIO(img_bytes)).save(str(img_path))
        else:
            print(f"  [WARN] row {i}: unexpected image type {type(img_bytes)}, skipping")
            continue

        record = {
            "image_path":  str(img_path),
            "task":        row["task"],
            "task_slug":   task_slug,
            "prompt":      row["prompt"],
            "groundtruth": str(row["groundtruth"]),
            "metadata":    row.get("metadata", ""),
            "split":       row.get("split", "valid"),
        }
        records_by_task.setdefault(task_slug, []).append(record)

    # Save per-task metadata
    all_records = []
    for task_slug, records in records_by_task.items():
        meta_path = OUT_DIR / task_slug / "metadata.json"
        with open(meta_path, "w") as f:
            json.dump(records, f, indent=2)
        print(f"  {task_slug}: {len(records)} samples")
        all_records.extend(records)

    # Save combined metadata
    combined_path = OUT_DIR / "metadata_all.json"
    with open(combined_path, "w") as f:
        json.dump(all_records, f, indent=2)

    print(f"\nDone. {len(all_records)} total samples saved to {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
