"""
Download ChartQA test split from HuggingFace.
Dataset: ahmed-masry/ChartQA
Test split: 2500 samples (human + augmented question types)

Images are embedded in the parquet file.
Output: data/benchmark/chartqa/{images/, metadata.json}
"""

import io
import json
import urllib.request
from pathlib import Path
from collections import Counter

import pandas as pd
from PIL import Image

OUT_DIR = Path(__file__).parent / "chartqa"
IMG_DIR = OUT_DIR / "images"
OUT_DIR.mkdir(parents=True, exist_ok=True)
IMG_DIR.mkdir(exist_ok=True)

DATASET = "ahmed-masry/ChartQA"


def get_parquet_urls(dataset: str) -> list[dict]:
    api = f"https://datasets-server.huggingface.co/parquet?dataset={dataset}"
    with urllib.request.urlopen(api) as r:
        info = json.loads(r.read())
    return info["parquet_files"]


def load_image_bytes(cell) -> bytes | None:
    if cell is None:
        return None
    if isinstance(cell, dict):
        return cell.get("bytes")
    if isinstance(cell, bytes):
        return cell
    return None


def main():
    meta_path = OUT_DIR / "metadata.json"
    if meta_path.exists():
        print("metadata.json already exists — skipping.")
        return

    print(f"Querying HuggingFace API for {DATASET} ...")
    parquet_files = get_parquet_urls(DATASET)
    print(f"Found {len(parquet_files)} parquet file(s):")
    for pf in parquet_files:
        print(f"  split={pf['split']}  url={pf['url']}")

    # Only download test split for evaluation
    test_files = [pf for pf in parquet_files if pf["split"] == "test"]
    if not test_files:
        print("No test split found — downloading all splits.")
        test_files = parquet_files

    records = []
    for pf in test_files:
        split = pf["split"]
        url   = pf["url"]
        print(f"\nDownloading split={split} ({url}) ...")

        with urllib.request.urlopen(url) as r:
            buf = io.BytesIO(r.read())
        df = pd.read_parquet(buf)
        print(f"  {len(df)} rows, columns: {list(df.columns)}")

        for i, row in df.iterrows():
            idx   = len(records)
            fname = f"{idx:05d}.png"
            img_path = IMG_DIR / fname

            if not img_path.exists():
                try:
                    img_bytes = load_image_bytes(row.get("image"))
                    if img_bytes is None:
                        print(f"  [WARN] no image bytes for row {i}")
                        continue
                    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                    img.save(img_path, "PNG")
                except Exception as e:
                    print(f"  [WARN] could not save image {idx}: {e}")
                    continue

            records.append({
                "image_path": str(img_path),
                "imgname":    str(row.get("imgname", "")),
                "question":   str(row.get("query", "")),
                "answer":     str(row.get("label", "")),
                "type":       str(row.get("type", "")),   # "human" or "augmented"
                "split":      split,
                "source":     "chartqa",
            })

        print(f"  Total records so far: {len(records)}")

    with open(meta_path, "w") as f:
        json.dump(records, f, indent=2)

    print(f"\nDone. {len(records)} samples saved to {OUT_DIR}")
    print("By type:", dict(Counter(r["type"] for r in records)))


if __name__ == "__main__":
    main()
