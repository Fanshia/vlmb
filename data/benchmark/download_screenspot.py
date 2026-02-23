"""
Download ScreenSpot benchmark dataset from HuggingFace.
Saves images + metadata.json in data/benchmark/screenspot/
"""

import io
import json
import urllib.request
from pathlib import Path

import pandas as pd
from PIL import Image


DATASET = "rootsautomation/ScreenSpot"
OUT_DIR = Path(__file__).parent / "screenspot"


def get_parquet_urls(dataset: str) -> list[str]:
    api = f"https://datasets-server.huggingface.co/parquet?dataset={dataset}"
    with urllib.request.urlopen(api) as r:
        info = json.loads(r.read())
    return [p["url"] for p in info["parquet_files"]]


def load_image_bytes(cell) -> bytes:
    """Handle HF image column: dict with 'bytes' key, or raw bytes."""
    if isinstance(cell, dict):
        return cell["bytes"]
    return bytes(cell)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    img_dir = OUT_DIR / "images"
    img_dir.mkdir(exist_ok=True)

    meta_path = OUT_DIR / "metadata.json"
    if meta_path.exists():
        print("metadata.json already exists — skipping download.")
        return

    print(f"Querying HuggingFace API for {DATASET} ...")
    urls = get_parquet_urls(DATASET)
    print(f"Found {len(urls)} parquet file(s)")

    records = []
    for url in urls:
        print(f"Downloading {url} ...")
        with urllib.request.urlopen(url) as r:
            buf = io.BytesIO(r.read())
        df = pd.read_parquet(buf)
        print(f"  {len(df)} rows, columns: {list(df.columns)}")

        for i, row in df.iterrows():
            idx = len(records)
            fname = f"{idx:05d}.png"
            img_path = img_dir / fname

            # Save image
            if not img_path.exists():
                try:
                    img_bytes = load_image_bytes(row["image"])
                    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                    img.save(img_path)
                except Exception as e:
                    print(f"  [WARN] could not save image {idx}: {e}")
                    continue

            # Bbox: ScreenSpot stores [x1, y1, x2, y2] normalized
            bbox = list(row["bbox"])
            x1, y1, x2, y2 = bbox
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2

            records.append({
                "image_path": str(img_path),
                "instruction": str(row["instruction"]),
                "question": f"Where is '{row['instruction']}'? Click on it.",
                "answer": json.dumps({"bbox": bbox, "cx": round(cx, 4), "cy": round(cy, 4)}),
                "data_type": str(row.get("data_type", "")),
                "data_source": str(row.get("data_source", "")),
                "file_name": str(row.get("file_name", fname)),
                "source": "screenspot",
            })

        print(f"  Saved {len(records)} records so far")

    with open(meta_path, "w") as f:
        json.dump(records, f, indent=2)

    print(f"\nDone. {len(records)} samples saved to {OUT_DIR}")

    # Summary
    from collections import Counter
    sources = Counter(r["data_source"] for r in records)
    types   = Counter(r["data_type"]   for r in records)
    print("\nBy data_source:", dict(sources))
    print("By data_type  :", dict(types))


if __name__ == "__main__":
    main()
