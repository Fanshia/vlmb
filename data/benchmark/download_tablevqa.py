"""
Download TableVQA-Bench from HuggingFace.
Dataset: terryoo/TableVQA-Bench
Splits: fintabnetqa (250), vtabfact (250), vwtq (750), vwtq_syn (250) = 1500 total

Output: data/benchmark/tablevqa/{images/, metadata.json}
"""

import io
import json
import urllib.request
from pathlib import Path

import pandas as pd
from PIL import Image

OUT_DIR = Path(__file__).parent / "tablevqa"
IMG_DIR = OUT_DIR / "images"
OUT_DIR.mkdir(parents=True, exist_ok=True)
IMG_DIR.mkdir(exist_ok=True)

DATASET = "terryoo/TableVQA-Bench"


def get_parquet_urls(dataset: str) -> list[dict]:
    api = f"https://datasets-server.huggingface.co/parquet?dataset={dataset}"
    with urllib.request.urlopen(api) as r:
        info = json.loads(r.read())
    return info["parquet_files"]


def load_image_bytes(cell) -> bytes:
    if isinstance(cell, dict):
        return cell.get("bytes") or cell.get("path")
    return bytes(cell)


def main():
    meta_path = OUT_DIR / "metadata.json"
    if meta_path.exists():
        print("metadata.json already exists — skipping.")
        return

    print(f"Querying HuggingFace API for {DATASET} ...")
    parquet_files = get_parquet_urls(DATASET)
    print(f"Found {len(parquet_files)} parquet file(s)")

    records = []
    for pf in parquet_files:
        split = pf["split"]    # fintabnetqa / vtabfact / vwtq / vwtq_syn
        url   = pf["url"]
        print(f"\nDownloading split={split} from {url} ...")

        with urllib.request.urlopen(url) as r:
            buf = io.BytesIO(r.read())
        df = pd.read_parquet(buf)
        print(f"  {len(df)} rows, columns: {list(df.columns)}")

        for i, row in df.iterrows():
            idx   = len(records)
            fname = f"{idx:05d}.jpg"
            img_path = IMG_DIR / fname

            # Save image
            if not img_path.exists():
                try:
                    img_bytes = load_image_bytes(row["image"])
                    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                    img.save(img_path, "JPEG", quality=92)
                except Exception as e:
                    print(f"  [WARN] could not save image {idx}: {e}")
                    continue

            records.append({
                "image_path":          str(img_path),
                "qa_id":               str(row.get("qa_id", "")),
                "question":            str(row.get("question", "")),
                "answer":              str(row.get("gt", "")),
                "split":               split,
                "text_html_table":     str(row.get("text_html_table", "")),
                "source":              "tablevqa",
            })

        print(f"  Total records so far: {len(records)}")

    with open(meta_path, "w") as f:
        json.dump(records, f, indent=2)

    from collections import Counter
    by_split = Counter(r["split"] for r in records)
    print(f"\nDone. {len(records)} samples saved to {OUT_DIR}")
    print("By split:", dict(by_split))


if __name__ == "__main__":
    main()
