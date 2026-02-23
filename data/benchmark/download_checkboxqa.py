"""
Download CheckboxQA benchmark from Snowflake-Labs GitHub + DocumentCloud PDFs.
Converts PDF pages to PNG images and saves metadata.json.

Only keeps binary (Yes/No) questions for compatibility with Challenge 2.

Output: data/benchmark/checkboxqa/{images/, metadata.json}
"""

import io
import json
import time
import urllib.request
from pathlib import Path

import fitz  # PyMuPDF

OUT_DIR  = Path(__file__).parent / "checkboxqa"
IMG_DIR  = OUT_DIR / "images"
PDF_DIR  = OUT_DIR / "pdfs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
IMG_DIR.mkdir(exist_ok=True)
PDF_DIR.mkdir(exist_ok=True)

GOLD_URL    = "https://raw.githubusercontent.com/Snowflake-Labs/CheckboxQA/main/data/gold.jsonl"
URL_MAP_URL = "https://raw.githubusercontent.com/Snowflake-Labs/CheckboxQA/main/data/document_url_map.json"
BINARY_VALUES = {"yes", "no", "na"}
DPI = 150   # render resolution


def download_text(url):
    with urllib.request.urlopen(url) as r:
        return r.read().decode()


def download_pdf(url, dest_path):
    if dest_path.exists():
        return True
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            dest_path.write_bytes(r.read())
        return True
    except Exception as e:
        print(f"  [WARN] PDF download failed: {e}")
        return False


def pdf_page_to_png(pdf_path, page_idx, out_path):
    if out_path.exists():
        return True
    try:
        doc = fitz.open(str(pdf_path))
        page = doc[page_idx]
        mat = fitz.Matrix(DPI / 72, DPI / 72)
        pix = page.get_pixmap(matrix=mat)
        pix.save(str(out_path))
        doc.close()
        return True
    except Exception as e:
        print(f"  [WARN] PDF render failed: {e}")
        return False


def main():
    meta_path = OUT_DIR / "metadata.json"
    if meta_path.exists():
        print("metadata.json already exists — skipping.")
        return

    print("Downloading gold.jsonl ...")
    rows = [json.loads(l) for l in download_text(GOLD_URL).strip().split("\n")]

    print("Downloading document_url_map.json ...")
    url_map = json.loads(download_text(URL_MAP_URL))

    records = []
    for doc_idx, row in enumerate(rows):
        name     = row["name"]
        doc_info = url_map.get(name)
        if not doc_info:
            print(f"  [SKIP] No URL for {name}")
            continue

        pdf_url   = doc_info["pdf_url"]
        pages_spec = doc_info.get("pages")  # None = all pages; [1,2,...] = specific pages

        # Filter to binary questions only
        binary_anns = [a for a in row["annotations"]
                       if any(v["value"].strip().lower() in BINARY_VALUES
                              for v in a["values"])]
        if not binary_anns:
            continue

        # Download PDF
        pdf_path = PDF_DIR / f"{name}.pdf"
        print(f"[{doc_idx+1}/{len(rows)}] {name} — {len(binary_anns)} binary Qs — downloading PDF...")
        ok = download_pdf(pdf_url, pdf_path)
        if not ok:
            continue
        time.sleep(0.3)  # be polite

        # Determine pages to render
        try:
            doc = fitz.open(str(pdf_path))
            n_pages = len(doc)
            doc.close()
        except Exception as e:
            print(f"  [WARN] Can't open PDF: {e}")
            continue

        if pages_spec:
            # pages_spec is 1-indexed
            page_indices = [p - 1 for p in pages_spec if 0 < p <= n_pages]
        else:
            page_indices = list(range(n_pages))

        # Render pages
        page_images = {}
        for pi in page_indices:
            img_name = f"{name}_p{pi+1:03d}.png"
            img_path = IMG_DIR / img_name
            if pdf_page_to_png(pdf_path, pi, img_path):
                page_images[pi] = str(img_path)

        if not page_images:
            continue

        # Use first rendered page for all questions in this doc
        # (CheckboxQA doesn't annotate which page each Q is on)
        first_img = page_images[min(page_images)]

        for ann in binary_anns:
            gt_values = [v["value"].strip() for v in ann["values"]]
            # Normalize: Yes→yes, No→no, NA→na
            gt = gt_values[0].lower() if gt_values else "na"

            records.append({
                "image_path": first_img,
                "doc_name": name,
                "question": ann["key"],
                "answer": gt,
                "all_page_images": list(page_images.values()),
                "source": "checkboxqa",
            })

    with open(meta_path, "w") as f:
        json.dump(records, f, indent=2)

    from collections import Counter
    ans_dist = Counter(r["answer"] for r in records)
    print(f"\nDone. {len(records)} binary QA pairs from {len(rows)} documents.")
    print(f"Answer distribution: {dict(ans_dist)}")
    print(f"Saved → {OUT_DIR}")


if __name__ == "__main__":
    main()
