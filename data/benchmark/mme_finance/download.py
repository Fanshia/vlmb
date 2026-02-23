"""
Download MME-Finance (English subset) from HuggingFace.
  - MMfin.tsv  : 1,171 QA rows (index, image_path, image_type,
                  image_style, task_category, question, answer)
  - MMfin.zip  : images (74 MB)

We sample N_SAMPLES stratified by image_type, save PNGs, write metadata.json.
"""

import io, json, pickle, random, time, urllib.request, zipfile
from pathlib import Path

import pandas as pd
from PIL import Image

OUT_DIR   = Path(__file__).parent
IMG_DIR   = OUT_DIR / "images"
META_PATH = OUT_DIR / "metadata.json"
IMG_DIR.mkdir(parents=True, exist_ok=True)

N_SAMPLES  = 600
SEED       = 42
HF_BASE    = "https://huggingface.co/datasets/hithink-ai/MME-Finance/resolve/main"
HEADERS    = {"User-Agent": "Mozilla/5.0"}


def fetch(url: str, desc: str, retries: int = 3) -> bytes:
    print(f"Downloading {desc} …")
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            print(f"  {len(data):,} bytes")
            return data
        except Exception as e:
            if attempt == retries - 1:
                raise
            print(f"  retry {attempt+1}: {e}")
            time.sleep(2 ** attempt)


# ── 1. TSV ────────────────────────────────────────────────────────────────────
tsv_bytes = fetch(f"{HF_BASE}/MMfin.tsv", "MMfin.tsv")
df = pd.read_csv(io.BytesIO(tsv_bytes), sep="\t")
print(f"\nLoaded TSV: {len(df)} rows, columns: {list(df.columns)}")
print("image_type distribution:\n", df["image_type"].value_counts().to_string())
print("task_category distribution:\n", df["task_category"].value_counts().to_string())

# drop "Not Applicable"
df = df[df["task_category"] != "Not Applicable"].reset_index(drop=True)
print(f"\nAfter filter: {len(df)} rows")

# stratified sample by image_type
random.seed(SEED)
sampled = (
    df.groupby("image_type", group_keys=False)
      .apply(lambda g: g.sample(
          n=min(len(g), max(1, int(round(N_SAMPLES * len(g) / len(df))))),
          random_state=SEED))
)
# top up / trim to exactly N_SAMPLES
if len(sampled) < N_SAMPLES:
    extra = df[~df.index.isin(sampled.index)].sample(
        N_SAMPLES - len(sampled), random_state=SEED)
    sampled = pd.concat([sampled, extra])
sampled = sampled.sample(frac=1, random_state=SEED).head(N_SAMPLES).reset_index(drop=True)
print(f"Sampled {len(sampled)} rows")
print("Sampled image_type:\n", sampled["image_type"].value_counts().to_string())

# ── 2. Images zip ─────────────────────────────────────────────────────────────
zip_bytes = fetch(f"{HF_BASE}/MMfin.zip", "MMfin.zip (74 MB)")

saved, failed = 0, 0
try:
    zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
    zip_names = set(zf.namelist())

    for _, row in sampled.iterrows():
        img_key  = row["image_path"].lstrip("/")
        safe_key = img_key.replace("/", "_")
        out_path = IMG_DIR / f"{safe_key}.png"

        if out_path.exists():
            saved += 1
            continue

        # try direct path + common prefixes
        candidates = [img_key, f"MMfin/{img_key}", f"images/{img_key}",
                      f"datasets/images/MMfin/{img_key}"]
        img_data = None
        for c in candidates:
            if c in zip_names:
                img_data = zf.read(c)
                break

        if img_data is None:
            # try pickle (HF sometimes wraps in pickle)
            for c in candidates:
                pkl_c = c + ".pkl"
                if pkl_c in zip_names:
                    obj = pickle.loads(zf.read(pkl_c))
                    if isinstance(obj, bytes):
                        img_data = obj
                    break

        if img_data is None:
            print(f"  [WARN] not found in zip: {img_key}")
            failed += 1
            continue

        try:
            img = Image.open(io.BytesIO(img_data)).convert("RGB")
            img.save(str(out_path))
            saved += 1
        except Exception as e:
            print(f"  [WARN] failed to save {img_key}: {e}")
            failed += 1

except zipfile.BadZipFile:
    # might be a pickle of a dict {image_path: bytes}
    print("  ZIP open failed — trying pickle …")
    img_dict = pickle.loads(zip_bytes)
    print(f"  Pickle keys sample: {list(img_dict.keys())[:5]}")

    for _, row in sampled.iterrows():
        img_key  = row["image_path"].lstrip("/")
        safe_key = img_key.replace("/", "_")
        out_path = IMG_DIR / f"{safe_key}.png"

        if out_path.exists():
            saved += 1
            continue

        raw = img_dict.get(img_key) or img_dict.get(f"MMfin/{img_key}")
        if raw is None:
            print(f"  [WARN] not found: {img_key}")
            failed += 1
            continue

        try:
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            img.save(str(out_path))
            saved += 1
        except Exception as e:
            print(f"  [WARN] {img_key}: {e}")
            failed += 1

print(f"\nImages: saved={saved}, failed={failed}")

# ── 3. metadata.json ─────────────────────────────────────────────────────────
records = []
for _, row in sampled.iterrows():
    img_key  = row["image_path"].lstrip("/")
    safe_key = img_key.replace("/", "_")
    out_path = IMG_DIR / f"{safe_key}.png"
    if not out_path.exists():
        continue
    records.append({
        "image_path":    str(out_path),
        "image_type":    row["image_type"],
        "image_style":   row.get("image_style", ""),
        "task_category": row["task_category"],
        "question":      row["question"],
        "answer":        str(row["answer"]),
    })

with open(META_PATH, "w") as f:
    json.dump(records, f, indent=2)

print(f"\nDone. {len(records)} records → {META_PATH}")
print("image_type:", {k: sum(1 for r in records if r["image_type"]==k)
                      for k in df["image_type"].unique()})
print("task_category:", {k: sum(1 for r in records if r["task_category"]==k)
                         for k in df["task_category"].unique()})
