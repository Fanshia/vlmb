"""
tile_and_dedup.py
-----------------
1. For each image in MME-Finance:
   - Compute tile_size = floor(height / 10)
   - Slice the image into (tile_size × tile_size) square tiles
     covering the full width (rightmost partial tile is cropped to tile_size)
   - Save tiles to  OUT_DIR / <stem>_r{row}_c{col}.png

2. Deduplicate across ALL tiles (from all images):
   - Compute perceptual hash (pHash, 8×8 DCT) for every tile
   - Keep only the first tile seen for each hash value
   - Copy unique tiles to  DEDUP_DIR

Usage:
    python tile_and_dedup.py

Outputs:
    finetune_data_generate/tiles/       ← all tiles (before dedup)
    finetune_data_generate/tiles_dedup/ ← unique tiles only
"""

import hashlib
import math
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

# ── Paths ──────────────────────────────────────────────────────────────────────

SRC_DIR  = Path("/Users/xiafan/vlmb/data/benchmark/mme_finance/images")
OUT_DIR  = Path(__file__).parent / "tiles"
DEDUP_DIR = Path(__file__).parent / "tiles_dedup"

OUT_DIR.mkdir(parents=True, exist_ok=True)
DEDUP_DIR.mkdir(parents=True, exist_ok=True)

IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


# ── Perceptual hash (pHash) ────────────────────────────────────────────────────

def phash(img: Image.Image, hash_size: int = 8) -> str:
    """
    DCT-based perceptual hash.
    1. Resize to (hash_size*4) × (hash_size*4) grayscale
    2. Apply 2-D DCT
    3. Take top-left (hash_size × hash_size) low-frequency block
    4. Threshold at mean → 64-bit binary string → hex
    """
    n = hash_size * 4
    gray = img.convert("L").resize((n, n), Image.LANCZOS)
    pixels = np.array(gray, dtype=float)

    # 2-D DCT via separable 1-D DCTs
    def dct1d(x):
        N = len(x)
        result = np.zeros(N)
        for k in range(N):
            result[k] = sum(x[n_] * math.cos(math.pi * k * (2*n_ + 1) / (2*N))
                            for n_ in range(N))
        return result

    # Use numpy's FFT-based approach for speed
    from scipy.fft import dct as scipy_dct
    try:
        dct_rows = scipy_dct(pixels, axis=1, norm="ortho")
        dct_2d   = scipy_dct(dct_rows, axis=0, norm="ortho")
    except ImportError:
        # Fallback: use naive DCT (slow but no extra deps)
        dct_2d = np.zeros_like(pixels)
        for i in range(n):
            row = pixels[i, :]
            for k in range(n):
                dct_2d[i, k] = sum(row[j] * math.cos(math.pi*k*(2*j+1)/(2*n))
                                   for j in range(n))

    low = dct_2d[:hash_size, :hash_size]
    avg = low.mean()
    bits = (low > avg).flatten()
    # Pack into hex string
    val = int("".join("1" if b else "0" for b in bits), 2)
    return f"{val:0{hash_size*hash_size//4}x}"


def ahash(img: Image.Image, size: int = 16) -> str:
    """Average hash — fast fallback (less collision-resistant than pHash)."""
    gray = img.convert("L").resize((size, size), Image.LANCZOS)
    pixels = np.array(gray, dtype=float)
    avg = pixels.mean()
    bits = (pixels > avg).flatten()
    val = int("".join("1" if b else "0" for b in bits), 2)
    return f"{val:0{size*size//4}x}"


def tile_hash(img: Image.Image) -> str:
    """Try pHash (scipy), fall back to aHash."""
    try:
        return phash(img)
    except Exception:
        return ahash(img)


# ── Step 1: Tile all images ────────────────────────────────────────────────────

image_paths = sorted(p for p in SRC_DIR.iterdir() if p.suffix.lower() in IMG_EXTS)
print(f"Found {len(image_paths)} images in {SRC_DIR}")

all_tiles: list[Path] = []   # (tile_path, ) in creation order

for img_path in image_paths:
    img = Image.open(img_path).convert("RGB")
    W, H = img.size

    tile_size = H // 10          # square tile side length
    if tile_size < 4:
        print(f"  SKIP {img_path.name}: too small (H={H})")
        continue

    n_rows = 10
    n_cols = W // tile_size      # full tiles only (drop partial right column)

    stem = img_path.stem.replace(" ", "_")
    count = 0
    for r in range(n_rows):
        for c in range(n_cols):
            x0 = c * tile_size
            y0 = r * tile_size
            tile = img.crop((x0, y0, x0 + tile_size, y0 + tile_size))
            out_name = f"{stem}_r{r:02d}_c{c:02d}.png"
            out_path = OUT_DIR / out_name
            tile.save(out_path)
            all_tiles.append(out_path)
            count += 1

    print(f"  {img_path.name:40s}  {W}×{H}  tile={tile_size}px  "
          f"grid={n_rows}×{n_cols}  → {count} tiles")

print(f"\nTotal tiles saved: {len(all_tiles)}")


# ── Step 2: Deduplicate by perceptual hash ─────────────────────────────────────

print("\nDeduplicating …")
seen_hashes: dict[str, Path] = {}   # hash → first tile path
kept = 0
dupes = 0

for tile_path in all_tiles:
    tile_img = Image.open(tile_path)
    h = tile_hash(tile_img)

    if h not in seen_hashes:
        seen_hashes[h] = tile_path
        shutil.copy2(tile_path, DEDUP_DIR / tile_path.name)
        kept += 1
    else:
        dupes += 1

print(f"Unique tiles : {kept}")
print(f"Duplicates   : {dupes}")
print(f"Dedup ratio  : {dupes / max(len(all_tiles),1):.1%}")
print(f"\nTiles saved to  : {OUT_DIR}")
print(f"Unique tiles at : {DEDUP_DIR}")
