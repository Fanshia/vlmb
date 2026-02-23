"""
run_vstar.py
------------
Full pipeline for VStar benchmark images:
  1. Tile  → tiles_vstar/
  2. Dedup → tiles_dedup_vstar/
  3. CLIP embeddings → embeddings_vstar.npz
  4. Similar-tile examples (source image + 3 matches from different images)
             → examples_clip_vstar/
"""

import re
import math
import shutil
import random
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
import open_clip
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

random.seed(0)

# ── paths ─────────────────────────────────────────────────────────────────────
BASE       = Path(__file__).parent
SRC_DIR    = Path("/Users/xiafan/vlmb/data/benchmark/vstar/images")
TILE_DIR   = BASE / "tiles_vstar"
DEDUP_DIR  = BASE / "tiles_dedup_vstar"
EMB_PATH   = BASE / "embeddings_vstar.npz"
OUT_DIR    = BASE / "examples_clip_vstar"
IMG_EXTS   = {".jpg", ".jpeg", ".png", ".webp"}

TILE_DIR.mkdir(exist_ok=True)
DEDUP_DIR.mkdir(exist_ok=True)
OUT_DIR.mkdir(exist_ok=True)

N_PER_CAT  = 5   # examples per category in step 4


# ══════════════════════════════════════════════════════════════════════════════
# Step 1 & 2 — Tile + Dedup
# ══════════════════════════════════════════════════════════════════════════════

def phash(img: Image.Image, hash_size: int = 8) -> str:
    n    = hash_size * 4
    gray = img.convert("L").resize((n, n), Image.LANCZOS)
    pix  = np.array(gray, dtype=float)
    try:
        from scipy.fft import dct as scipy_dct
        d = scipy_dct(scipy_dct(pix, axis=1, norm="ortho"), axis=0, norm="ortho")
    except ImportError:
        d = np.zeros_like(pix)
        for i in range(n):
            row = pix[i]
            for k in range(n):
                d[i, k] = sum(row[j] * math.cos(math.pi*k*(2*j+1)/(2*n))
                              for j in range(n))
    low  = d[:hash_size, :hash_size]
    bits = (low > low.mean()).flatten()
    val  = int("".join("1" if b else "0" for b in bits), 2)
    return f"{val:0{hash_size*hash_size//4}x}"


def ahash(img: Image.Image, size: int = 16) -> str:
    gray = img.convert("L").resize((size, size), Image.LANCZOS)
    pix  = np.array(gray, dtype=float)
    bits = (pix > pix.mean()).flatten()
    val  = int("".join("1" if b else "0" for b in bits), 2)
    return f"{val:0{size*size//4}x}"


def tile_hash(img):
    try:
        return phash(img)
    except Exception:
        return ahash(img)


def run_tile_and_dedup():
    print("=" * 60)
    print("Step 1/2 — Tiling + Deduplication")
    print("=" * 60)

    image_paths = sorted(p for p in SRC_DIR.iterdir()
                         if p.suffix.lower() in IMG_EXTS)
    print(f"Found {len(image_paths)} images in {SRC_DIR}\n")

    all_tiles: list[Path] = []

    for img_path in image_paths:
        img = Image.open(img_path).convert("RGB")
        W, H = img.size
        tile_size = H // 10
        if tile_size < 4:
            print(f"  SKIP {img_path.name}: too small (H={H})")
            continue

        n_rows = 10
        n_cols = W // tile_size
        stem   = img_path.stem.replace(" ", "_")
        count  = 0

        for r in range(n_rows):
            for c in range(n_cols):
                tile = img.crop((c*tile_size, r*tile_size,
                                 c*tile_size+tile_size, r*tile_size+tile_size))
                out_name = f"{stem}_r{r:02d}_c{c:02d}.png"
                out_path = TILE_DIR / out_name
                tile.save(out_path)
                all_tiles.append(out_path)
                count += 1

        print(f"  {img_path.name:50s}  {W}×{H}  "
              f"tile={tile_size}px  {n_rows}×{n_cols}  → {count} tiles")

    print(f"\nTotal tiles: {len(all_tiles)}")

    # dedup
    print("\nDeduplicating …")
    seen: dict[str, Path] = {}
    kept = dupes = 0
    for tp in all_tiles:
        h = tile_hash(Image.open(tp))
        if h not in seen:
            seen[h] = tp
            shutil.copy2(tp, DEDUP_DIR / tp.name)
            kept += 1
        else:
            dupes += 1

    print(f"Unique: {kept}   Duplicates: {dupes}   "
          f"Dedup ratio: {dupes/max(len(all_tiles),1):.1%}")
    print(f"Tiles     → {TILE_DIR}")
    print(f"Dedup     → {DEDUP_DIR}")


# ══════════════════════════════════════════════════════════════════════════════
# Step 3 — CLIP Embeddings
# ══════════════════════════════════════════════════════════════════════════════

def run_embed(batch_size: int = 64):
    print("\n" + "=" * 60)
    print("Step 3 — CLIP ViT-B-32 Embeddings")
    print("=" * 60)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Device: {device}")
    clip_model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="openai", device=device
    )
    clip_model.eval()

    paths = sorted(p for p in DEDUP_DIR.iterdir() if p.suffix.lower() == ".png")
    print(f"Embedding {len(paths)} tiles …")

    names_out = []
    vecs_out  = []

    for start in range(0, len(paths), batch_size):
        batch = paths[start:start + batch_size]
        imgs  = [preprocess(Image.open(p).convert("RGB")) for p in batch]
        tensor = torch.stack(imgs).to(device)
        with torch.no_grad():
            feats = clip_model.encode_image(tensor)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        names_out.extend(p.name for p in batch)
        vecs_out.append(feats.cpu().float().numpy())
        done = min(start + batch_size, len(paths))
        print(f"  {done:5d}/{len(paths)}", end="\r", flush=True)

    vecs_np = np.vstack(vecs_out)
    np.savez(EMB_PATH, names=np.array(names_out), vecs=vecs_np)
    print(f"\nSaved {EMB_PATH}  shape={vecs_np.shape}")


# ══════════════════════════════════════════════════════════════════════════════
# Step 4 — Generate Examples
# ══════════════════════════════════════════════════════════════════════════════

def parse_tile_name(tile_name: str):
    m = re.match(r'^(.+)_r(\d+)_c(\d+)\.png$', tile_name)
    if not m:
        return None, None, None
    return m.group(1), int(m.group(2)), int(m.group(3))


def highlight_tile_on_source(src_path: Path, row: int, col: int) -> Image.Image:
    img = Image.open(src_path).convert("RGB")
    W, H = img.size
    tile_size = H // 10
    draw = ImageDraw.Draw(img)
    x0, y0 = col * tile_size, row * tile_size
    x1, y1 = x0 + tile_size, y0 + tile_size
    for offset in range(5):
        draw.rectangle([x0-offset, y0-offset, x1+offset, y1+offset], outline="red")
    return img


def run_examples():
    print("\n" + "=" * 60)
    print("Step 4 — Similar-Tile Examples")
    print("=" * 60)

    data  = np.load(EMB_PATH, allow_pickle=True)
    names = list(data["names"])
    vecs  = data["vecs"]

    def find_similar_cross(query_name, top_k=3):
        q_stem = parse_tile_name(query_name)[0]
        q_vec  = vecs[names.index(query_name)]
        sims   = vecs @ q_vec
        order  = np.argsort(sims)[::-1]
        results = []
        for idx in order:
            name = names[idx]
            if name == query_name:
                continue
            if parse_tile_name(name)[0] == q_stem:
                continue
            results.append((float(sims[idx]), name))
            if len(results) == top_k:
                break
        return results

    # pick queries: N_PER_CAT per category (category = first part before `_sa_`)
    by_cat = defaultdict(list)
    for name in names:
        # e.g. direct_attributes_sa_10033 → cat = direct_attributes
        m = re.match(r'^(.+?)_sa_', name)
        cat = m.group(1) if m else name.split("_")[0]
        by_cat[cat].append(name)

    queries = []
    for cat, cat_names in sorted(by_cat.items()):
        sample = random.sample(cat_names, min(N_PER_CAT, len(cat_names)))
        queries.extend(sample)
        print(f"  {cat:25s}: {len(cat_names):5d} tiles → {len(sample)} queries")

    print(f"\nGenerating {len(queries)} example images …\n")

    for i, qname in enumerate(queries):
        q_stem, q_row, q_col = parse_tile_name(qname)
        # source image: stem is e.g. direct_attributes_sa_10033 → .jpg
        src_candidates = list(SRC_DIR.glob(f"{q_stem}.*"))
        src_path = src_candidates[0] if src_candidates else None

        matches = find_similar_cross(qname, top_k=3)

        fig = plt.figure(figsize=(16, 7))
        gs  = gridspec.GridSpec(2, 4, height_ratios=[2.2, 1],
                                hspace=0.35, wspace=0.05)

        ax_top = fig.add_subplot(gs[0, :])
        if src_path:
            ax_top.imshow(highlight_tile_on_source(src_path, q_row, q_col))
            ax_top.set_title(
                f"Source: {q_stem}   (red box = tile r{q_row:02d}_c{q_col:02d})",
                fontsize=9
            )
        else:
            ax_top.text(0.5, 0.5, "source not found", ha="center", va="center")
        ax_top.axis("off")

        def show_tile(ax, img_path, title):
            ax.imshow(Image.open(img_path).convert("RGB"))
            ax.set_title(title, fontsize=7.5)
            ax.axis("off")

        show_tile(fig.add_subplot(gs[1, 0]), DEDUP_DIR / qname,
                  f"QUERY\n{qname}")
        for j, (sim, mname) in enumerate(matches, 1):
            m_stem = parse_tile_name(mname)[0]
            show_tile(fig.add_subplot(gs[1, j]), DEDUP_DIR / mname,
                      f"#{j}  sim={sim:.3f}\nsrc: {m_stem}")

        out_path = OUT_DIR / f"{i:03d}_{qname}.png"
        fig.savefig(out_path, bbox_inches="tight", dpi=120)
        plt.close(fig)
        print(f"[{i+1:3d}/{len(queries)}] {qname}  →  {[round(s,3) for s,_ in matches]}")

    print(f"\nDone. {len(queries)} examples → {OUT_DIR}/")


# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    run_tile_and_dedup()
    run_embed()
    run_examples()
