"""
gen_similar_examples.py
-----------------------
For each query tile:
  - Top row: the source big image with the query tile highlighted in red
  - Bottom row: QUERY tile | 3 most similar tiles (from DIFFERENT source images)

Output: examples_clip/
"""

import re
import random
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

SRC_DIR   = Path("/Users/xiafan/vlmb/data/benchmark/mme_finance/images")
DEDUP_DIR = Path(__file__).parent / "tiles_dedup"
EMB_PATH  = Path(__file__).parent / "embeddings.npz"
OUT_DIR   = Path(__file__).parent / "examples_clip"
OUT_DIR.mkdir(exist_ok=True)

N_PER_CAT = 5

# ── load CLIP model ────────────────────────────────────────────────────────────
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32", pretrained="openai", device=DEVICE
)
model.eval()

# ── load embedding index ───────────────────────────────────────────────────────
data  = np.load(EMB_PATH, allow_pickle=True)
names = list(data["names"])
vecs  = data["vecs"]   # (N, 512), L2-normalised


# ── tile name helpers ──────────────────────────────────────────────────────────

def parse_tile_name(tile_name: str):
    """'candlestick_3_c.jpg_r03_c03.png' → ('candlestick_3_c.jpg', 3, 3)"""
    m = re.match(r'^(.+)_r(\d+)_c(\d+)\.png$', tile_name)
    if not m:
        return None, None, None
    return m.group(1), int(m.group(2)), int(m.group(3))


def get_source_path(source_stem: str) -> Path | None:
    """source_stem 'candlestick_3_c.jpg' → SRC_DIR/candlestick_3_c.jpg.png"""
    p = SRC_DIR / f"{source_stem}.png"
    return p if p.exists() else None


def highlight_tile_on_source(src_path: Path, row: int, col: int) -> Image.Image:
    """Load source image, draw red box around the tile, return PIL image."""
    img = Image.open(src_path).convert("RGB")
    W, H = img.size
    tile_size = H // 10
    draw = ImageDraw.Draw(img)
    x0 = col * tile_size
    y0 = row * tile_size
    x1 = x0 + tile_size
    y1 = y0 + tile_size
    # thick red rectangle
    for offset in range(5):
        draw.rectangle(
            [x0 - offset, y0 - offset, x1 + offset, y1 + offset],
            outline="red"
        )
    return img


# ── cross-image similarity search ─────────────────────────────────────────────

def find_similar_cross(query_name: str, top_k: int = 3):
    """Top-k similar tiles that come from a DIFFERENT source image."""
    q_stem, _, _ = parse_tile_name(query_name)
    q_vec = vecs[names.index(query_name)]
    sims  = vecs @ q_vec
    order = np.argsort(sims)[::-1]

    results = []
    for idx in order:
        name = names[idx]
        if name == query_name:
            continue
        stem, _, _ = parse_tile_name(name)
        if stem == q_stem:          # same source image → skip
            continue
        results.append((float(sims[idx]), name))
        if len(results) == top_k:
            break
    return results


# ── pick queries ───────────────────────────────────────────────────────────────

by_cat = defaultdict(list)
for name in names:
    cat = name.split("_")[0]
    by_cat[cat].append(name)

queries = []
for cat, cat_names in sorted(by_cat.items()):
    sample = random.sample(cat_names, min(N_PER_CAT, len(cat_names)))
    queries.extend(sample)
    print(f"  {cat:12s}: {len(cat_names):5d} tiles → {len(sample)} queries")

print(f"\nTotal queries: {len(queries)}\n")


# ── generate examples ──────────────────────────────────────────────────────────

for i, qname in enumerate(queries):
    q_stem, q_row, q_col = parse_tile_name(qname)
    src_path = get_source_path(q_stem)
    matches  = find_similar_cross(qname, top_k=3)

    # ── layout: top = big source image, bottom = 4 tiles ──────────────────────
    fig = plt.figure(figsize=(16, 7))
    gs  = gridspec.GridSpec(
        2, 4,
        height_ratios=[2.2, 1],
        hspace=0.35,
        wspace=0.05,
    )

    # top: source image spanning all 4 columns
    ax_top = fig.add_subplot(gs[0, :])
    if src_path:
        src_highlighted = highlight_tile_on_source(src_path, q_row, q_col)
        ax_top.imshow(src_highlighted)
        ax_top.set_title(
            f"Source image: {q_stem}.png   (red box = query tile r{q_row:02d}_c{q_col:02d})",
            fontsize=9
        )
    else:
        ax_top.text(0.5, 0.5, "source image not found", ha="center", va="center")
    ax_top.axis("off")

    # bottom: query tile + 3 matches
    def show_tile(ax, img_path, title):
        ax.imshow(Image.open(img_path).convert("RGB"))
        ax.set_title(title, fontsize=7.5)
        ax.axis("off")

    ax_q = fig.add_subplot(gs[1, 0])
    show_tile(ax_q, DEDUP_DIR / qname, f"QUERY\n{qname}")

    for j, (sim, mname) in enumerate(matches, 1):
        ax_m = fig.add_subplot(gs[1, j])
        m_stem, _, _ = parse_tile_name(mname)
        show_tile(ax_m, DEDUP_DIR / mname, f"#{j}  sim={sim:.3f}\nsrc: {m_stem}")

    out_path = OUT_DIR / f"{i:03d}_{qname}.png"
    fig.savefig(out_path, bbox_inches="tight", dpi=120)
    plt.close(fig)
    print(f"[{i+1:3d}/{len(queries)}] {qname}  →  {[round(s,3) for s,_ in matches]}")

print(f"\nDone. {len(queries)} examples saved to {OUT_DIR}/")
