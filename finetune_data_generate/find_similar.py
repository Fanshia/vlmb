"""
find_similar.py
---------------
Given a query tile image, find the 3 most visually similar (but different)
tiles in tiles_dedup/ using pHash Hamming distance.

Usage:
    # Build hash index (first time, ~30s):
    python find_similar.py --build

    # Query:
    python find_similar.py --query tiles_dedup/candlestick_3_c.jpg_r03_c03.png

    # Query + save result image:
    python find_similar.py --query tiles_dedup/candlestick_3_c.jpg_r03_c03.png --save out.png
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

DEDUP_DIR  = Path(__file__).parent / "tiles_dedup"
INDEX_PATH = Path(__file__).parent / "hash_index.json"


# ── pHash (same as tile_and_dedup.py) ─────────────────────────────────────────

def phash_bits(img: Image.Image, hash_size: int = 8) -> np.ndarray:
    """Returns pHash as a bool numpy array of length hash_size^2."""
    n = hash_size * 4
    gray = img.convert("L").resize((n, n), Image.LANCZOS)
    pixels = np.array(gray, dtype=float)

    try:
        from scipy.fft import dct as scipy_dct
        dct_rows = scipy_dct(pixels, axis=1, norm="ortho")
        dct_2d   = scipy_dct(dct_rows, axis=0, norm="ortho")
    except ImportError:
        # fallback: naive row-wise DCT (slow)
        dct_2d = np.zeros_like(pixels)
        for i in range(n):
            row = pixels[i, :]
            for k in range(n):
                dct_2d[i, k] = sum(
                    row[j] * math.cos(math.pi * k * (2*j+1) / (2*n))
                    for j in range(n)
                )

    low  = dct_2d[:hash_size, :hash_size]
    avg  = low.mean()
    bits = (low > avg).flatten()
    return bits


def ahash_bits(img: Image.Image, size: int = 8) -> np.ndarray:
    """Average hash fallback, returns bool array of length size^2."""
    gray   = img.convert("L").resize((size, size), Image.LANCZOS)
    pixels = np.array(gray, dtype=float)
    return (pixels > pixels.mean()).flatten()


def compute_hash_bits(img: Image.Image) -> np.ndarray:
    try:
        return phash_bits(img)
    except Exception:
        return ahash_bits(img)


def bits_to_hex(bits: np.ndarray) -> str:
    val = int("".join("1" if b else "0" for b in bits), 2)
    n_hex = len(bits) // 4
    return f"{val:0{n_hex}x}"


def hex_to_bits(h: str) -> np.ndarray:
    n_bits = len(h) * 4
    val = int(h, 16)
    bits = np.array([(val >> i) & 1 for i in range(n_bits - 1, -1, -1)], dtype=bool)
    return bits


def hamming(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.count_nonzero(a != b))


# ── Build index ────────────────────────────────────────────────────────────────

def build_index():
    """Compute pHash for every tile in DEDUP_DIR and save to INDEX_PATH."""
    paths = sorted(p for p in DEDUP_DIR.iterdir() if p.suffix.lower() == ".png")
    print(f"Building hash index for {len(paths)} tiles …")

    index = {}   # filename → hex hash string
    for i, p in enumerate(paths):
        if i % 500 == 0:
            print(f"  {i}/{len(paths)}", end="\r", flush=True)
        img  = Image.open(p)
        bits = compute_hash_bits(img)
        index[p.name] = bits_to_hex(bits)

    with open(INDEX_PATH, "w") as f:
        json.dump(index, f)
    print(f"\nIndex saved to {INDEX_PATH}  ({len(index)} entries)")


# ── Query ──────────────────────────────────────────────────────────────────────

def find_similar(query_path: Path, top_k: int = 3) -> list[tuple[int, Path]]:
    """
    Returns list of (hamming_distance, tile_path) for the top_k most similar
    tiles, excluding the query itself (by filename).
    """
    if not INDEX_PATH.exists():
        print("Index not found — building now …")
        build_index()

    with open(INDEX_PATH) as f:
        index = json.load(f)   # {filename: hex_hash}

    query_img  = Image.open(query_path)
    query_bits = compute_hash_bits(query_img)
    query_hex  = bits_to_hex(query_bits)
    query_name = query_path.name

    results = []
    for fname, hex_hash in index.items():
        if fname == query_name:
            continue
        candidate_bits = hex_to_bits(hex_hash)
        dist = hamming(query_bits, candidate_bits)
        results.append((dist, fname))

    results.sort(key=lambda x: x[0])
    top = [(d, DEDUP_DIR / fname) for d, fname in results[:top_k]]
    return top


# ── Visualise ──────────────────────────────────────────────────────────────────

def show_results(query_path: Path, matches: list[tuple[int, Path]], save_path: str | None = None):
    n = 1 + len(matches)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4.5))

    def show(ax, img_path, title):
        img = Image.open(img_path).convert("RGB")
        ax.imshow(img)
        ax.set_title(title, fontsize=9, wrap=True)
        ax.axis("off")

    show(axes[0], query_path, f"QUERY\n{query_path.name}")
    for i, (dist, path) in enumerate(matches, 1):
        show(axes[i], path, f"#{i}  Hamming={dist}\n{path.name}")

    plt.suptitle("Most similar tiles (by pHash Hamming distance)", fontsize=11, y=1.01)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
        print(f"Saved to {save_path}")
    else:
        plt.show()


# ── CLI ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build",  action="store_true",
                        help="(Re)build the hash index")
    parser.add_argument("--query",  type=str, default=None,
                        help="Path to query tile image")
    parser.add_argument("--top_k",  type=int, default=3,
                        help="Number of similar tiles to return (default: 3)")
    parser.add_argument("--save",   type=str, default=None,
                        help="Save result image to this path instead of showing")
    args = parser.parse_args()

    if args.build:
        build_index()

    if args.query:
        q = Path(args.query)
        if not q.exists():
            # try relative to DEDUP_DIR
            q = DEDUP_DIR / q.name
        if not q.exists():
            raise FileNotFoundError(f"Query image not found: {args.query}")

        print(f"Query: {q.name}")
        matches = find_similar(q, top_k=args.top_k)
        for dist, path in matches:
            print(f"  Hamming={dist:2d}  {path.name}")

        show_results(q, matches, save_path=args.save)
