"""
embed_and_search.py
-------------------
1. Build embedding index: compute CLIP ViT-B/32 embeddings for all tiles in
   tiles_dedup/, save to embeddings.npz

2. Query: given a tile image, return top-k most similar tiles by cosine similarity

Usage:
    python embed_and_search.py --build            # build index (~2min on MPS)
    python embed_and_search.py --query tiles_dedup/candlestick_3_c.jpg_r03_c03.png
    python embed_and_search.py --query tiles_dedup/candlestick_3_c.jpg_r03_c03.png --save out.png
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import open_clip
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEDUP_DIR  = Path(__file__).parent / "tiles_dedup"
EMB_PATH   = Path(__file__).parent / "embeddings.npz"   # stores names + vectors

# ── device ────────────────────────────────────────────────────────────────────
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Using device: {DEVICE}")

# ── load model ────────────────────────────────────────────────────────────────
MODEL_NAME = "ViT-B-32"
PRETRAINED = "openai"

model, _, preprocess = open_clip.create_model_and_transforms(
    MODEL_NAME, pretrained=PRETRAINED, device=DEVICE
)
model.eval()


# ── embed a single image ───────────────────────────────────────────────────────

@torch.no_grad()
def embed_image(img: Image.Image) -> np.ndarray:
    x = preprocess(img).unsqueeze(0).to(DEVICE)
    feat = model.encode_image(x)
    feat = feat / feat.norm(dim=-1, keepdim=True)   # L2 normalise
    return feat.cpu().float().numpy()[0]             # (512,)


# ── build index ───────────────────────────────────────────────────────────────

def build_index(batch_size: int = 64):
    paths = sorted(p for p in DEDUP_DIR.iterdir() if p.suffix.lower() == ".png")
    print(f"Embedding {len(paths)} tiles with CLIP {MODEL_NAME} …")

    names = []
    vecs  = []

    for start in range(0, len(paths), batch_size):
        batch_paths = paths[start:start + batch_size]
        imgs   = [preprocess(Image.open(p).convert("RGB")) for p in batch_paths]
        tensor = torch.stack(imgs).to(DEVICE)

        with torch.no_grad():
            feats = model.encode_image(tensor)
            feats = feats / feats.norm(dim=-1, keepdim=True)

        names.extend(p.name for p in batch_paths)
        vecs.append(feats.cpu().float().numpy())

        done = min(start + batch_size, len(paths))
        print(f"  {done:5d}/{len(paths)}", end="\r", flush=True)

    vecs = np.vstack(vecs)   # (N, 512)
    np.savez(EMB_PATH, names=np.array(names), vecs=vecs)
    print(f"\nIndex saved to {EMB_PATH}  shape={vecs.shape}")


# ── query ─────────────────────────────────────────────────────────────────────

def load_index():
    data  = np.load(EMB_PATH, allow_pickle=True)
    return list(data["names"]), data["vecs"]   # names: list[str], vecs: (N,512)


def find_similar(query_path: Path, top_k: int = 3):
    if not EMB_PATH.exists():
        print("Embedding index not found — building now …")
        build_index()

    names, vecs = load_index()
    q_vec = embed_image(Image.open(query_path).convert("RGB"))   # (512,)

    sims = vecs @ q_vec          # cosine similarity (vecs already L2-normed)
    order = np.argsort(sims)[::-1]

    results = []
    for idx in order:
        if names[idx] == query_path.name:
            continue
        results.append((float(sims[idx]), DEDUP_DIR / names[idx]))
        if len(results) == top_k:
            break
    return results


# ── visualise ─────────────────────────────────────────────────────────────────

def show_results(query_path: Path, matches, save_path=None):
    n = 1 + len(matches)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4.5))

    def show(ax, img_path, title):
        ax.imshow(Image.open(img_path).convert("RGB"))
        ax.set_title(title, fontsize=8)
        ax.axis("off")

    show(axes[0], query_path, f"QUERY\n{query_path.name}")
    for i, (sim, path) in enumerate(matches, 1):
        show(axes[i], path, f"#{i}  sim={sim:.3f}\n{path.name}")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
        print(f"Saved to {save_path}")
    else:
        plt.show()
    plt.close(fig)


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build",  action="store_true")
    parser.add_argument("--query",  type=str, default=None)
    parser.add_argument("--top_k",  type=int, default=3)
    parser.add_argument("--save",   type=str, default=None)
    args = parser.parse_args()

    if args.build:
        build_index()

    if args.query:
        q = Path(args.query)
        if not q.exists():
            q = DEDUP_DIR / q.name
        if not q.exists():
            raise FileNotFoundError(args.query)

        print(f"Query: {q.name}")
        matches = find_similar(q, top_k=args.top_k)
        for sim, path in matches:
            print(f"  sim={sim:.4f}  {path.name}")

        show_results(q, matches, save_path=args.save)
