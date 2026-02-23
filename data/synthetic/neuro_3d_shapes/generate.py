"""
Generate synthetic 3D shapes matching dataset.
Based on neuropsychological mental rotation and cube counting tests.

Question types:
  which_matches  : 4-choice mental rotation.
                   Composite image: TARGET (left) + 2×2 grid of options A/B/C/D (right).
                   One option is the SAME structure rotated; three are different structures.
                   Answer: 'A' | 'B' | 'C' | 'D'

  count_cubes    : Single isometric view of stacked cubes (2D grid of columns).
                   "How many unit cubes make up this structure?" (includes hidden cubes)
                   Answer: integer string

200 samples per type = 400 total. 20% test (every 5th) → 80 test.
"""

import io
import json
import math
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PIL import Image, ImageDraw, ImageFont

random.seed(42)

OUT_DIR = Path(__file__).parent
IMG_DIR = OUT_DIR / "images"
IMG_DIR.mkdir(parents=True, exist_ok=True)


# ── Fonts ──────────────────────────────────────────────────────────────────────

def get_font(size=16):
    for path in [
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]:
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            pass
    return ImageFont.load_default()


# ── Block structure helpers ────────────────────────────────────────────────────

DIRS6 = [(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)]


def normalize(blocks):
    """Translate so minimum x,y,z are all 0."""
    if not blocks:
        return blocks
    xs,ys,zs = zip(*blocks)
    mx,my,mz = min(xs),min(ys),min(zs)
    return [(x-mx, y-my, z-mz) for (x,y,z) in blocks]


def make_arm_structure(n_blocks=9):
    """
    Shepard-Metzler style: random walk with right-angle turns.
    Enforces minimum run of 2 blocks before turning.
    Returns list of (x,y,z) integer positions.
    """
    pos = (0,0,0)
    blocks = [pos]
    occ = {pos}
    direction = random.choice(DIRS6)
    run = 0

    for _ in range(n_blocks - 1):
        run += 1
        # Possibly turn (only after min run of 2)
        if run >= 2 and random.random() < 0.45:
            opp = (-direction[0], -direction[1], -direction[2])
            perp = [d for d in DIRS6 if d != direction and d != opp]
            direction = random.choice(perp)
            run = 0

        new_pos = (pos[0]+direction[0], pos[1]+direction[1], pos[2]+direction[2])

        # If blocked, try other directions
        if new_pos in occ:
            opp = (-direction[0], -direction[1], -direction[2])
            others = [d for d in DIRS6 if d != opp]
            random.shuffle(others)
            placed = False
            for d in others:
                candidate = (pos[0]+d[0], pos[1]+d[1], pos[2]+d[2])
                if candidate not in occ:
                    new_pos = candidate
                    direction = d
                    run = 0
                    placed = True
                    break
            if not placed:
                break

        blocks.append(new_pos)
        occ.add(new_pos)
        pos = new_pos

    return normalize(blocks)


def rot90_z(blocks, k=1):
    result = list(blocks)
    for _ in range(k % 4):
        result = [(-y, x, z) for (x,y,z) in result]
    return normalize(result)


def rot90_x(blocks, k=1):
    result = list(blocks)
    for _ in range(k % 4):
        result = [(x, -z, y) for (x,y,z) in result]
    return normalize(result)


def rot90_y(blocks, k=1):
    result = list(blocks)
    for _ in range(k % 4):
        result = [(z, y, -x) for (x,y,z) in result]
    return normalize(result)


def mirror_x(blocks):
    return normalize([(-x, y, z) for (x,y,z) in blocks])


# All non-identity 90° rotations (single axis)
ROTATIONS = (
    [(rot90_z, k) for k in (1,2,3)] +
    [(rot90_x, k) for k in (1,2,3)] +
    [(rot90_y, k) for k in (1,2,3)]
)


def apply_random_rotation(blocks):
    fn, k = random.choice(ROTATIONS)
    return fn(blocks, k)


def blocks_equal(b1, b2):
    return set(b1) == set(b2)


# ── 3D Rendering ───────────────────────────────────────────────────────────────

def cube_faces(x, y, z):
    return [
        [[x,y,z],[x+1,y,z],[x+1,y+1,z],[x,y+1,z]],
        [[x,y,z+1],[x+1,y,z+1],[x+1,y+1,z+1],[x,y+1,z+1]],
        [[x,y,z],[x+1,y,z],[x+1,y,z+1],[x,y,z+1]],
        [[x,y+1,z],[x+1,y+1,z],[x+1,y+1,z+1],[x,y+1,z+1]],
        [[x,y,z],[x,y+1,z],[x,y+1,z+1],[x,y,z+1]],
        [[x+1,y,z],[x+1,y+1,z],[x+1,y+1,z+1],[x+1,y,z+1]],
    ]


def render_blocks(blocks, elev=22, azim=45, px=220, color="#4a90d9"):
    """Render block structure to PIL Image (px × px)."""
    dpi = 100
    fig = plt.figure(figsize=(px/dpi, px/dpi), dpi=dpi)
    ax  = fig.add_subplot(111, projection="3d")

    for (x,y,z) in blocks:
        poly = Poly3DCollection(
            cube_faces(x,y,z), alpha=0.88,
            facecolor=color, edgecolor="#222222", linewidth=0.4
        )
        ax.add_collection3d(poly)

    xs,ys,zs = zip(*blocks)
    r = max(max(xs)+1, max(ys)+1, max(zs)+1, 3)
    ax.set_xlim(0, r); ax.set_ylim(0, r); ax.set_zlim(0, r)
    try:
        ax.set_box_aspect([1,1,1])
    except Exception:
        pass
    ax.set_axis_off()
    ax.view_init(elev=elev, azim=azim)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight",
                facecolor="white", pad_inches=0.05)
    buf.seek(0)
    img = Image.open(buf).copy().convert("RGB")
    buf.close()
    plt.close(fig)
    return img.resize((px, px), Image.LANCZOS)


def make_matching_composite(target_blocks, option_blocks_list, correct_idx,
                             img_idx):
    """
    Build composite image:
      LEFT : TARGET (large)
      RIGHT: 2×2 grid labelled A / B / C / D
    Returns (PIL Image, answer letter).
    """
    LABELS = ["A","B","C","D"]
    answer = LABELS[correct_idx]

    T_PX  = 280   # target render size
    O_PX  = 180   # option render size
    PAD   = 12
    LABEL_H = 22
    font_big   = get_font(18)
    font_label = get_font(16)

    # Render target
    t_img = render_blocks(target_blocks, px=T_PX, color="#4a90d9")

    # Render options (each with a distinct camera angle offset to add variety)
    azim_offsets = [20, 65, -20, 10]
    o_imgs = []
    for i, obs in enumerate(option_blocks_list):
        o_imgs.append(render_blocks(obs, px=O_PX,
                                    azim=45+azim_offsets[i],
                                    color="#e8724a"))

    # Composite dimensions
    right_w = 2*O_PX + PAD*3
    right_h = 2*(O_PX + LABEL_H) + PAD*3
    total_w  = T_PX + PAD*3 + right_w
    total_h  = max(T_PX + 2*LABEL_H, right_h) + PAD*2

    comp = Image.new("RGB", (total_w, total_h), "#f5f5f5")
    draw = ImageDraw.Draw(comp)

    # Paste target
    tx = PAD
    ty = PAD + LABEL_H
    comp.paste(t_img, (tx, ty))
    bbox = draw.textbbox((0,0), "Target", font=font_big)
    tw = bbox[2]-bbox[0]
    draw.text((tx + (T_PX-tw)//2, PAD-2), "Target",
              fill="#111111", font=font_big)

    # Paste options
    ox0 = T_PX + PAD*2
    for i, (o_img, label) in enumerate(zip(o_imgs, LABELS)):
        col = i % 2
        row = i // 2
        ox = ox0 + PAD + col*(O_PX+PAD)
        oy = PAD + row*(O_PX+LABEL_H+PAD) + LABEL_H
        comp.paste(o_img, (ox, oy))
        bbox = draw.textbbox((0,0), label, font=font_label)
        lw = bbox[2]-bbox[0]
        draw.text((ox + (O_PX-lw)//2, oy-LABEL_H+2),
                  label, fill="#333333", font=font_label)

    return comp, answer


# ── Count-cubes helpers ────────────────────────────────────────────────────────

def make_stacked_grid(grid_w=3, grid_d=3, max_h=4):
    """Random grid of stacked cubes. Returns (blocks list, total count)."""
    heights = {}
    for x in range(grid_w):
        for y in range(grid_d):
            heights[(x,y)] = random.randint(0, max_h)

    # Ensure at least 5 cubes and at least one hidden cube
    while sum(heights.values()) < 5:
        k = random.choice(list(heights.keys()))
        heights[k] += 1

    # Ensure at least 2 heights ≥ 2 (so some cubes are behind/below others)
    high = [k for k,v in heights.items() if v >= 2]
    while len(high) < 2:
        k = random.choice(list(heights.keys()))
        heights[k] = max(heights[k], 2)
        high = [k for k,v in heights.items() if v >= 2]

    blocks = [(x, y, z) for (x,y),h in heights.items() for z in range(h)]
    return blocks, sum(heights.values())


def make_count_composite(blocks, img_idx):
    """Single isometric render of stacked cubes."""
    img = render_blocks(blocks, elev=28, azim=40, px=380, color="#5cb85c")
    comp = Image.new("RGB", (img.width + 20, img.height + 40), "#f5f5f5")
    comp.paste(img, (10, 30))
    draw = ImageDraw.Draw(comp)
    font = get_font(15)
    draw.text((10, 8), "How many unit cubes are in this structure?",
              fill="#333333", font=font)
    return comp


# ── Main generation ────────────────────────────────────────────────────────────

def main():
    records = []
    n_match = 200   # 50 per answer position
    n_count = 200
    img_idx = 0

    # ── which_matches ────────────────────────────────────────────────────────
    per_pos = n_match // 4   # 50 per A/B/C/D
    pos_counters = [0, 0, 0, 0]

    while min(pos_counters) < per_pos:
        # Pick the answer position that needs most samples
        correct_idx = pos_counters.index(min(pos_counters))

        n_blocks = random.randint(8, 12)
        target = make_arm_structure(n_blocks)

        # Correct option: rotate target
        rotated = apply_random_rotation(target)
        # Make sure it looks different from target (not identity)
        for _ in range(10):
            if not blocks_equal(rotated, target):
                break
            rotated = apply_random_rotation(target)

        # 3 distractors: different structures
        distractors = []
        for _ in range(3):
            d = make_arm_structure(n_blocks)
            # make sure it's genuinely different
            for _ in range(5):
                if not blocks_equal(d, target) and not blocks_equal(d, rotated):
                    break
                d = make_arm_structure(n_blocks)
            distractors.append(d)

        # Build options list: insert correct at correct_idx
        options = distractors[:]
        options.insert(correct_idx, rotated)

        comp, answer = make_matching_composite(target, options, correct_idx, img_idx)
        fname = f"{img_idx:05d}.png"
        comp.save(IMG_DIR / fname)

        split = "test" if len(records) % 5 == 0 else "train"
        records.append({
            "image_path": str(IMG_DIR / fname),
            "question":   ("Which option (A, B, C, or D) shows the same 3D shape "
                           "as the Target, possibly viewed from a different angle?"),
            "answer":     answer,
            "q_type":     "which_matches",
            "n_blocks":   len(target),
            "split":      split,
            "source":     "neuro_3d_shapes",
        })
        pos_counters[correct_idx] += 1
        img_idx += 1

    # ── count_cubes ──────────────────────────────────────────────────────────
    count_dist = {}  # answer → count, for balance check

    for _ in range(n_count):
        gw = random.choice([3, 3, 4])
        gd = random.choice([3, 3, 4])
        mh = random.choice([3, 4, 4])
        blocks, total = make_stacked_grid(gw, gd, mh)

        comp = make_count_composite(blocks, img_idx)
        fname = f"{img_idx:05d}.png"
        comp.save(IMG_DIR / fname)

        split = "test" if len(records) % 5 == 0 else "train"
        records.append({
            "image_path": str(IMG_DIR / fname),
            "question":   "How many unit cubes make up this structure?",
            "answer":     str(total),
            "q_type":     "count_cubes",
            "n_cubes":    total,
            "split":      split,
            "source":     "neuro_3d_shapes",
        })
        count_dist[total] = count_dist.get(total, 0) + 1
        img_idx += 1

    random.shuffle(records)

    meta_path = OUT_DIR / "metadata.json"
    with open(meta_path, "w") as f:
        json.dump(records, f, indent=2)

    from collections import Counter
    print(f"Generated {len(records)} samples  ({img_idx} images)")
    print("Q-types :", dict(Counter(r["q_type"]  for r in records)))
    print("Splits  :", dict(Counter(r["split"]   for r in records)))
    test = [r for r in records if r["split"] == "test"]
    print(f"Test N  : {len(test)}")
    print("Test Q  :", dict(Counter(r["q_type"]  for r in test)))
    print("Test ans (which_matches):", dict(Counter(
        r["answer"] for r in test if r["q_type"] == "which_matches")))
    cubes = [r["n_cubes"] for r in records if r["q_type"] == "count_cubes"]
    print(f"Count cubes range: {min(cubes)}–{max(cubes)}, avg {sum(cubes)/len(cubes):.1f}")


if __name__ == "__main__":
    main()
