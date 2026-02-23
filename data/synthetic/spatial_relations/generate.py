"""
Generate synthetic spatial relationship VQA dataset.

Each image shows 2–4 distinct colored shapes on a plain white 512×512 canvas.
No coordinate prediction required — questions ask about relative spatial relationships.

Hypothesis being tested: VLMs can perceive objects (they can see shapes, colors) but
fail to ground their spatial relationships (which is left, above, closest, etc.).

Question types
--------------
  binary_horizontal   : "Is the [A] to the LEFT  of the [B]?"    → yes / no  (2 objects)
  binary_vertical   : "Is the [A] ABOVE the [B]?"               → yes / no  (2 objects)
  direction  : "In which direction is [A] from [B]?"     → left/right/above/below  (2 objects)
  leftmost   : "Which object is the furthest to the LEFT?"  → color+shape  (2–4 objects)
  topmost    : "Which object is the HIGHEST in the image?"  → color+shape  (2–4 objects)
  count_horizontal : "How many objects are to the LEFT of [A]?"   → integer  (3–4 objects)
  count_vertical: "How many objects are ABOVE [A]?"            → integer  (3–4 objects)
  nearest    : "Which object is CLOSEST to [A]?"            → color+shape  (3–4 objects)

400 samples total, 20% test (every 5th) → 80 test, 320 train.
"""

import json
import math
import random
from pathlib import Path
from itertools import combinations

from PIL import Image, ImageDraw, ImageFont

random.seed(42)

OUT_DIR = Path(__file__).parent
IMG_DIR = OUT_DIR / "images"
IMG_DIR.mkdir(parents=True, exist_ok=True)

W, H    = 512, 512
BG      = "#FFFFFF"
MIN_GAP = 90    # minimum pixel distance between object centers
OBJ_R   = 38    # object radius / half-side (fixed, clear size)
MARGIN  = 70    # keep centers this far from canvas edge

# ── color & shape definitions ──────────────────────────────────────────────────

COLORS = {
    "red":    "#E74C3C",
    "blue":   "#2980B9",
    "green":  "#27AE60",
    "yellow": "#F1C40F",
    "orange": "#E67E22",
    "purple": "#8E44AD",
}
SHAPES = ["circle", "square", "triangle"]

# ── font ──────────────────────────────────────────────────────────────────────

def get_font(size=14):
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

# ── placement helpers ──────────────────────────────────────────────────────────

def _dist(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def sample_positions(n: int) -> list[tuple[int, int]]:
    """
    Sample n positions on the canvas so that:
      - each center is ≥ MARGIN pixels from every edge
      - every pair of centers is ≥ MIN_GAP pixels apart
    Uses rejection sampling with up to 5000 attempts.
    """
    lo, hi = MARGIN, W - MARGIN   # same for both axes since canvas is square
    for attempt in range(5000):
        pts = []
        for _ in range(n):
            for _ in range(200):
                x = random.randint(lo, hi)
                y = random.randint(lo, hi)
                if all(_dist((x, y), p) >= MIN_GAP for p in pts):
                    pts.append((x, y))
                    break
        if len(pts) == n:
            return pts
    raise RuntimeError(f"Could not place {n} objects after 5000 attempts")


# ── drawing ────────────────────────────────────────────────────────────────────

def draw_shape(draw: ImageDraw.ImageDraw, cx: int, cy: int,
               shape: str, color: str, r: int = OBJ_R):
    """Draw a shape centred at (cx, cy) with given radius/half-side."""
    fill = color
    outline = "#333333"
    lw = 2
    if shape == "circle":
        draw.ellipse([cx - r, cy - r, cx + r, cy + r],
                     fill=fill, outline=outline, width=lw)
    elif shape == "square":
        draw.rectangle([cx - r, cy - r, cx + r, cy + r],
                       fill=fill, outline=outline, width=lw)
    elif shape == "triangle":
        pts = [
            (cx,     cy - r),          # top
            (cx - r, cy + r),          # bottom-left
            (cx + r, cy + r),          # bottom-right
        ]
        draw.polygon(pts, fill=fill, outline=outline)


def make_image(objects: list[dict]) -> Image.Image:
    """
    objects: list of {"cx": int, "cy": int, "color": str, "shape": str}
    Returns a PIL image.
    """
    img  = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    # light grid for spatial reference (helps grounding)
    grid_color = "#EEEEEE"
    for x in range(0, W, 64):
        draw.line([(x, 0), (x, H)], fill=grid_color, width=1)
    for y in range(0, H, 64):
        draw.line([(0, y), (W, y)], fill=grid_color, width=1)

    for obj in objects:
        draw_shape(draw, obj["cx"], obj["cy"], obj["shape"], obj["color"])

    return img


# ── object name helper ─────────────────────────────────────────────────────────

def obj_name(obj: dict) -> str:
    return f"{obj['color']} {obj['shape']}"


# ── question factories ─────────────────────────────────────────────────────────

def q_binary_horizontal(objects: list[dict]) -> dict | None:
    """Is [A] to the LEFT of [B]? → yes/no  (picks a random pair)"""
    if len(objects) < 2:
        return None
    a, b = random.sample(objects, 2)
    # avoid ties (cx within 20px)
    if abs(a["cx"] - b["cx"]) < 20:
        return None
    answer = "yes" if a["cx"] < b["cx"] else "no"
    return {
        "q_type":   "binary_horizontal",
        "question": f"Is the {obj_name(a)} to the LEFT of the {obj_name(b)}?",
        "answer":   answer,
        "relation": "left_of",
    }


def q_binary_vertical(objects: list[dict]) -> dict | None:
    """Is [A] ABOVE [B]? → yes/no  (y increases downward)"""
    if len(objects) < 2:
        return None
    a, b = random.sample(objects, 2)
    if abs(a["cy"] - b["cy"]) < 20:
        return None
    # "above" means smaller y (closer to top of image)
    answer = "yes" if a["cy"] < b["cy"] else "no"
    return {
        "q_type":   "binary_vertical",
        "question": f"Is the {obj_name(a)} above the {obj_name(b)} in the image?",
        "answer":   answer,
        "relation": "above",
    }


def q_direction(objects: list[dict]) -> dict | None:
    """
    In which direction is [A] from [B]?
    → left / right / above / below   (4-way, only unambiguous cases)
    """
    if len(objects) < 2:
        return None
    a, b = random.sample(objects, 2)
    dx = a["cx"] - b["cx"]   # positive = A is to the right of B
    dy = a["cy"] - b["cy"]   # positive = A is below B

    # require one axis clearly dominant (avoids 45° diagonals)
    if abs(dx) < 30 and abs(dy) < 30:
        return None
    if abs(dx) > abs(dy) * 1.5:
        direction = "right" if dx > 0 else "left"
    elif abs(dy) > abs(dx) * 1.5:
        direction = "below" if dy > 0 else "above"
    else:
        return None   # too diagonal

    return {
        "q_type":   "direction",
        "question": (f"In which direction is the {obj_name(a)} relative to the "
                     f"{obj_name(b)}? Answer with one word: left, right, above, or below."),
        "answer":   direction,
        "relation": direction,
    }


def q_leftmost(objects: list[dict]) -> dict | None:
    """Which object is furthest to the LEFT?"""
    if len(objects) < 2:
        return None
    # ensure clear winner (not a tie within 20px)
    sorted_objs = sorted(objects, key=lambda o: o["cx"])
    if sorted_objs[0]["cx"] + 20 >= sorted_objs[1]["cx"]:
        return None
    winner = sorted_objs[0]
    names  = ", ".join(f"the {obj_name(o)}" for o in objects)
    return {
        "q_type":   "leftmost",
        "question": f"Among {names} — which object is furthest to the LEFT?",
        "answer":   obj_name(winner),
        "relation": "leftmost",
    }


def q_topmost(objects: list[dict]) -> dict | None:
    """Which object is highest in the image (smallest y)?"""
    if len(objects) < 2:
        return None
    sorted_objs = sorted(objects, key=lambda o: o["cy"])
    if sorted_objs[0]["cy"] + 20 >= sorted_objs[1]["cy"]:
        return None
    winner = sorted_objs[0]
    names  = ", ".join(f"the {obj_name(o)}" for o in objects)
    return {
        "q_type":   "topmost",
        "question": f"Among {names} — which object is HIGHEST in the image (closest to the top)?",
        "answer":   obj_name(winner),
        "relation": "topmost",
    }


def q_count_horizontal(objects: list[dict]) -> dict | None:
    """How many objects are to the LEFT of [A]?"""
    if len(objects) < 3:
        return None
    ref = random.choice(objects)
    others = [o for o in objects if o is not ref]
    count  = sum(1 for o in others if o["cx"] < ref["cx"] - 20)
    # avoid degenerate cases (all left or all right with 0 gap)
    if count == len(others) and all(abs(o["cx"] - ref["cx"]) < 20 for o in others):
        return None
    return {
        "q_type":   "count_horizontal",
        "question": f"How many objects are to the LEFT of the {obj_name(ref)}?",
        "answer":   str(count),
        "relation": "count_horizontal",
    }


def q_count_vertical(objects: list[dict]) -> dict | None:
    """How many objects are ABOVE [A]?"""
    if len(objects) < 3:
        return None
    ref = random.choice(objects)
    others = [o for o in objects if o is not ref]
    count  = sum(1 for o in others if o["cy"] < ref["cy"] - 20)
    return {
        "q_type":   "count_vertical",
        "question": f"How many objects are above the {obj_name(ref)} in the image?",
        "answer":   str(count),
        "relation": "count_vertical",
    }


def q_nearest(objects: list[dict]) -> dict | None:
    """Which object is closest to [A]?"""
    if len(objects) < 3:
        return None
    ref = random.choice(objects)
    others = [o for o in objects if o is not ref]
    dists  = [(_dist((ref["cx"], ref["cy"]), (o["cx"], o["cy"])), o) for o in others]
    dists.sort(key=lambda x: x[0])
    # ensure clear closest (not a tie within 30px)
    if len(dists) >= 2 and abs(dists[0][0] - dists[1][0]) < 30:
        return None
    winner = dists[0][1]
    names  = ", ".join(f"the {obj_name(o)}" for o in others)
    return {
        "q_type":   "nearest",
        "question": f"Which object is closest to the {obj_name(ref)}: {names}?",
        "answer":   obj_name(winner),
        "relation": "nearest",
    }


# ── main generation ────────────────────────────────────────────────────────────

# Target question type distribution
#   2-object scenes: binary_horizontal, binary_vertical, direction
#   3-4 object scenes: leftmost, topmost, count_horizontal, count_vertical, nearest
TARGET = {
    "binary_horizontal":    80,
    "binary_vertical":    80,
    "direction":   80,
    "leftmost":    35,
    "topmost":     35,
    "count_horizontal":  35,
    "count_vertical": 35,
    "nearest":     20,
}

Q_FUNCS = {
    "binary_horizontal":    q_binary_horizontal,
    "binary_vertical":    q_binary_vertical,
    "direction":   q_direction,
    "leftmost":    q_leftmost,
    "topmost":     q_topmost,
    "count_horizontal":  q_count_horizontal,
    "count_vertical": q_count_vertical,
    "nearest":     q_nearest,
}

# Which question types need 2 vs 3-4 objects
NEEDS_MULTI = {"leftmost", "topmost", "count_horizontal", "count_vertical", "nearest"}


def main():
    records  = []
    counters = {qt: 0 for qt in TARGET}
    img_idx  = 0

    total_target = sum(TARGET.values())

    while sum(counters.values()) < total_target:
        # pick a question type that still needs more samples
        remaining = {qt: TARGET[qt] - counters[qt] for qt in TARGET
                     if counters[qt] < TARGET[qt]}
        if not remaining:
            break
        q_type = random.choice(list(remaining.keys()))

        # decide number of objects
        if q_type in NEEDS_MULTI:
            n_objects = random.choice([3, 3, 4])   # 2:1 ratio of 3 vs 4
        else:
            n_objects = 2

        # sample distinct color+shape pairs
        all_combos = [(c, s) for c in COLORS for s in SHAPES]
        selected   = random.sample(all_combos, n_objects)

        # place objects
        try:
            positions = sample_positions(n_objects)
        except RuntimeError:
            continue

        objects = [
            {"cx": pos[0], "cy": pos[1], "color": col, "shape": shp}
            for pos, (col, shp) in zip(positions, selected)
        ]

        # generate question
        q_fn  = Q_FUNCS[q_type]
        q_rec = q_fn(objects)
        if q_rec is None:
            continue   # placement was ambiguous, skip

        # draw image
        img   = make_image(objects)
        fname = f"{img_idx:05d}.png"
        img.save(IMG_DIR / fname)

        record = {
            "image_path": str(IMG_DIR / fname),
            "question":   q_rec["question"],
            "answer":     q_rec["answer"],
            "q_type":     q_rec["q_type"],
            "relation":   q_rec["relation"],
            "n_objects":  n_objects,
            "objects":    objects,
            "split":      "test" if sum(counters.values()) % 5 == 0 else "train",
            "task":       "spatial_relations",
        }
        records.append(record)
        counters[q_type] += 1
        img_idx += 1

    # shuffle before saving
    random.shuffle(records)

    meta_path = OUT_DIR / "metadata.json"
    with open(meta_path, "w") as f:
        json.dump(records, f, indent=2)

    from collections import Counter
    print(f"Generated {len(records)} samples → {meta_path}")
    print(f"Images    : {img_idx} PNG files in {IMG_DIR}")
    print("Q-types   :", dict(Counter(r["q_type"] for r in records)))
    print("N-objects :", dict(Counter(r["n_objects"] for r in records)))
    print("Splits    :", dict(Counter(r["split"] for r in records)))
    print("Answers   :", dict(Counter(r["answer"] for r in records
                                      if r["q_type"] in ("binary_horizontal", "binary_vertical"))))


if __name__ == "__main__":
    main()
