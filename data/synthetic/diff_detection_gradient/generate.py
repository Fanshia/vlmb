"""
Diff Detection — Difficulty Gradient Generator
===============================================
Three types × three difficulty levels × 10 pairs each (+ 10 same per type)
= 120 pairs total.

Difficulty levels (relative change to the changed value):
  easy   : 25–40%  — large, obvious change
  medium : 5–10%   — moderate, noticeable change
  hard   : 1–3%    — subtle, visually close to same

Each record stores `diff_pct` (actual relative change) for regression analysis.

Chart : horizontal bar, 6 categories, integer labels
Table : 5-row × 4-col financial table, integer cells
UI    : 3-metric operations dashboard, large integer values
"""

import copy
import json
import math
import random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path

OUT_DIR  = Path(__file__).parent
IMG_DIR  = OUT_DIR / "images"
IMG_DIR.mkdir(parents=True, exist_ok=True)

random.seed(0)
np.random.seed(0)

# difficulty → (min_pct, max_pct) relative change of the original value
DIFFICULTIES = {
    "easy":   (0.25, 0.40),
    "medium": (0.05, 0.10),
    "hard":   (0.01, 0.03),
}
N_SAME = 10      # same pairs per type
N_DIFF = 10      # different pairs per (type × difficulty)

metadata = []
global_idx = 0


# ── helpers ───────────────────────────────────────────────────────────────────

def load_font(size):
    for fpath in [
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]:
        try:
            return ImageFont.truetype(fpath, size)
        except Exception:
            continue
    return ImageFont.load_default()


def get_text_size(draw, text, font):
    try:
        bbox = draw.textbbox((0, 0), text, font=font)
        return bbox[2] - bbox[0], bbox[3] - bbox[1]
    except AttributeError:
        return draw.textsize(text, font=font)


def _pct_delta(val, min_pct, max_pct):
    """Return new value after applying a random ±pct change, ensuring it differs."""
    pct = random.uniform(min_pct, max_pct) * random.choice([-1, 1])
    new_val = val * (1 + pct)
    return new_val, abs(pct)


# ── TYPE 1 : Chart ────────────────────────────────────────────────────────────

CATEGORIES = ["Product A", "Product B", "Product C", "Product D", "Product E", "Product F"]
BAR_COLOR  = "#4472C4"


def draw_chart(values, path, decimals=1):
    fig, ax = plt.subplots(figsize=(7, 4))
    y_pos = list(range(len(CATEGORIES)))
    ax.barh(y_pos, values, color=BAR_COLOR)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(CATEGORIES)
    ax.set_xlim(0, 115)
    ax.set_title("Sales Dashboard Q3", fontsize=13, fontweight="bold")
    ax.set_xlabel("Sales (units)")
    fmt = f"{{:.{decimals}f}}"
    for i, v in enumerate(values):
        ax.text(v + 0.5, i, fmt.format(v), va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(str(path), dpi=100)
    plt.close(fig)


def gen_chart_pairs():
    global global_idx

    # base values: floats so hard diffs can be <1 unit change visually
    base_values = [round(random.uniform(20, 95), 1) for _ in CATEGORIES]

    # same pairs
    for _ in range(N_SAME):
        pa = IMG_DIR / f"{global_idx:05d}_a.png"
        pb = IMG_DIR / f"{global_idx:05d}_b.png"
        draw_chart(base_values, pa)
        draw_chart(base_values, pb)
        metadata.append({
            "image_path_a": str(pa), "image_path_b": str(pb),
            "diff_type": "chart", "difficulty": "same",
            "has_diff": False, "diff_pct": 0.0,
            "change_description": "",
        })
        global_idx += 1

    # different pairs per difficulty
    for diff_name, (min_p, max_p) in DIFFICULTIES.items():
        for _ in range(N_DIFF):
            pa = IMG_DIR / f"{global_idx:05d}_a.png"
            pb = IMG_DIR / f"{global_idx:05d}_b.png"

            vals_a = [round(random.uniform(20, 95), 1) for _ in CATEGORIES]
            cat_i  = random.randint(0, len(CATEGORIES) - 1)
            old_v  = vals_a[cat_i]

            new_v, actual_pct = _pct_delta(old_v, min_p, max_p)
            new_v = round(max(2.0, min(112.0, new_v)), 1)
            # ensure at least 0.1 visible change
            while abs(new_v - old_v) < 0.1:
                new_v = round(old_v * (1 + random.uniform(min_p, max_p) * random.choice([-1, 1])), 1)

            vals_b = vals_a[:]
            vals_b[cat_i] = new_v

            draw_chart(vals_a, pa)
            draw_chart(vals_b, pb)

            cat_name = CATEGORIES[cat_i]
            metadata.append({
                "image_path_a": str(pa), "image_path_b": str(pb),
                "diff_type": "chart", "difficulty": diff_name,
                "has_diff": True, "diff_pct": round(actual_pct * 100, 1),
                "change_description":
                    f"{cat_name} changed from {old_v:.1f} to {new_v:.1f}",
            })
            global_idx += 1


# ── TYPE 2 : Table ────────────────────────────────────────────────────────────

ROW_HEADERS = ["Q1", "Q2", "Q3", "Q4", "Total"]
COL_HEADERS = ["Revenue", "Expenses", "Profit", "Growth%"]


def make_table_data():
    data = []
    for _ in range(4):
        rev  = random.randint(50, 200)
        exp  = random.randint(30, 150)
        prof = rev - exp
        grw  = random.randint(-10, 30)
        data.append([rev, exp, prof, grw])
    totals = [sum(data[q][c] for q in range(4)) for c in range(3)]
    totals.append(random.randint(-5, 25))
    data.append(totals)
    return data


def recalc_totals(data):
    for c in range(3):
        data[4][c] = sum(data[q][c] for q in range(4))


def draw_table(data, path):
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.axis("off")
    fig.suptitle("Financial Summary", fontsize=13, fontweight="bold", y=1.02)
    cell_text  = [[str(data[r][c]) for c in range(4)] for r in range(5)]
    row_colors = [
        ["#f2f2f2"]*4, ["white"]*4, ["#f2f2f2"]*4,
        ["white"]*4,   ["#dde8f0"]*4,
    ]
    tbl = ax.table(
        cellText=cell_text,
        rowLabels=ROW_HEADERS, colLabels=COL_HEADERS,
        rowColours=["#f2f2f2","white","#f2f2f2","white","#dde8f0"],
        cellColours=row_colors,
        loc="center", cellLoc="center",
    )
    tbl.auto_set_font_size(True)
    tbl.scale(1, 1.5)
    fig.tight_layout()
    fig.savefig(str(path), dpi=100, bbox_inches="tight")
    plt.close(fig)


def gen_table_pairs():
    global global_idx

    # same pairs
    for _ in range(N_SAME):
        pa = IMG_DIR / f"{global_idx:05d}_a.png"
        pb = IMG_DIR / f"{global_idx:05d}_b.png"
        data = make_table_data()
        draw_table(data, pa)
        draw_table(data, pb)
        metadata.append({
            "image_path_a": str(pa), "image_path_b": str(pb),
            "diff_type": "table", "difficulty": "same",
            "has_diff": False, "diff_pct": 0.0,
            "change_description": "",
        })
        global_idx += 1

    # different pairs per difficulty
    for diff_name, (min_p, max_p) in DIFFICULTIES.items():
        for _ in range(N_DIFF):
            pa = IMG_DIR / f"{global_idx:05d}_a.png"
            pb = IMG_DIR / f"{global_idx:05d}_b.png"

            data_a = make_table_data()
            row_i  = random.randint(0, 3)    # only Q rows, not Total
            col_i  = random.randint(0, 3)
            old_v  = data_a[row_i][col_i]
            if old_v == 0:
                old_v = 1

            new_v, actual_pct = _pct_delta(old_v, min_p, max_p)
            new_v = int(round(new_v))
            # ensure integer change of at least 1
            if new_v == data_a[row_i][col_i]:
                new_v += random.choice([-1, 1])

            data_b = copy.deepcopy(data_a)
            data_b[row_i][col_i] = new_v
            recalc_totals(data_b)

            draw_table(data_a, pa)
            draw_table(data_b, pb)

            row_name = ROW_HEADERS[row_i]
            col_name = COL_HEADERS[col_i]
            metadata.append({
                "image_path_a": str(pa), "image_path_b": str(pb),
                "diff_type": "table", "difficulty": diff_name,
                "has_diff": True,
                "diff_pct": round(abs(new_v - data_a[row_i][col_i]) / max(abs(data_a[row_i][col_i]), 1) * 100, 1),
                "change_description":
                    f"{row_name} {col_name} changed from {data_a[row_i][col_i]} to {new_v}",
            })
            global_idx += 1


# ── TYPE 3 : UI Dashboard ─────────────────────────────────────────────────────

METRIC_LABELS    = ["Active Users", "Orders Today", "Revenue"]
METRIC_SUBTITLES = ["vs last week", "today so far", "USD today"]

W, H = 600, 400
HEADER_H     = 50
HEADER_COLOR = (70, 130, 180)
BG_COLOR     = (255, 255, 255)
CARD_BG      = (250, 250, 250)
CARD_BORDER  = (200, 200, 200)
TITLE_COLOR  = (255, 255, 255)
LABEL_COLOR  = (100, 100, 100)
VALUE_COLOR  = (30, 30, 30)
SUB_COLOR    = (150, 150, 150)


def draw_ui(metric_values, path):
    img  = Image.new("RGB", (W, H), BG_COLOR)
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, W - 1, HEADER_H - 1], fill=HEADER_COLOR)

    font_title = load_font(20)
    title_text = "Operations Dashboard"
    tw, th = get_text_size(draw, title_text, font_title)
    draw.text(((W - tw) // 2, (HEADER_H - th) // 2), title_text,
              fill=TITLE_COLOR, font=font_title)

    card_margin = 20
    card_top    = HEADER_H + 30
    card_bottom = H - 30
    card_h = card_bottom - card_top
    card_w = (W - 4 * card_margin) // 3

    font_label = load_font(14)
    font_value = load_font(36)
    font_sub   = load_font(11)

    for i, (label, val, subtitle) in enumerate(
            zip(METRIC_LABELS, metric_values, METRIC_SUBTITLES)):
        x0 = card_margin + i * (card_w + card_margin)
        y0, x1, y1 = card_top, x0 + card_w, card_bottom
        draw.rectangle([x0, y0, x1, y1], fill=CARD_BG,
                       outline=CARD_BORDER, width=1)

        lw, _ = get_text_size(draw, label, font_label)
        draw.text(((x0 + x1 - lw) // 2, y0 + 18), label,
                  fill=LABEL_COLOR, font=font_label)

        val_str = f"{val:,}"
        vw, vh  = get_text_size(draw, val_str, font_value)
        draw.text(((x0 + x1 - vw) // 2, y0 + (card_h - vh) // 2),
                  val_str, fill=VALUE_COLOR, font=font_value)

        sw, _ = get_text_size(draw, subtitle, font_sub)
        draw.text(((x0 + x1 - sw) // 2, y1 - 28), subtitle,
                  fill=SUB_COLOR, font=font_sub)

    img.save(str(path))


def random_ui_values():
    # large enough that even 1% is ≥1 unit
    return [
        random.randint(1000, 9999),
        random.randint(100,  999),
        random.randint(5000, 99999),
    ]


def gen_ui_pairs():
    global global_idx

    # same pairs
    for _ in range(N_SAME):
        pa = IMG_DIR / f"{global_idx:05d}_a.png"
        pb = IMG_DIR / f"{global_idx:05d}_b.png"
        vals = random_ui_values()
        draw_ui(vals, pa)
        draw_ui(vals, pb)
        metadata.append({
            "image_path_a": str(pa), "image_path_b": str(pb),
            "diff_type": "ui", "difficulty": "same",
            "has_diff": False, "diff_pct": 0.0,
            "change_description": "",
        })
        global_idx += 1

    # different pairs per difficulty
    for diff_name, (min_p, max_p) in DIFFICULTIES.items():
        for _ in range(N_DIFF):
            pa = IMG_DIR / f"{global_idx:05d}_a.png"
            pb = IMG_DIR / f"{global_idx:05d}_b.png"

            vals_a   = random_ui_values()
            metric_i = random.randint(0, 2)
            old_v    = vals_a[metric_i]

            new_v, actual_pct = _pct_delta(old_v, min_p, max_p)
            new_v = max(1, int(round(new_v)))
            if new_v == old_v:
                new_v += random.choice([-1, 1])

            vals_b = vals_a[:]
            vals_b[metric_i] = new_v

            draw_ui(vals_a, pa)
            draw_ui(vals_b, pb)

            metric_name = METRIC_LABELS[metric_i]
            metadata.append({
                "image_path_a": str(pa), "image_path_b": str(pb),
                "diff_type": "ui", "difficulty": diff_name,
                "has_diff": True,
                "diff_pct": round(abs(new_v - old_v) / old_v * 100, 1),
                "change_description":
                    f"{metric_name} changed from {old_v:,} to {new_v:,}",
            })
            global_idx += 1


# ── main ──────────────────────────────────────────────────────────────────────

print("Generating chart pairs  ...")
gen_chart_pairs()
print("Generating table pairs  ...")
gen_table_pairs()
print("Generating UI pairs     ...")
gen_ui_pairs()

meta_path = OUT_DIR / "metadata.json"
with open(meta_path, "w") as f:
    json.dump(metadata, f, indent=2)

print(f"\nTotal: {len(metadata)} records → {meta_path}")
print(f"Images: {len(list(IMG_DIR.glob('*.png')))} PNGs\n")

print(f"{'type':<8} {'difficulty':<8} {'N':>4}  avg_diff_pct")
print("-" * 40)
from collections import defaultdict
groups = defaultdict(list)
for r in metadata:
    groups[(r['diff_type'], r['difficulty'])].append(r['diff_pct'])
for (dtype, diff), pcts in sorted(groups.items()):
    avg = sum(pcts) / len(pcts)
    print(f"{dtype:<8} {diff:<8} {len(pcts):>4}  {avg:.1f}%")
