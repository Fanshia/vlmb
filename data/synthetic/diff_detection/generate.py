"""
Difference Detection Benchmark Generator
Generates 3 types of business-relevant image pairs:
  - Type 1: Chart pairs    (idx 0-49)
  - Type 2: Table pairs    (idx 50-99)
  - Type 3: UI pairs       (idx 100-149)
Each type: 25 same + 25 different = 50 pairs per type, 150 total.
"""

import copy
import json
import random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path

OUTPUT_DIR = Path("/Users/xiafan/vlmb/data/synthetic/diff_detection")
IMAGES_DIR = OUTPUT_DIR / "images"
IMAGES_DIR.mkdir(parents=True, exist_ok=True)

random.seed(42)
np.random.seed(42)

metadata = []

# ===========================================================================
# TYPE 1 - Chart pairs  (idx 0-49)
# ===========================================================================
CATEGORIES = ["Product A", "Product B", "Product C", "Product D", "Product E", "Product F"]
BAR_COLOR = "#4472C4"


def draw_chart(values, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    y_pos = list(range(len(CATEGORIES)))
    ax.barh(y_pos, values, color=BAR_COLOR)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(CATEGORIES)
    ax.set_xlim(0, 110)
    ax.set_title("Sales Dashboard Q3", fontsize=13, fontweight="bold")
    ax.set_xlabel("Sales (units)")
    for i, v in enumerate(values):
        ax.text(v + 1, i, str(v), va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(str(path), dpi=100)
    plt.close(fig)


print("Generating Type 1: Chart pairs (idx 0-49)...")

for local_idx in range(50):
    idx = local_idx
    values_a = [random.randint(20, 95) for _ in CATEGORIES]
    path_a = IMAGES_DIR / f"{idx:05d}_a.png"
    path_b = IMAGES_DIR / f"{idx:05d}_b.png"

    if local_idx < 25:
        draw_chart(values_a, path_a)
        draw_chart(values_a, path_b)
        record = {
            "image_path_a": str(path_a),
            "image_path_b": str(path_b),
            "diff_type": "chart",
            "has_diff": False,
            "question": "Are these two images identical? Answer Yes or No. If No, briefly describe what changed.",
            "answer": "Yes",
            "change_description": "",
        }
    else:
        changed_cat_idx = random.randint(0, len(CATEGORIES) - 1)
        old_val = values_a[changed_cat_idx]
        delta = random.randint(20, 50) * random.choice([-1, 1])
        new_val = max(10, min(100, old_val + delta))
        while new_val == old_val:
            delta = random.randint(20, 50) * random.choice([-1, 1])
            new_val = max(10, min(100, old_val + delta))
        values_b = values_a[:]
        values_b[changed_cat_idx] = new_val
        draw_chart(values_a, path_a)
        draw_chart(values_b, path_b)
        cat_name = CATEGORIES[changed_cat_idx]
        description = f"{cat_name} value changed from {old_val} to {new_val}"
        record = {
            "image_path_a": str(path_a),
            "image_path_b": str(path_b),
            "diff_type": "chart",
            "has_diff": True,
            "question": "Are these two images identical? Answer Yes or No. If No, briefly describe what changed.",
            "answer": f"No. {cat_name} value changed from {old_val} to {new_val}.",
            "change_description": description,
        }
    metadata.append(record)

cs = sum(1 for r in metadata if r["diff_type"] == "chart" and not r["has_diff"])
cd = sum(1 for r in metadata if r["diff_type"] == "chart" and r["has_diff"])
print(f"  Done: {cs} same, {cd} different")


# ===========================================================================
# TYPE 2 - Table pairs  (idx 50-99)
# ===========================================================================
ROW_HEADERS = ["Q1", "Q2", "Q3", "Q4", "Total"]
COL_HEADERS = ["Revenue", "Expenses", "Profit", "Growth%"]


def make_table_values():
    data = []
    for q in range(4):
        rev = random.randint(50, 200)
        exp = random.randint(30, 150)
        prof = rev - exp
        growth = random.randint(-10, 30)
        data.append([rev, exp, prof, growth])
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
    cell_text = [
        [str(data[r][c]) for c in range(len(COL_HEADERS))]
        for r in range(len(ROW_HEADERS))
    ]
    row_colors = [
        ["#f2f2f2"] * 4,
        ["white"] * 4,
        ["#f2f2f2"] * 4,
        ["white"] * 4,
        ["#dde8f0"] * 4,
    ]
    tbl = ax.table(
        cellText=cell_text,
        rowLabels=ROW_HEADERS,
        colLabels=COL_HEADERS,
        rowColours=["#f2f2f2", "white", "#f2f2f2", "white", "#dde8f0"],
        cellColours=row_colors,
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(True)
    tbl.scale(1, 1.5)
    fig.tight_layout()
    fig.savefig(str(path), dpi=100, bbox_inches="tight")
    plt.close(fig)


print("Generating Type 2: Table pairs (idx 50-99)...")

for local_idx in range(50):
    idx = 50 + local_idx
    data_a = make_table_values()
    path_a = IMAGES_DIR / f"{idx:05d}_a.png"
    path_b = IMAGES_DIR / f"{idx:05d}_b.png"

    if local_idx < 25:
        draw_table(data_a, path_a)
        draw_table(data_a, path_b)
        record = {
            "image_path_a": str(path_a),
            "image_path_b": str(path_b),
            "diff_type": "table",
            "has_diff": False,
            "question": "Are these two images identical? Answer Yes or No. If No, briefly describe what changed.",
            "answer": "Yes",
            "change_description": "",
        }
    else:
        row_idx = random.randint(0, 3)
        col_idx = random.randint(0, 3)
        data_b = copy.deepcopy(data_a)
        old_val = data_b[row_idx][col_idx]
        delta = random.randint(5, 20) * random.choice([-1, 1])
        new_val = old_val + delta
        data_b[row_idx][col_idx] = new_val
        recalc_totals(data_b)
        draw_table(data_a, path_a)
        draw_table(data_b, path_b)
        row_name = ROW_HEADERS[row_idx]
        col_name = COL_HEADERS[col_idx]
        description = f"{row_name} {col_name} changed from {old_val} to {new_val}"
        record = {
            "image_path_a": str(path_a),
            "image_path_b": str(path_b),
            "diff_type": "table",
            "has_diff": True,
            "question": "Are these two images identical? Answer Yes or No. If No, briefly describe what changed.",
            "answer": f"No. {row_name} {col_name} changed from {old_val} to {new_val}.",
            "change_description": description,
        }
    metadata.append(record)

ts = sum(1 for r in metadata if r["diff_type"] == "table" and not r["has_diff"])
td = sum(1 for r in metadata if r["diff_type"] == "table" and r["has_diff"])
print(f"  Done: {ts} same, {td} different")


# ===========================================================================
# TYPE 3 - UI pairs  (idx 100-149)
# ===========================================================================
METRIC_LABELS = ["Active Users", "Orders Today", "Revenue"]
METRIC_SUBTITLES = ["vs last week", "today so far", "USD today"]

W, H = 600, 400
HEADER_H = 50
HEADER_COLOR = (70, 130, 180)
BG_COLOR = (255, 255, 255)
CARD_BG = (250, 250, 250)
CARD_BORDER = (200, 200, 200)
TITLE_COLOR = (255, 255, 255)
LABEL_COLOR = (100, 100, 100)
VALUE_COLOR = (30, 30, 30)
SUB_COLOR = (150, 150, 150)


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


def draw_ui(metric_values, path):
    img = Image.new("RGB", (W, H), BG_COLOR)
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 0, W - 1, HEADER_H - 1], fill=HEADER_COLOR)
    font_title = load_font(20)
    title_text = "Operations Dashboard"
    tw, th = get_text_size(draw, title_text, font_title)
    draw.text(((W - tw) // 2, (HEADER_H - th) // 2), title_text, fill=TITLE_COLOR, font=font_title)
    card_margin = 20
    card_top = HEADER_H + 30
    card_bottom = H - 30
    card_h = card_bottom - card_top
    card_w = (W - 4 * card_margin) // 3
    font_label = load_font(14)
    font_value = load_font(36)
    font_sub = load_font(11)
    for i, (label, val, subtitle) in enumerate(zip(METRIC_LABELS, metric_values, METRIC_SUBTITLES)):
        x0 = card_margin + i * (card_w + card_margin)
        y0 = card_top
        x1 = x0 + card_w
        y1 = card_bottom
        draw.rectangle([x0, y0, x1, y1], fill=CARD_BG, outline=CARD_BORDER, width=1)
        lw, _ = get_text_size(draw, label, font_label)
        draw.text(((x0 + x1 - lw) // 2, y0 + 18), label, fill=LABEL_COLOR, font=font_label)
        val_str = f"{val:,}"
        vw, vh = get_text_size(draw, val_str, font_value)
        draw.text(((x0 + x1 - vw) // 2, y0 + (card_h - vh) // 2), val_str, fill=VALUE_COLOR, font=font_value)
        sw, _ = get_text_size(draw, subtitle, font_sub)
        draw.text(((x0 + x1 - sw) // 2, y1 - 28), subtitle, fill=SUB_COLOR, font=font_sub)
    img.save(str(path))


def random_ui_values():
    return [
        random.randint(100, 9999),
        random.randint(10, 999),
        random.randint(1000, 99999),
    ]


print("Generating Type 3: UI pairs (idx 100-149)...")

for local_idx in range(50):
    idx = 100 + local_idx
    values_a = random_ui_values()
    path_a = IMAGES_DIR / f"{idx:05d}_a.png"
    path_b = IMAGES_DIR / f"{idx:05d}_b.png"

    if local_idx < 25:
        draw_ui(values_a, path_a)
        draw_ui(values_a, path_b)
        record = {
            "image_path_a": str(path_a),
            "image_path_b": str(path_b),
            "diff_type": "ui",
            "has_diff": False,
            "question": "Are these two images identical? Answer Yes or No. If No, briefly describe what changed.",
            "answer": "Yes",
            "change_description": "",
        }
    else:
        changed_metric = random.randint(0, 2)
        old_val = values_a[changed_metric]
        pct = random.uniform(0.10, 0.30) * random.choice([-1, 1])
        new_val = max(1, round(old_val * (1 + pct)))
        while new_val == old_val:
            pct = random.uniform(0.10, 0.30) * random.choice([-1, 1])
            new_val = max(1, round(old_val * (1 + pct)))
        values_b = values_a[:]
        values_b[changed_metric] = new_val
        draw_ui(values_a, path_a)
        draw_ui(values_b, path_b)
        metric_name = METRIC_LABELS[changed_metric]
        description = f"{metric_name} changed from {old_val} to {new_val}"
        record = {
            "image_path_a": str(path_a),
            "image_path_b": str(path_b),
            "diff_type": "ui",
            "has_diff": True,
            "question": "Are these two images identical? Answer Yes or No. If No, briefly describe what changed.",
            "answer": f"No. {metric_name} changed from {old_val} to {new_val}.",
            "change_description": description,
        }
    metadata.append(record)

us = sum(1 for r in metadata if r["diff_type"] == "ui" and not r["has_diff"])
ud = sum(1 for r in metadata if r["diff_type"] == "ui" and r["has_diff"])
print(f"  Done: {us} same, {ud} different")


# ===========================================================================
# Write metadata.json
# ===========================================================================
meta_path = OUTPUT_DIR / "metadata.json"
with open(str(meta_path), "w") as f:
    json.dump(metadata, f, indent=2)

print(f"\nWrote {len(metadata)} records to {meta_path}")

print("\n--- Summary ---")
for dtype in ["chart", "table", "ui"]:
    s = sum(1 for r in metadata if r["diff_type"] == dtype and not r["has_diff"])
    d = sum(1 for r in metadata if r["diff_type"] == dtype and r["has_diff"])
    print(f"  {dtype:6s}: {s} same, {d} different  (total {s + d})")

total_same = sum(1 for r in metadata if not r["has_diff"])
total_diff = sum(1 for r in metadata if r["has_diff"])
print(f"  TOTAL : {total_same} same, {total_diff} different  (total {len(metadata)})")

imgs = list(IMAGES_DIR.glob("*.png"))
print(f"\nImages written: {len(imgs)} PNG files in {IMAGES_DIR}")
