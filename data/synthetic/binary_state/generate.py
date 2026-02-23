"""
Generate synthetic UI binary state discrimination dataset.

Each image contains MULTIPLE components of the same type:
  - checkbox_list:  4-6 checkboxes, random subset checked
  - radio_group:    3-5 radio options, exactly one selected
  - toggle_panel:   3-5 toggles, random subset on

Question types:
  - Specific item: "Is '[label]' checked?" → yes / no
  - Identify all:  "Which items are checked?" → comma-separated list

200 samples: 80/20 train/test split
"""

import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

random.seed(42)

OUT_DIR = Path(__file__).parent
IMG_DIR = OUT_DIR / "images"
IMG_DIR.mkdir(parents=True, exist_ok=True)

W, H = 480, 400
BG   = "#ffffff"
FONT_SIZE  = 16
LABEL_SIZE = 14


def get_font(size=16, bold=False):
    try:
        return ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", size)
    except Exception:
        return ImageFont.load_default()


# ── low-level drawers ──────────────────────────────────────────────────────────

def draw_checkbox(draw, cx, cy, checked: bool, sz=18):
    x0, y0 = cx - sz // 2, cy - sz // 2
    x1, y1 = cx + sz // 2, cy + sz // 2
    fill = "#1a73e8" if checked else "#ffffff"
    draw.rectangle([x0, y0, x1, y1], outline="#555", width=2, fill=fill)
    if checked:
        draw.line([(x0+3, cy), (cx-2, y1-4), (x1-3, y0+4)],
                  fill="#ffffff", width=2)


def draw_radio(draw, cx, cy, selected: bool, r=10):
    draw.ellipse([cx-r, cy-r, cx+r, cy+r], outline="#555", width=2, fill="#ffffff")
    if selected:
        draw.ellipse([cx-5, cy-5, cx+5, cy+5], fill="#1a73e8")


def draw_toggle(draw, cx, cy, on: bool, tw=48, th=26):
    x0, y0 = cx - tw//2, cy - th//2
    x1, y1 = cx + tw//2, cy + th//2
    fill = "#1a73e8" if on else "#cccccc"
    draw.rounded_rectangle([x0, y0, x1, y1], radius=th//2, fill=fill)
    kr = th//2 - 3
    kx = x1 - kr - 3 if on else x0 + kr + 3
    draw.ellipse([kx-kr, y0+3, kx+kr, y1-3], fill="#ffffff")


def draw_text(draw, text, x, y, font, color="#222222"):
    draw.text((x, y), text, fill=color, font=font)


# ── scene generators ───────────────────────────────────────────────────────────

CHECKBOX_LABELS = [
    ["Receive email updates", "SMS notifications", "Weekly digest",
     "Marketing offers", "Security alerts", "Product news"],
    ["Auto-save drafts", "Spell check", "Grammar suggestions",
     "Show formatting", "Dark mode", "Compact view"],
    ["Enable 2FA", "Remember device", "Allow cookies",
     "Share analytics", "Public profile", "Show online status"],
    ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"],
]

RADIO_LABELS = [
    ["Standard shipping (5-7 days)", "Express shipping (2-3 days)",
     "Overnight delivery (1 day)", "In-store pickup"],
    ["Personal", "Business", "Enterprise", "Non-profit"],
    ["Credit card", "PayPal", "Bank transfer", "Cryptocurrency"],
    ["English", "Spanish", "French", "German", "Japanese"],
    ["Low", "Medium", "High", "Critical"],
]

TOGGLE_LABELS = [
    ["Wi-Fi", "Bluetooth", "Airplane mode", "Location", "Do Not Disturb"],
    ["Dark mode", "Auto-brightness", "Night shift", "True Tone", "Bold text"],
    ["Notifications", "Background refresh", "Auto-update", "iCloud sync"],
]


def make_checkbox_list(n_items=None):
    """Checkbox list, random subset checked. Returns (img, records)."""
    label_set = random.choice(CHECKBOX_LABELS)
    if n_items is None:
        n_items = random.randint(4, 6)
    n_items = min(n_items, len(label_set))
    labels = random.sample(label_set, n_items)

    # At least 1 checked, at least 1 unchecked
    n_checked = random.randint(1, n_items - 1)
    checked_set = set(random.sample(range(n_items), n_checked))
    states = [i in checked_set for i in range(n_items)]

    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)
    font = get_font(FONT_SIZE)
    title_font = get_font(FONT_SIZE + 2)

    draw_text(draw, "Preferences", 30, 20, title_font, "#111111")
    draw.line([(30, 46), (W-30, 46)], fill="#dddddd", width=1)

    item_h = (H - 80) // n_items
    cx = 55
    for i, (label, checked) in enumerate(zip(labels, states)):
        cy = 70 + i * item_h + item_h // 2
        draw_checkbox(draw, cx, cy, checked)
        color = "#111111" if checked else "#555555"
        draw_text(draw, label, cx + 26, cy - FONT_SIZE // 2, font, color)

    return img, labels, states


def make_radio_group(n_items=None):
    """Radio group, exactly one selected."""
    label_set = random.choice(RADIO_LABELS)
    if n_items is None:
        n_items = random.randint(3, min(5, len(label_set)))
    labels = label_set[:n_items]
    selected_idx = random.randint(0, n_items - 1)

    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)
    font = get_font(FONT_SIZE)
    title_font = get_font(FONT_SIZE + 2)

    draw_text(draw, "Select an option", 30, 20, title_font, "#111111")
    draw.line([(30, 46), (W-30, 46)], fill="#dddddd", width=1)

    item_h = (H - 80) // n_items
    cx = 55
    for i, label in enumerate(labels):
        cy = 70 + i * item_h + item_h // 2
        selected = (i == selected_idx)
        draw_radio(draw, cx, cy, selected)
        color = "#111111" if selected else "#555555"
        draw_text(draw, label, cx + 24, cy - FONT_SIZE // 2, font, color)

    return img, labels, selected_idx


def make_toggle_panel(n_items=None):
    """Toggle panel, random subset on."""
    label_set = random.choice(TOGGLE_LABELS)
    if n_items is None:
        n_items = random.randint(3, min(5, len(label_set)))
    labels = label_set[:n_items]

    n_on = random.randint(1, n_items - 1)
    on_set = set(random.sample(range(n_items), n_on))
    states = [i in on_set for i in range(n_items)]

    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)
    font = get_font(FONT_SIZE)
    title_font = get_font(FONT_SIZE + 2)

    draw_text(draw, "Settings", 30, 20, title_font, "#111111")
    draw.line([(30, 46), (W-30, 46)], fill="#dddddd", width=1)

    item_h = (H - 80) // n_items
    label_x = 40
    toggle_cx = W - 70
    for i, (label, on) in enumerate(zip(labels, states)):
        cy = 70 + i * item_h + item_h // 2
        color = "#111111" if on else "#555555"
        draw_text(draw, label, label_x, cy - FONT_SIZE // 2, font, color)
        draw_toggle(draw, toggle_cx, cy, on)
        draw.line([(30, cy + item_h//2), (W-30, cy + item_h//2)],
                  fill="#eeeeee", width=1)

    return img, labels, states


# ── question generators ────────────────────────────────────────────────────────

def make_checkbox_sample(idx):
    img, labels, states = make_checkbox_list()
    fname = f"{idx:05d}.png"
    img.save(IMG_DIR / fname)

    checked_labels = [l for l, s in zip(labels, states) if s]

    # 50% chance: ask about specific item; 50%: ask to list all checked
    if random.random() < 0.5:
        target_i = random.randint(0, len(labels) - 1)
        target = labels[target_i]
        answer = "yes" if states[target_i] else "no"
        question = f"Is the '{target}' checkbox checked?"
        q_type = "specific"
    else:
        answer = ", ".join(checked_labels) if checked_labels else "none"
        question = "Which checkboxes are checked? List all checked items."
        q_type = "list_all"

    return {
        "image_path": str(IMG_DIR / fname),
        "comp_type": "checkbox_list",
        "q_type": q_type,
        "question": question,
        "answer": answer,
        "all_labels": labels,
        "checked_labels": checked_labels,
        "split": "test" if idx % 5 == 0 else "train",
    }


def make_radio_sample(idx):
    img, labels, selected_idx = make_radio_group()
    fname = f"{idx:05d}.png"
    img.save(IMG_DIR / fname)

    selected_label = labels[selected_idx]

    if random.random() < 0.5:
        target_i = random.randint(0, len(labels) - 1)
        target = labels[target_i]
        answer = "yes" if target_i == selected_idx else "no"
        question = f"Is '{target}' selected?"
        q_type = "specific"
    else:
        answer = selected_label
        question = "Which option is currently selected?"
        q_type = "identify"

    return {
        "image_path": str(IMG_DIR / fname),
        "comp_type": "radio_group",
        "q_type": q_type,
        "question": question,
        "answer": answer,
        "all_labels": labels,
        "selected_label": selected_label,
        "split": "test" if idx % 5 == 0 else "train",
    }


def make_toggle_sample(idx):
    img, labels, states = make_toggle_panel()
    fname = f"{idx:05d}.png"
    img.save(IMG_DIR / fname)

    on_labels = [l for l, s in zip(labels, states) if s]

    if random.random() < 0.5:
        target_i = random.randint(0, len(labels) - 1)
        target = labels[target_i]
        answer = "yes" if states[target_i] else "no"
        question = f"Is '{target}' turned on?"
        q_type = "specific"
    else:
        answer = ", ".join(on_labels) if on_labels else "none"
        question = "Which toggles are currently on? List all."
        q_type = "list_all"

    return {
        "image_path": str(IMG_DIR / fname),
        "comp_type": "toggle_panel",
        "q_type": q_type,
        "question": question,
        "answer": answer,
        "all_labels": labels,
        "on_labels": on_labels,
        "split": "test" if idx % 5 == 0 else "train",
    }


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    makers = [make_checkbox_sample, make_radio_sample, make_toggle_sample]
    # ~67 samples each → 200 total
    per_type = 67
    records = []

    idx = 0
    for maker in makers:
        for _ in range(per_type):
            records.append(maker(idx))
            idx += 1

    # shuffle and save
    random.shuffle(records)
    meta_path = OUT_DIR / "metadata.json"
    with open(meta_path, "w") as f:
        json.dump(records, f, indent=2)

    from collections import Counter
    print(f"Generated {len(records)} samples → {meta_path}")
    print("By type :", dict(Counter(r["comp_type"] for r in records)))
    print("By split:", dict(Counter(r["split"]     for r in records)))
    print("Q-types :", dict(Counter(r["q_type"]    for r in records)))


if __name__ == "__main__":
    main()
