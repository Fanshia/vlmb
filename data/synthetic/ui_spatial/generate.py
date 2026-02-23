"""
Synthetic UI Spatial Relations Generator
=========================================
Creates web-form style UI screenshots with ALL element positions tracked,
then generates spatial relationship questions between labeled UI elements.

Key difference from simple shapes: elements are real UI components (buttons,
inputs, checkboxes, dropdowns) referenced by label — more realistic and harder.

Question types
--------------
  binary_horizontal      : "Is the '[A]' [type] to the LEFT of the '[B]' [type]?"  → yes/no
  binary_vertical      : "Is the '[A]' [type] ABOVE the '[B]' [type]?"           → yes/no
  count_horizontal    : "How many elements are to the LEFT of the '[A]' [type]?" → 0/1/2
  count_vertical   : "How many elements are ABOVE the '[A]' [type]?"          → integer
  same_row      : "Are the '[A]' and '[B]' on the SAME ROW?"               → yes/no
  immediate_horizontal: "Which element is immediately to the RIGHT of '[A]'?"   → label
  immediate_vertical: "Which element is immediately BELOW '[A]'?"             → label

Target: ~120 UI images × 4 questions = ~480 samples, 20% test split.
"""

import json
import random
import math
from pathlib import Path
from collections import Counter

from PIL import Image, ImageDraw, ImageFont

random.seed(42)

OUT_DIR = Path(__file__).parent
IMG_DIR = OUT_DIR / "images"
IMG_DIR.mkdir(parents=True, exist_ok=True)

W, H = 800, 580

# ── colors (match existing UI style) ─────────────────────────────────────────
C = {
    "page":        "#F5F5F5",
    "card":        "#FFFFFF",
    "nav":         "#FFFFFF",
    "border":      "#E0E0E0",
    "in_border":   "#CCCCCC",
    "in_fill":     "#FFFFFF",
    "placeholder": "#AAAAAA",
    "label":       "#333333",
    "title":       "#111111",
    "nav_text":    "#555555",
    "link":        "#1565C0",
    "check_on":    "#1565C0",
    "check_off":   "#FFFFFF",
    "shadow":      "#DDDDDD",
    "divider":     "#EEEEEE",
}

BTN_STYLES = {
    "primary":   ("#1565C0", "#FFFFFF"),
    "secondary": ("#757575", "#FFFFFF"),
    "success":   ("#2E7D32", "#FFFFFF"),
    "danger":    ("#C62828", "#FFFFFF"),
    "outline":   ("#FFFFFF", "#1565C0"),   # (fill, text)
}

# ── font loading ──────────────────────────────────────────────────────────────
def load_font(size):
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

FONT_SM   = load_font(12)
FONT_BASE = load_font(14)
FONT_MED  = load_font(16)
FONT_LG   = load_font(20)
FONT_TITLE = load_font(22)
FONT_NAV  = load_font(13)
FONT_APPNAME = load_font(18)

# ── text measuring ────────────────────────────────────────────────────────────
def text_size(draw, text, font):
    bb = draw.textbbox((0, 0), text, font=font)
    return bb[2] - bb[0], bb[3] - bb[1]

def draw_text_centered(draw, text, cx, cy, font, color):
    tw, th = text_size(draw, text, font)
    draw.text((cx - tw // 2, cy - th // 2), text, fill=color, font=font)

# ── element drawing primitives ────────────────────────────────────────────────

def draw_button(draw, x1, y1, x2, y2, label, style="primary"):
    fill, txt_col = BTN_STYLES[style]
    r = 5
    draw.rounded_rectangle([x1, y1, x2, y2], radius=r, fill=fill, outline=fill)
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    draw_text_centered(draw, label, cx, cy, FONT_BASE, txt_col)

def draw_input(draw, x1, y1, x2, y2, placeholder):
    draw.rounded_rectangle([x1, y1, x2, y2], radius=4,
                           fill=C["in_fill"], outline=C["in_border"])
    draw.text((x1 + 10, y1 + (y2 - y1) // 2 - 7),
              placeholder, fill=C["placeholder"], font=FONT_BASE)

def draw_dropdown(draw, x1, y1, x2, y2, label):
    draw.rounded_rectangle([x1, y1, x2, y2], radius=4,
                           fill=C["in_fill"], outline=C["in_border"])
    draw.text((x1 + 10, y1 + (y2 - y1) // 2 - 7),
              label, fill=C["placeholder"], font=FONT_BASE)
    # arrow
    arrow_x = x2 - 20
    arrow_y = (y1 + y2) // 2
    draw.polygon([(arrow_x, arrow_y - 4),
                  (arrow_x + 10, arrow_y - 4),
                  (arrow_x + 5, arrow_y + 4)], fill=C["in_border"])

def draw_checkbox(draw, x, y, label, checked=False):
    bx1, by1, bx2, by2 = x, y, x + 18, y + 18
    bg = C["check_on"] if checked else C["check_off"]
    draw.rectangle([bx1, by1, bx2, by2], fill=bg, outline=C["in_border"], width=2)
    if checked:
        draw.line([(bx1 + 3, by1 + 9), (bx1 + 7, by2 - 4),
                   (bx2 - 2, by1 + 3)], fill="#FFFFFF", width=2)
    draw.text((bx2 + 8, by1 + 1), label, fill=C["label"], font=FONT_BASE)

def draw_link(draw, x, y, label):
    tw, th = text_size(draw, label, FONT_BASE)
    draw.text((x, y), label, fill=C["link"], font=FONT_BASE)
    draw.line([(x, y + th + 1), (x + tw, y + th + 1)], fill=C["link"], width=1)


# ── label/element pools ───────────────────────────────────────────────────────

INPUT_POOL = [
    ("Email", "Email address"),
    ("Password", "Password"),
    ("Username", "Username"),
    ("First Name", "First name"),
    ("Last Name", "Last name"),
    ("Phone", "Phone number"),
    ("Company", "Company name"),
    ("Address", "Street address"),
    ("City", "City"),
    ("Zip Code", "ZIP / Postal code"),
    ("Job Title", "Job title"),
    ("Website", "https://"),
    ("Notes", "Add a note..."),
    ("Search", "Search..."),
    ("API Key", "API key"),
    ("Token", "Access token"),
]

DROPDOWN_POOL = [
    ("Country", "Select country"),
    ("Language", "Select language"),
    ("Timezone", "Select timezone"),
    ("Currency", "Select currency"),
    ("Department", "Select department"),
    ("Role", "Select role"),
    ("Plan", "Select plan"),
    ("Category", "Select category"),
]

CHECKBOX_POOL = [
    ("Remember me", False),
    ("Subscribe to newsletter", False),
    ("Accept terms", False),
    ("Enable notifications", True),
    ("Two-factor auth", False),
    ("Public profile", True),
    ("Dark mode", False),
    ("Auto-save", True),
    ("Show tips", True),
    ("Beta features", False),
]

BUTTON_POOL = [
    ("Sign In",   "primary"),
    ("Sign Up",   "primary"),
    ("Submit",    "primary"),
    ("Save",      "success"),
    ("Save Changes", "success"),
    ("Update",    "success"),
    ("Cancel",    "secondary"),
    ("Reset",     "secondary"),
    ("Back",      "secondary"),
    ("Delete",    "danger"),
    ("Remove",    "danger"),
    ("Next",      "primary"),
    ("Continue",  "primary"),
    ("Apply",     "primary"),
    ("Confirm",   "success"),
    ("Discard",   "secondary"),
    ("Upload",    "outline"),
    ("Export",    "outline"),
    ("Preview",   "outline"),
]

LINK_POOL = [
    "Forgot password?",
    "Terms of Service",
    "Privacy Policy",
    "Learn more",
    "View all",
    "Edit profile",
    "Contact support",
    "Cancel subscription",
]

NAV_ITEMS_POOL = [
    ["Home", "Dashboard", "Settings", "Help"],
    ["Overview", "Analytics", "Reports", "Account"],
    ["Projects", "Team", "Billing", "Profile"],
    ["Feed", "Messages", "Notifications", "Settings"],
]

APP_NAMES = ["AppName", "FormFlow", "DashUI", "Workspace", "Portal", "Manager"]

TITLES = [
    "Account Settings", "User Profile", "Sign In", "Create Account",
    "Personal Information", "Security Settings", "Notification Preferences",
    "Billing & Plans", "Team Management", "Project Settings",
]


# ── layout engine ─────────────────────────────────────────────────────────────
#
# Card occupies x: 40–760, y: 70–560  (720 wide, 490 tall)
# Inside padding: 30px on all sides
# Two columns:
#   left  col: x 70–385
#   right col: x 415–730
# Row height: 44px (inputs/dropdowns/buttons), 28px (checkboxes/links)
# Row gap: 16px
# Title row: y ~100 (height 36)

CARD_X1, CARD_Y1 = 40, 65
CARD_X2, CARD_Y2 = 760, 555
CARD_PAD_X = 30
CARD_PAD_Y = 20
COL_GAP = 30

INNER_X1 = CARD_X1 + CARD_PAD_X           # 70
INNER_X2 = CARD_X2 - CARD_PAD_X           # 730
INNER_MID = (INNER_X1 + INNER_X2) // 2    # 400
L_X1, L_X2 = INNER_X1, INNER_MID - COL_GAP // 2   # 70 – 385
R_X1, R_X2 = INNER_MID + COL_GAP // 2, INNER_X2   # 415 – 730

TITLE_Y = CARD_Y1 + CARD_PAD_Y + 8        # ~93
ROW_START_Y = TITLE_Y + 50                # ~143
ROW_H_TALL = 44    # inputs, dropdowns, buttons
ROW_H_SHORT = 28   # checkboxes, links
ROW_GAP = 16

EL_HEIGHT_TALL  = 38
EL_HEIGHT_SHORT = 22


def rows_for(elements):
    """
    Given a list of element specs (dicts), assign each to (row_idx, col) and
    return a list of placed element dicts with pixel bounding boxes.

    An element spec: {"label": str, "etype": str, "col": "left"|"right"|"full",
                      "style": ..., "checked": bool, "placeholder": str}

    Output element dict adds: x1, y1, x2, y2, cx, cy  (pixels)
    """
    row_heights = []   # (height, [elems_in_row])
    rows = []
    cur_row = {"left": None, "right": None}

    def flush_row():
        nonlocal cur_row
        if cur_row["left"] or cur_row["right"]:
            h = max(
                (ROW_H_TALL if cur_row["left"] and cur_row["left"]["etype"] not in ("checkbox", "link") else ROW_H_SHORT) if cur_row["left"] else 0,
                (ROW_H_TALL if cur_row["right"] and cur_row["right"]["etype"] not in ("checkbox", "link") else ROW_H_SHORT) if cur_row["right"] else 0,
            )
            rows.append((h, dict(cur_row)))
            cur_row = {"left": None, "right": None}

    for el in elements:
        if el["col"] == "full":
            flush_row()
            h = ROW_H_TALL if el["etype"] not in ("checkbox", "link") else ROW_H_SHORT
            rows.append((h, {"left": el, "right": None, "full": True}))
        elif el["col"] == "left":
            if cur_row["left"]:
                flush_row()
            cur_row["left"] = el
        else:  # right
            if cur_row["right"]:
                flush_row()
            cur_row["right"] = el
            # auto-flush if both are filled
            if cur_row["left"]:
                flush_row()

    flush_row()

    # assign pixel positions
    placed = []
    y = ROW_START_Y
    for row_h, row_dict in rows:
        is_full = row_dict.get("full", False)
        for side in ("left", "right"):
            el = row_dict.get(side)
            if el is None:
                continue
            if is_full or side == "left" and row_dict["right"] is None:
                x1, x2 = INNER_X1, INNER_X2
            elif side == "left":
                x1, x2 = L_X1, L_X2
            else:
                x1, x2 = R_X1, R_X2

            el_h = EL_HEIGHT_TALL if el["etype"] not in ("checkbox", "link") else EL_HEIGHT_SHORT
            y1 = y + (row_h - el_h) // 2
            y2 = y1 + el_h
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            placed.append({**el, "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                           "cx": cx, "cy": cy, "row_idx": len(placed)})

        y += row_h + ROW_GAP

    return placed, y   # placed elements + final y


# ── navbar drawing ─────────────────────────────────────────────────────────────

def draw_navbar(draw, app_name, nav_items):
    # Background
    draw.rectangle([0, 0, W, 50], fill=C["nav"])
    draw.line([(0, 50), (W, 50)], fill=C["border"], width=1)
    # AppName
    draw.text((15, 14), app_name, fill=C["title"], font=FONT_APPNAME)
    # Nav items (centered)
    nav_str = "   ".join(nav_items)
    tw, _ = text_size(draw, nav_str, FONT_NAV)
    x = (W - tw) // 2
    for item in nav_items:
        iw, _ = text_size(draw, item, FONT_NAV)
        draw.text((x, 17), item, fill=C["nav_text"], font=FONT_NAV)
        x += iw + text_size(draw, "   ", FONT_NAV)[0]
    # Icons (right)
    for i, sym in enumerate(["⚙", "✕"]):
        draw.text((W - 60 + i * 28, 14), sym, fill=C["nav_text"], font=FONT_NAV)


# ── card drawing ───────────────────────────────────────────────────────────────

def draw_card(draw, title):
    # shadow
    draw.rounded_rectangle([CARD_X1 + 3, CARD_Y1 + 3, CARD_X2 + 3, CARD_Y2 + 3],
                           radius=8, fill=C["shadow"])
    # card
    draw.rounded_rectangle([CARD_X1, CARD_Y1, CARD_X2, CARD_Y2],
                           radius=8, fill=C["card"], outline=C["border"])
    # title
    draw.text((INNER_X1, TITLE_Y), title, fill=C["title"], font=FONT_TITLE)
    # divider
    draw.line([(INNER_X1, TITLE_Y + 34), (INNER_X2, TITLE_Y + 34)],
              fill=C["divider"], width=1)


# ── element drawing dispatch ───────────────────────────────────────────────────

def draw_element(draw, el):
    et = el["etype"]
    x1, y1, x2, y2 = el["x1"], el["y1"], el["x2"], el["y2"]
    if et == "button":
        draw_button(draw, x1, y1, x2, y2, el["label"], el.get("style", "primary"))
    elif et == "input":
        draw_input(draw, x1, y1, x2, y2, el.get("placeholder", el["label"]))
    elif et == "dropdown":
        draw_dropdown(draw, x1, y1, x2, y2, el.get("placeholder", el["label"]))
    elif et == "checkbox":
        draw_checkbox(draw, x1 + 2, y1 + 3, el["label"], el.get("checked", False))
    elif et == "link":
        draw_link(draw, x1 + 2, y1 + 3, el["label"])


# ── element reference name (used in questions) ────────────────────────────────

def ref_name(el):
    et = el["etype"]
    lbl = el["label"]
    if et == "button":
        return f"'{lbl}' button"
    elif et == "input":
        return f"'{lbl}' field"
    elif et == "dropdown":
        return f"'{lbl}' dropdown"
    elif et == "checkbox":
        return f"'{lbl}' checkbox"
    elif et == "link":
        return f"'{lbl}' link"
    return f"'{lbl}'"


# ── question generators ────────────────────────────────────────────────────────

def q_binary_horizontal(a, b):
    """Is [A] to the LEFT of [B]?"""
    if abs(a["cx"] - b["cx"]) < 30:
        return None
    answer = "yes" if a["cx"] < b["cx"] else "no"
    return {
        "q_type":   "binary_horizontal",
        "question": f"Is the {ref_name(a)} to the LEFT of the {ref_name(b)}?",
        "answer":   answer,
    }

def q_binary_vertical(a, b):
    """Is [A] ABOVE [B]?"""
    if abs(a["cy"] - b["cy"]) < 20:
        return None
    answer = "yes" if a["cy"] < b["cy"] else "no"
    return {
        "q_type":   "binary_vertical",
        "question": f"Is the {ref_name(a)} above the {ref_name(b)}?",
        "answer":   answer,
    }

def q_count_horizontal(ref_el, all_els):
    """How many elements are to the LEFT of [A]?  (cx < ref_cx - 30)"""
    others = [e for e in all_els if e is not ref_el]
    count  = sum(1 for e in others if e["cx"] < ref_el["cx"] - 30)
    return {
        "q_type":   "count_horizontal",
        "question": f"How many elements are to the LEFT of the {ref_name(ref_el)}?",
        "answer":   str(count),
    }

def q_count_vertical(ref_el, all_els):
    """How many elements are ABOVE [A]?  (cy < ref_cy - 20)"""
    others = [e for e in all_els if e is not ref_el]
    count  = sum(1 for e in others if e["cy"] < ref_el["cy"] - 20)
    return {
        "q_type":   "count_vertical",
        "question": f"How many elements are above the {ref_name(ref_el)} in the UI?",
        "answer":   str(count),
    }

def q_same_row(a, b):
    """Are [A] and [B] on the same row?"""
    same = abs(a["cy"] - b["cy"]) < 25
    return {
        "q_type":   "same_row",
        "question": f"Are the {ref_name(a)} and the {ref_name(b)} on the same row?",
        "answer":   "yes" if same else "no",
    }

def q_immediate_horizontal(ref_el, all_els):
    """Which element is immediately to the RIGHT of [A]?
       = closest element with cx > ref_cx + 20, same approximate row (|cy| < 30)"""
    candidates = [
        e for e in all_els
        if e is not ref_el
        and e["cx"] > ref_el["cx"] + 20
        and abs(e["cy"] - ref_el["cy"]) < 30
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda e: e["cx"])
    # ensure clear gap (not a tie within 40px)
    if len(candidates) >= 2 and candidates[1]["cx"] - candidates[0]["cx"] < 40:
        return None
    winner = candidates[0]
    return {
        "q_type":   "immediate_horizontal",
        "question": f"Which element is immediately to the RIGHT of the {ref_name(ref_el)}?",
        "answer":   ref_name(winner),
    }

def q_immediate_vertical(ref_el, all_els):
    """Which element is immediately BELOW [A]?
       = closest element with cy > ref_cy + 15, within ±200px horizontally"""
    candidates = [
        e for e in all_els
        if e is not ref_el
        and e["cy"] > ref_el["cy"] + 15
        and abs(e["cx"] - ref_el["cx"]) < 200
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda e: e["cy"])
    if len(candidates) >= 2 and candidates[1]["cy"] - candidates[0]["cy"] < 20:
        return None
    winner = candidates[0]
    return {
        "q_type":   "immediate_vertical",
        "question": f"Which element is immediately below the {ref_name(ref_el)} in the UI?",
        "answer":   ref_name(winner),
    }


# ── image + layout factory ────────────────────────────────────────────────────

def make_screen():
    """
    Returns (PIL image, list of placed element dicts).
    Each element dict has: label, etype, cx, cy, x1, y1, x2, y2
    """
    title    = random.choice(TITLES)
    app_name = random.choice(APP_NAMES)
    nav_items = random.choice(NAV_ITEMS_POOL)

    # Sample a pool of elements for this screen
    n_inputs     = random.randint(2, 4)
    n_dropdowns  = random.randint(1, 2)
    n_checkboxes = random.randint(1, 3)
    n_buttons    = random.randint(2, 4)
    n_links      = random.randint(1, 2)

    inputs    = [{"label": l, "etype": "input",    "placeholder": p, "col": None}
                 for l, p in random.sample(INPUT_POOL, n_inputs)]
    dropdowns = [{"label": l, "etype": "dropdown", "placeholder": p, "col": None}
                 for l, p in random.sample(DROPDOWN_POOL, n_dropdowns)]
    cbs       = [{"label": l, "etype": "checkbox", "checked": c, "col": None}
                 for l, c in random.sample(CHECKBOX_POOL, n_checkboxes)]
    buttons   = []
    used_btn_labels = set()
    for lbl, style in random.sample(BUTTON_POOL, n_buttons):
        if lbl not in used_btn_labels:
            buttons.append({"label": lbl, "etype": "button", "style": style, "col": None})
            used_btn_labels.add(lbl)
    links     = [{"label": l, "etype": "link", "col": None}
                 for l in random.sample(LINK_POOL, n_links)]

    all_els = inputs + dropdowns + cbs + buttons + links
    random.shuffle(all_els)

    # Assign column layout
    # inputs & dropdowns: prefer left/right alternating
    # checkboxes: left or full
    # buttons: group at bottom, left/right
    # links: left or full
    lc = 0  # left column count
    rc = 0  # right column count
    for el in all_els:
        et = el["etype"]
        if et == "checkbox":
            el["col"] = "left" if random.random() < 0.6 else "full"
        elif et == "link":
            el["col"] = "left" if random.random() < 0.6 else "full"
        elif et == "button":
            # buttons tend to pair up left/right
            if lc <= rc:
                el["col"] = "left"; lc += 1
            else:
                el["col"] = "right"; rc += 1
        else:
            # inputs/dropdowns: alternate
            if lc <= rc:
                el["col"] = "left"; lc += 1
            else:
                el["col"] = "right"; rc += 1

    placed, final_y = rows_for(all_els)

    # If content overflows card, trim last few elements
    while final_y > CARD_Y2 - 20 and len(placed) > 4:
        placed = placed[:-1]
        _, final_y = rows_for([p for p in placed])

    # Draw
    img  = Image.new("RGB", (W, H), C["page"])
    draw = ImageDraw.Draw(img)
    draw_navbar(draw, app_name, nav_items)
    draw_card(draw, title)
    for el in placed:
        draw_element(draw, el)

    return img, placed


# ── question sampling from one screen ─────────────────────────────────────────

Q_TYPES_ORDERED = [
    "binary_horizontal", "binary_vertical", "same_row",
    "immediate_horizontal", "immediate_vertical",
    "count_horizontal", "count_vertical",
]

TARGET_PER_TYPE = {
    "binary_horizontal":       80,
    "binary_vertical":       80,
    "same_row":       60,
    "immediate_horizontal": 60,
    "immediate_vertical": 60,
    "count_horizontal":     60,
    "count_vertical":    60,
}
TOTAL_TARGET = sum(TARGET_PER_TYPE.values())   # 460


def sample_questions(placed, counters):
    """
    From one screen's placed elements, generate a diverse set of questions
    that still need more samples (according to counters).
    Returns list of question dicts (without image_path, split).
    """
    if len(placed) < 2:
        return []

    questions = []
    tried = set()

    def try_add(qt, fn, *args):
        if counters.get(qt, 0) >= TARGET_PER_TYPE.get(qt, 0):
            return
        key = (qt,) + tuple(id(a) for a in args if isinstance(a, dict))
        if key in tried:
            return
        tried.add(key)
        rec = fn(*args)
        if rec:
            questions.append(rec)

    pairs = [(a, b) for i, a in enumerate(placed)
             for j, b in enumerate(placed) if i != j]
    random.shuffle(pairs)

    for a, b in pairs[:40]:
        try_add("binary_horizontal",  q_binary_horizontal, a, b)
        try_add("binary_vertical",  q_binary_vertical, a, b)
        try_add("same_row",  q_same_row, a, b)

    for el in placed:
        try_add("immediate_horizontal", q_immediate_horizontal, el, placed)
        try_add("immediate_vertical", q_immediate_vertical, el, placed)
        try_add("count_horizontal",  q_count_horizontal,  el, placed)
        try_add("count_vertical", q_count_vertical, el, placed)

    # limit to 5 questions per image to keep diversity
    random.shuffle(questions)
    return questions[:5]


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    records  = []
    counters = {qt: 0 for qt in TARGET_PER_TYPE}
    img_idx  = 0

    MAX_IMAGES = 400   # safety cap

    while sum(counters.values()) < TOTAL_TARGET and img_idx < MAX_IMAGES:
        img, placed = make_screen()

        if len(placed) < 3:
            img_idx += 1
            continue

        questions = sample_questions(placed, counters)
        if not questions:
            img_idx += 1
            continue

        fname = f"{img_idx:05d}.png"
        img.save(IMG_DIR / fname)

        for q_rec in questions:
            qt = q_rec["q_type"]
            if counters[qt] >= TARGET_PER_TYPE[qt]:
                continue
            record = {
                "image_path":  str(IMG_DIR / fname),
                "question":    q_rec["question"],
                "answer":      q_rec["answer"],
                "q_type":      q_rec["q_type"],
                "n_elements":  len(placed),
                "elements":    [{"label": e["label"], "etype": e["etype"],
                                 "cx": e["cx"], "cy": e["cy"]}
                                for e in placed],
                "split":       "test" if sum(counters.values()) % 5 == 0 else "train",
                "task":        "ui_spatial",
            }
            records.append(record)
            counters[qt] += 1

        img_idx += 1

    random.shuffle(records)

    meta_path = OUT_DIR / "metadata.json"
    with open(meta_path, "w") as f:
        json.dump(records, f, indent=2)

    print(f"Generated {len(records)} samples from {img_idx} images → {meta_path}")
    print("Q-types   :", dict(Counter(r["q_type"] for r in records)))
    print("Splits    :", dict(Counter(r["split"]  for r in records)))
    print("N-elements:", dict(sorted(Counter(r["n_elements"] for r in records).items())))


if __name__ == "__main__":
    main()
