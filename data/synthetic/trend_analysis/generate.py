"""
Trend Analysis — Synthetic Data Generator
==========================================
Stock price line chart with labeled months (Jan–Dec).
Three question types per chart:
  - count_up   : "Since {month}, how many upward trends are there?"
  - count_down : "Since {month}, how many downward trends are there?"
  - overall    : "What is the overall price trend since {month}?"

Difficulty controls the magnitude of each trend swing:
  easy   : 20–40% swing  → large visible reversals
  medium : 10–20% swing  → moderate reversals
  hard   : 4–10%  swing  → subtle reversals, hard to distinguish from noise

N_CHARTS_PER_DIFF = 40  → 120 charts × 3 questions = 360 records total
"""

import json
import random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

OUT_DIR = Path(__file__).parent
IMG_DIR = OUT_DIR / "images"
IMG_DIR.mkdir(parents=True, exist_ok=True)

random.seed(42)
np.random.seed(42)

MONTHS      = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
PIVOT_MONTH = "May"          # question always asks "since May"
PIVOT_IDX   = MONTHS.index(PIVOT_MONTH)   # = 4

N_CHARTS_PER_DIFF = 40
DIFFICULTIES = {
    "easy":   (0.20, 0.40),
    "medium": (0.10, 0.20),
    "hard":   (0.04, 0.10),
}

metadata = []
global_idx = 0


# ── helpers ───────────────────────────────────────────────────────────────────

def build_price_series(n_months, pivot_idx, n_segments_after, swing_range):
    """
    Build monthly prices such that after pivot_idx there are exactly
    n_segments_after trend segments (alternating up/down).
    Returns prices as a list of length n_months.
    """
    prices = [100.0]

    # before pivot: smooth random walk (boring background)
    for _ in range(pivot_idx):
        drift = random.uniform(-0.02, 0.02)
        prices.append(prices[-1] * (1 + drift))

    # after pivot: controlled alternating trend segments
    # distribute remaining months into n_segments_after segments
    months_left  = n_months - pivot_idx - 1   # months after pivot
    # each segment gets at least 1 month
    seg_lengths  = [1] * n_segments_after
    extra        = months_left - n_segments_after
    for _ in range(extra):
        seg_lengths[random.randint(0, n_segments_after - 1)] += 1

    # first segment direction: random
    direction = random.choice([1, -1])   # +1 = up, -1 = down
    first_dir = direction

    for seg_len in seg_lengths:
        swing_pct = random.uniform(*swing_range)
        # spread swing evenly across seg_len months
        step_pct  = direction * swing_pct / seg_len
        for _ in range(seg_len):
            prices.append(prices[-1] * (1 + step_pct))
        direction *= -1   # alternate

    # overall trend = direction of first segment (up if first_dir=+1)
    # BUT overall = compare price at pivot vs price at end
    pivot_price = prices[pivot_idx]
    end_price   = prices[-1]
    if end_price > pivot_price * 1.02:
        overall = "upward"
    elif end_price < pivot_price * 0.98:
        overall = "downward"
    else:
        overall = "sideways"

    # count up/down segments after pivot
    count_up   = sum(1 for i, d in enumerate([1 if seg_lengths else 0])
                     for _ in [None])   # will recount below
    # recount from first_dir
    dirs = []
    d = first_dir
    for _ in seg_lengths:
        dirs.append(d)
        d *= -1
    count_up   = sum(1 for d in dirs if d ==  1)
    count_down = sum(1 for d in dirs if d == -1)

    return prices, count_up, count_down, overall


def draw_stock_chart(prices, path, title=""):
    months = MONTHS[:len(prices)]
    fig, ax = plt.subplots(figsize=(10, 5))

    # shade region after pivot
    ax.axvspan(PIVOT_IDX, len(prices) - 1, alpha=0.06, color="steelblue")
    ax.axvline(PIVOT_IDX, color="steelblue", linestyle="--", linewidth=1,
               alpha=0.7, label=f"{PIVOT_MONTH} (pivot)")

    ax.plot(range(len(prices)), prices, color="#222222", linewidth=2)
    ax.fill_between(range(len(prices)), prices,
                    min(prices) * 0.97, alpha=0.08, color="grey")

    ax.set_xticks(range(len(prices)))
    ax.set_xticklabels(months, fontsize=10)
    ax.set_ylabel("Price")
    ax.set_title(title or "Stock Price Chart", fontsize=12)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(str(path), dpi=100)
    plt.close(fig)


# ── generate ──────────────────────────────────────────────────────────────────

for difficulty, swing_range in DIFFICULTIES.items():
    for _ in range(N_CHARTS_PER_DIFF):
        # n_segments: 1–5 after pivot
        n_seg = random.randint(1, 5)
        # months after pivot must be >= n_seg
        months_after = max(n_seg, random.randint(n_seg, 7))
        n_months     = PIVOT_IDX + 1 + months_after   # pivot month included
        n_months     = min(n_months, 12)               # cap at Dec
        months_after = n_months - PIVOT_IDX - 1
        n_seg        = min(n_seg, months_after)

        prices, count_up, count_down, overall = build_price_series(
            n_months, PIVOT_IDX, n_seg, swing_range
        )

        img_path = IMG_DIR / f"{global_idx:05d}.png"
        draw_stock_chart(prices, img_path,
                         title=f"Stock Price — {MONTHS[0]}–{MONTHS[n_months-1]}")

        base = {
            "image_path":  str(img_path),
            "difficulty":  difficulty,
            "n_segments":  n_seg,
            "count_up":    count_up,
            "count_down":  count_down,
            "overall":     overall,
            "pivot_month": PIVOT_MONTH,
            "n_months":    n_months,
        }

        for qtype in ("count_up", "count_down", "overall"):
            if qtype == "count_up":
                q  = f"Since {PIVOT_MONTH}, how many upward trends are there in the chart? Answer with a single number."
                gt = str(count_up)
            elif qtype == "count_down":
                q  = f"Since {PIVOT_MONTH}, how many downward trends are there in the chart? Answer with a single number."
                gt = str(count_down)
            else:
                q  = f"What is the overall price trend since {PIVOT_MONTH}? Answer with one word: upward, downward, or sideways."
                gt = overall

            metadata.append({**base, "question_type": qtype,
                              "question": q, "answer": gt})

        global_idx += 1


meta_path = OUT_DIR / "metadata.json"
with open(meta_path, "w") as f:
    json.dump(metadata, f, indent=2)

print(f"Total records : {len(metadata)}")
print(f"Charts        : {global_idx}")
print(f"Images        : {len(list(IMG_DIR.glob('*.png')))} PNGs")
print()
from collections import defaultdict, Counter
by_diff = defaultdict(list)
for r in metadata:
    by_diff[r["difficulty"]].append(r)

for diff, recs in sorted(by_diff.items()):
    qtypes = Counter(r["question_type"] for r in recs)
    segs   = [r["n_segments"] for r in recs if r["question_type"] == "count_up"]
    print(f"{diff:<8}  N={len(recs)}  "
          f"avg_seg={sum(segs)/len(segs):.1f}  "
          f"q_types={dict(qtypes)}")
