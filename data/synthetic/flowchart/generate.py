"""
Generate synthetic flowchart understanding dataset — v3.

Three explicit difficulty tiers based on graph structural complexity
(node count, edge density, skip/crossing edges). Same 7 question types
appear in every tier so performance differences reflect visual complexity only.

Difficulty tiers:
  simple  — 4–6  nodes, 3–4 layers, no skip edges,   max 2 outgoing edges
  medium  — 6–9  nodes, 4–5 layers, ~25% skip edges, max 2 outgoing edges
  hard    — 9–14 nodes, 5–6 layers, ~60% skip edges, max 3 outgoing edges

Question types (7):
  direct_connect   : "Does 'A' have a direct arrow to 'B'?"
  successor        : "What is the immediate next step after 'A'?"   (out-degree == 1)
  path_exists      : "Is there a path from 'A' to 'B'?"
  count_successors : "How many direct arrows leave 'A'?"
  predecessor      : "Which step has a direct arrow into 'A'?"      (in-degree == 1)
  path_length      : "What is the min number of steps from 'A' to 'B'?"  (≥ 2 hops)
  multiple_paths   : "Is there more than one distinct path from 'A' to 'B'?"

~420 samples total (~140 per tier), 20% test → ~84 test (~28 per tier).
"""

import json
import math
import random
from collections import deque
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

random.seed(42)

OUT_DIR = Path(__file__).parent
IMG_DIR = OUT_DIR / "images"
IMG_DIR.mkdir(parents=True, exist_ok=True)

W, H      = 920, 560
BG        = "#ffffff"
NODE_W    = 126
NODE_H    = 42
FONT_SIZE = 13

# ── Difficulty configurations ──────────────────────────────────────────────────

DIFF_CONFIGS = {
    "simple": dict(
        n_layers=(3, 4),
        mid_per_layer=(1, 2),   # nodes in each middle layer
        max_out=2,              # max outgoing edges per node
        skip_prob=0.0,          # probability of a skip edge per layer gap
    ),
    "medium": dict(
        n_layers=(4, 5),
        mid_per_layer=(1, 2),
        max_out=2,
        skip_prob=0.25,
    ),
    "hard": dict(
        n_layers=(5, 6),
        mid_per_layer=(2, 3),
        max_out=3,
        skip_prob=0.60,
    ),
}

TARGET_PER_DIFF = 140   # samples per difficulty tier
Q_TYPES = [
    "direct_connect", "successor", "path_exists",
    "count_successors", "predecessor", "path_length", "multiple_paths",
]

# ── Label pools ────────────────────────────────────────────────────────────────

START_LABELS = ["Start", "Begin", "Receive Request", "Submit Form", "Login", "Initiate"]
END_LABELS   = ["End", "Done", "Complete", "Archive", "Finalize", "Output"]
MID_LABELS   = [
    "Validate", "Process", "Review", "Notify", "Update",
    "Check",    "Analyze", "Verify", "Schedule", "Assign",
    "Calculate","Generate","Send Email","Log Entry","Store",
    "Filter",   "Transform","Authenticate","Fetch Data","Parse",
    "Approve",  "Reject",  "Merge",  "Split",   "Evaluate",
    "Export",   "Import",  "Retry",  "Cache",   "Compress",
    "Encrypt",  "Decrypt", "Index",  "Query",   "Format",
    "Load",     "Normalize","Aggregate","Dispatch","Monitor",
    "Publish",  "Rollback","Snapshot","Dequeue", "Enqueue",
]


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


# ── Graph construction ─────────────────────────────────────────────────────────

def make_layered_dag(difficulty: str):
    cfg = DIFF_CONFIGS[difficulty]
    n_layers_min, n_layers_max = cfg["n_layers"]
    mid_min,      mid_max      = cfg["mid_per_layer"]
    max_out  = cfg["max_out"]
    skip_prob = cfg["skip_prob"]

    n_layers  = random.randint(n_layers_min, n_layers_max)
    per_layer = [1]
    for _ in range(n_layers - 2):
        per_layer.append(random.randint(mid_min, mid_max))
    per_layer.append(1)

    # Assign sequential node IDs
    layer_nodes = []
    node_id = 0
    for cnt in per_layer:
        layer_nodes.append(list(range(node_id, node_id + cnt)))
        node_id += cnt
    n_total = node_id
    adj = {i: [] for i in range(n_total)}

    # Inter-layer edges
    for li in range(len(layer_nodes) - 1):
        src_layer = layer_nodes[li]
        dst_layer = layer_nodes[li + 1]
        for src in src_layer:
            n_out = random.randint(1, min(max_out, len(dst_layer)))
            for dst in random.sample(dst_layer, n_out):
                if dst not in adj[src]:
                    adj[src].append(dst)
        # Guarantee every dst has ≥1 incoming
        for dst in dst_layer:
            if not any(dst in adj[s] for s in src_layer):
                src = random.choice(src_layer)
                if dst not in adj[src]:
                    adj[src].append(dst)

    # Skip edges (i → i+2)
    for li in range(len(layer_nodes) - 2):
        if random.random() < skip_prob:
            src = random.choice(layer_nodes[li])
            dst = random.choice(layer_nodes[li + 2])
            if dst not in adj[src]:
                adj[src].append(dst)

    # Unique labels
    n_mid = n_total - 2
    pool  = list(MID_LABELS)
    random.shuffle(pool)
    mid_labels = pool[:n_mid]
    labels = [random.choice(START_LABELS)] + mid_labels + [random.choice(END_LABELS)]
    seen = set()
    for i, lbl in enumerate(labels):
        candidate, suffix = lbl, 1
        while candidate in seen:
            suffix += 1
            candidate = f"{lbl}{suffix}"
        labels[i] = candidate
        seen.add(candidate)

    return adj, layer_nodes, labels, n_total


# ── Graph algorithms ───────────────────────────────────────────────────────────

def reachable(adj, src, dst):
    visited, q = set(), [src]
    while q:
        node = q.pop()
        if node == dst:
            return True
        if node in visited:
            continue
        visited.add(node)
        q.extend(adj.get(node, []))
    return False


def bfs_shortest(adj, src, dst):
    q = deque([(src, 0)])
    visited = {src}
    while q:
        node, dist = q.popleft()
        if node == dst:
            return dist
        for nxt in adj.get(node, []):
            if nxt not in visited:
                visited.add(nxt)
                q.append((nxt, dist + 1))
    return None


def count_paths(adj, src, dst, memo=None):
    if memo is None:
        memo = {}
    if src == dst:
        return 1
    if src in memo:
        return memo[src]
    total = sum(count_paths(adj, nxt, dst, memo) for nxt in adj.get(src, []))
    memo[src] = total
    return total


def predecessors_of(adj, node, n_total):
    return [s for s in range(n_total) if node in adj.get(s, [])]


# ── Layout ─────────────────────────────────────────────────────────────────────

def layout_layered(layer_nodes):
    n_layers   = len(layer_nodes)
    margin_x   = 90
    margin_y   = 70
    col_spacing = (W - 2 * margin_x) / max(n_layers - 1, 1)
    positions  = {}
    for li, layer in enumerate(layer_nodes):
        x = int(margin_x + li * col_spacing)
        n = len(layer)
        for ri, nid in enumerate(layer):
            y = int(margin_y + (ri + 0.5) * (H - 2 * margin_y) / n)
            positions[nid] = (x, y)
    return positions


# ── Drawing ────────────────────────────────────────────────────────────────────

def _arrowhead(draw, x, y, angle, color="#333333"):
    length, half_a = 11, math.radians(25)
    for sign in (+1, -1):
        ax = x - length * math.cos(angle - sign * half_a)
        ay = y - length * math.sin(angle - sign * half_a)
        draw.line([(x, y), (int(ax), int(ay))], fill=color, width=2)


def draw_straight_arrow(draw, x1, y1, x2, y2, color="#333333"):
    draw.line([(x1, y1), (x2, y2)], fill=color, width=2)
    _arrowhead(draw, x2, y2, math.atan2(y2 - y1, x2 - x1), color)


def draw_curved_arrow(draw, x1, y1, x2, y2, ctrl_dy, color="#333333"):
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2 + ctrl_dy
    pts = []
    for k in range(31):
        t  = k / 30
        bx = (1 - t) ** 2 * x1 + 2 * (1 - t) * t * cx + t ** 2 * x2
        by = (1 - t) ** 2 * y1 + 2 * (1 - t) * t * cy + t ** 2 * y2
        pts.append((int(bx), int(by)))
    for i in range(len(pts) - 1):
        draw.line([pts[i], pts[i + 1]], fill=color, width=2)
    _arrowhead(draw, pts[-1][0], pts[-1][1],
               math.atan2(pts[-1][1] - pts[-2][1], pts[-1][0] - pts[-2][0]), color)


def node_border(cx, cy, angle_deg):
    if   -45 <= angle_deg <  45:  return cx + NODE_W // 2, cy
    elif  45 <= angle_deg < 135:  return cx, cy + NODE_H // 2
    elif angle_deg >= 135 or angle_deg < -135: return cx - NODE_W // 2, cy
    else:                          return cx, cy - NODE_H // 2


def edge_ports(src_pos, dst_pos):
    sx, sy = src_pos
    dx, dy = dst_pos
    deg = math.degrees(math.atan2(dy - sy, dx - sx))
    return (*node_border(sx, sy, deg),
            *node_border(dx, dy, (deg + 180) % 360 - 180))


def draw_flowchart(adj, layer_nodes, labels, positions):
    node_to_layer = {nid: li for li, layer in enumerate(layer_nodes) for nid in layer}
    n   = len(labels)
    img  = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)
    font = get_font(FONT_SIZE)

    # Edges first
    for src, dsts in adj.items():
        for dst in sorted(dsts):
            x1, y1, x2, y2 = edge_ports(positions[src], positions[dst])
            if node_to_layer[dst] - node_to_layer[src] >= 2:
                ctrl = -70 if positions[src][1] > H // 2 else 70
                draw_curved_arrow(draw, x1, y1, x2, y2, ctrl_dy=ctrl)
            else:
                draw_straight_arrow(draw, x1, y1, x2, y2)

    # Nodes
    for nid in range(n):
        label  = labels[nid]
        cx, cy = positions[nid]
        x0, y0 = cx - NODE_W // 2, cy - NODE_H // 2
        x1, y1 = cx + NODE_W // 2, cy + NODE_H // 2
        fill = "#e8f0fe" if nid == 0 else ("#fce8e6" if nid == n - 1 else "#ffffff")
        try:
            draw.rounded_rectangle([x0, y0, x1, y1], radius=6,
                                   fill=fill, outline="#4285f4", width=2)
        except AttributeError:
            draw.rectangle([x0, y0, x1, y1], fill=fill, outline="#4285f4", width=2)
        bbox = draw.textbbox((0, 0), label, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text((cx - tw // 2, cy - th // 2), label, fill="#111111", font=font)

    return img


# ── Question factories ─────────────────────────────────────────────────────────

def q_direct_connect(adj, labels, n_total):
    src = random.randint(0, n_total - 2)
    if random.random() < 0.5 and adj[src]:
        dst, answer = random.choice(adj[src]), "yes"
    else:
        non = [j for j in range(n_total) if j != src and j not in adj[src]]
        if not non:
            return None
        dst, answer = random.choice(non), "no"
    return dict(q_type="direct_connect",
                question=f"Does '{labels[src]}' have a direct arrow to '{labels[dst]}'?",
                answer=answer)


def q_successor(adj, labels, n_total):
    single = [i for i in range(n_total) if len(adj[i]) == 1]
    if not single:
        return None
    src = random.choice(single)
    return dict(q_type="successor",
                question=f"What is the immediate next step after '{labels[src]}'?",
                answer=labels[adj[src][0]])


def q_path_exists(adj, labels, n_total):
    for _ in range(30):
        src = random.randint(0, n_total - 2)
        dst = random.randint(src + 1, n_total - 1)
        if dst not in adj[src]:
            return dict(q_type="path_exists",
                        question=(f"Is there a path (possibly through intermediate steps) "
                                  f"from '{labels[src]}' to '{labels[dst]}'?"),
                        answer="yes" if reachable(adj, src, dst) else "no")
    return None


def q_count_successors(adj, labels, n_total):
    cands = [i for i in range(n_total) if adj[i]]
    if not cands:
        return None
    src = random.choice(cands)
    return dict(q_type="count_successors",
                question=f"How many direct arrows leave '{labels[src]}'?",
                answer=str(len(adj[src])))


def q_predecessor(adj, labels, n_total):
    single_in = [(dst, predecessors_of(adj, dst, n_total))
                 for dst in range(1, n_total)]
    single_in = [(dst, preds[0]) for dst, preds in single_in if len(preds) == 1]
    if not single_in:
        return None
    dst, pred = random.choice(single_in)
    return dict(q_type="predecessor",
                question=f"Which step has a direct arrow into '{labels[dst]}'?",
                answer=labels[pred])


def q_path_length(adj, labels, n_total):
    for _ in range(40):
        src = random.randint(0, n_total - 2)
        dst = random.randint(src + 1, n_total - 1)
        if dst not in adj[src]:
            length = bfs_shortest(adj, src, dst)
            if length is not None and length >= 2:
                return dict(q_type="path_length",
                            question=(f"What is the minimum number of steps to reach "
                                      f"'{labels[dst]}' from '{labels[src]}'?"),
                            answer=str(length))
    return None


def q_multiple_paths(adj, labels, n_total):
    end = n_total - 1
    for _ in range(30):
        src = random.randint(0, n_total - 2)
        if reachable(adj, src, end):
            n_paths = count_paths(adj, src, end)
            return dict(q_type="multiple_paths",
                        question=(f"Is there more than one distinct path from "
                                  f"'{labels[src]}' to '{labels[end]}'?"),
                        answer="yes" if n_paths > 1 else "no")
    return None


Q_FUNCS = {
    "direct_connect":   q_direct_connect,
    "successor":        q_successor,
    "path_exists":      q_path_exists,
    "count_successors": q_count_successors,
    "predecessor":      q_predecessor,
    "path_length":      q_path_length,
    "multiple_paths":   q_multiple_paths,
}


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    records  = []
    # counters[difficulty][q_type] = count generated so far
    counters = {d: {qt: 0 for qt in Q_TYPES} for d in DIFF_CONFIGS}
    img_idx  = 0
    target_per_qt = TARGET_PER_DIFF // len(Q_TYPES)  # ≈ 20 per q-type per tier

    def still_needed(diff):
        return {qt: target_per_qt - counters[diff][qt]
                for qt in Q_TYPES if counters[diff][qt] < target_per_qt}

    while any(still_needed(d) for d in DIFF_CONFIGS):
        # Pick a difficulty + q-type that still needs samples
        diff_options = [d for d in DIFF_CONFIGS if still_needed(d)]
        if not diff_options:
            break
        diff   = random.choice(diff_options)
        needed = still_needed(diff)
        if not needed:
            continue
        q_type = random.choice(list(needed.keys()))

        adj, layer_nodes, labels, n_total = make_layered_dag(diff)
        positions = layout_layered(layer_nodes)

        q_rec = Q_FUNCS[q_type](adj, labels, n_total)
        if q_rec is None:
            continue

        img   = draw_flowchart(adj, layer_nodes, labels, positions)
        fname = f"{img_idx:05d}.png"
        img.save(IMG_DIR / fname)

        n_edges = sum(len(v) for v in adj.values())
        split   = "test" if sum(
            sum(counters[d].values()) for d in DIFF_CONFIGS
        ) % 5 == 0 else "train"

        records.append({
            "image_path": str(IMG_DIR / fname),
            "question":   q_rec["question"],
            "answer":     q_rec["answer"],
            "q_type":     q_rec["q_type"],
            "difficulty": diff,
            "n_nodes":    n_total,
            "n_edges":    n_edges,
            "split":      split,
            "source":     "synthetic_flowchart_v3",
        })
        counters[diff][q_type] += 1
        img_idx += 1

    random.shuffle(records)

    meta_path = OUT_DIR / "metadata.json"
    with open(meta_path, "w") as f:
        json.dump(records, f, indent=2)

    from collections import Counter
    print(f"Generated {len(records)} samples  ({img_idx} images)")
    for diff in DIFF_CONFIGS:
        recs = [r for r in records if r["difficulty"] == diff]
        avg_nodes = sum(r["n_nodes"] for r in recs) / len(recs)
        avg_edges = sum(r["n_edges"] for r in recs) / len(recs)
        print(f"  {diff:<8}: {len(recs):>4} samples  "
              f"avg {avg_nodes:.1f} nodes  avg {avg_edges:.1f} edges  "
              f"q-types: {dict(Counter(r['q_type'] for r in recs))}")
    test = [r for r in records if r["split"] == "test"]
    print(f"Test: {len(test)}  "
          f"by diff: {dict(Counter(r['difficulty'] for r in test))}")


if __name__ == "__main__":
    main()
