"""Fill gaps in machine labels: a product resting in one place is labelled in every frame.

    .venv/bin/python training/complete_labels.py private/real-s1p --catalog private/sku/refs \
        --out private/real-s1c

The teacher sometimes misses a product in some frames of a clip (the sticky-note pack next to
the biscuit was missed for half a minute), and a detector trained on those frames learns to
ignore it there. Labelled boxes are first identified with the product catalogue (DINOv2, one
photo per product). For every frame and product not identified there, the box the product had
in the nearest earlier and later frame of the same clip is tried: it is added only if that
region still shows the same product (catalogue probability >= --min-prob, cosine to the
labelled crop >= --min-same), no hand covers it, and no label is there already. Input and
output use the audit layout (train/ and val/ with images/ and labels/).
"""

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from checkmate.appearance import Catalog, Embedder

ROOT = Path(__file__).resolve().parent.parent


def read(path):
    rows = []
    for line in path.read_text().splitlines():
        c, cx, cy, w, h = line.split()
        cx, cy, w, h = map(float, (cx, cy, w, h))
        rows.append([int(c), cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
    return rows


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def cover(hand, box):
    ix = max(0.0, min(hand[2], box[2]) - max(hand[0], box[0]))
    iy = max(0.0, min(hand[3], box[3]) - max(hand[1], box[1]))
    return ix * iy / max(1e-9, (box[2] - box[0]) * (box[3] - box[1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("--catalog", type=Path, required=True)
    ap.add_argument("--min-prob", type=float, default=0.9)
    ap.add_argument("--min-same", type=float, default=0.85)
    ap.add_argument("--max-hand", type=float, default=0.1)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    catalog = Catalog(Embedder(ROOT / "models/dinov2-small.onnx"), args.catalog)
    added = Counter()
    frames_total = 0
    for split in ("train", "val"):
        for kind in ("images", "labels"):
            (args.out / split / kind).mkdir(parents=True, exist_ok=True)
        clips = defaultdict(list)
        for image in sorted((args.data / split / "images").glob("*.jpg")):
            clip, ms = image.stem.rsplit("_", 1)
            clips[clip].append((int(ms), image))
        for _clip, items in sorted(clips.items()):
            items.sort()
            frames = []
            for _, image in items:
                frames_total += 1
                target = args.out / split / "images" / image.name
                if not target.exists():
                    os.link(image, target)
                rows = read(args.data / split / "labels" / f"{image.stem}.txt")
                picture = cv2.imread(str(image))
                known = {}
                for c, *box in rows:
                    if c != 0:
                        continue
                    vector = catalog.embedder(picture, box)
                    if vector is None:
                        continue
                    p = np.exp(20 * (catalog.prototypes @ vector))
                    p /= p.sum()
                    k = int(np.argmax(p))
                    if p[k] >= args.min_prob and k not in known:
                        known[k] = (box, vector)
                frames.append((image, rows, known))
            for i, (image, rows, known) in enumerate(frames):
                hands = [r[1:] for r in rows if r[0] == 1]
                picture = None
                for k in range(len(catalog.names)):
                    if k in known:
                        continue
                    sources = [
                        next(
                            (frames[j][2][k] for j in range(i - 1, -1, -1) if k in frames[j][2]),
                            None,
                        ),
                        next(
                            (
                                frames[j][2][k]
                                for j in range(i + 1, len(frames))
                                if k in frames[j][2]
                            ),
                            None,
                        ),
                    ]
                    for source in sources:
                        if source is None:
                            continue
                        box, vector = source
                        if any(iou(box, r[1:]) >= 0.3 for r in rows if r[0] == 0):
                            continue
                        if any(cover(h, box) > args.max_hand for h in hands):
                            continue
                        if picture is None:
                            picture = cv2.imread(str(image))
                        v = catalog.embedder(picture, box)
                        if v is None or float(v @ vector) < args.min_same:
                            continue
                        p = np.exp(20 * (catalog.prototypes @ v))
                        p /= p.sum()
                        if p[k] >= args.min_prob and int(np.argmax(p)) == k:
                            rows.append([0, *box])
                            added[(split, catalog.names[k])] += 1
                            break
                (args.out / split / "labels" / f"{image.stem}.txt").write_text(
                    "".join(
                        f"{c} {(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} {x1 - x0:.6f} {y1 - y0:.6f}\n"
                        for c, x0, y0, x1, y1 in rows
                    )
                )
    stats = {
        "frames": frames_total,
        "added": {f"{s} {n}": c for (s, n), c in sorted(added.items())},
    }
    (args.out / "complete.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
