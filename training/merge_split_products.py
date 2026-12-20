"""Make each two-part product one box in the training labels, using its reference photo.

    .venv/bin/python training/merge_split_products.py private/real-s1 --out private/real-s1p \
        --reference private/sku/refs/P2.png --split 0.31

The sticky-note pack (P2) is a dark photo card above bright notes. Some labelled frames box the
whole pack, others only one part, so a detector trained on them outputs two packets for one
product. --split is where the parts meet in the upright reference photo (card = top 31%). For
every package box that looks like the card or the notes (DINOv2 cosine to that half of the
photo, higher than to the whole), the strip of matching size on each side is compared with the
OTHER half; the best side wins if it clearly matches, and the box becomes part + strip. Other
boxes mostly inside the result (the separately boxed other half) are dropped. Boxes that
already look like the whole pack, and all other products, stay untouched. Input and output use
the audit layout (train/ and val/ with images/ and labels/).
"""

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from checkmate.appearance import Embedder

ROOT = Path(__file__).resolve().parent.parent


def read(path):
    rows = []
    for line in path.read_text().splitlines():
        c, cx, cy, w, h = line.split()
        cx, cy, w, h = map(float, (cx, cy, w, h))
        rows.append([int(c), cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
    return rows


def write(path, rows):
    path.write_text(
        "".join(
            f"{c} {(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} {x1 - x0:.6f} {y1 - y0:.6f}\n"
            for c, x0, y0, x1, y1 in rows
        )
    )


def inside(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max(1e-9, (a[2] - a[0]) * (a[3] - a[1]))


def strips(b, ratio):
    """Regions next to `b` on each side, `ratio` times its extent in that direction (each axis is
    normalized by itself, so a ratio along one axis needs no aspect correction)."""
    x0, y0, x1, y1 = b
    h = y1 - y0
    yield "top", [x0, y0 - ratio * h, x1, y0]
    yield "bottom", [x0, y1, x1, y1 + ratio * h]
    w = x1 - x0
    yield "left", [x0 - ratio * w, y0, x0, y1]
    yield "right", [x1, y0, x1 + ratio * w, y1]


def clip(b):
    return [max(0.0, b[0]), max(0.0, b[1]), min(1.0, b[2]), min(1.0, b[3])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--split", type=float, default=0.31)
    ap.add_argument("--min-part", type=float, default=0.5, help="cosine of a box to a half")
    ap.add_argument("--min-strip", type=float, default=0.45, help="cosine of the strip")
    ap.add_argument("--margin", type=float, default=0.05)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    embed = Embedder(ROOT / "models/dinov2-small.onnx")
    photo = cv2.cvtColor(np.asarray(Image.open(args.reference).convert("RGB")), cv2.COLOR_RGB2BGR)
    card = embed(photo, (0.0, 0.0, 1.0, args.split))
    notes = embed(photo, (0.0, args.split, 1.0, 1.0))
    whole = embed(photo, (0.0, 0.0, 1.0, 1.0))
    ratio = {"card": (1 - args.split) / args.split, "notes": args.split / (1 - args.split)}
    other = {"card": notes, "notes": card}
    stats = {"frames": 0, "completed": 0, "dropped_parts": 0, "whole": 0, "unclear": 0}
    for split in ("train", "val"):
        for kind in ("images", "labels"):
            (args.out / split / kind).mkdir(parents=True, exist_ok=True)
        for image in sorted((args.data / split / "images").glob("*.jpg")):
            stats["frames"] += 1
            target = args.out / split / "images" / image.name
            if not target.exists():
                os.link(image, target)
            rows = read(args.data / split / "labels" / f"{image.stem}.txt")
            frame = cv2.imread(str(image))
            done = []
            for i, (c, *box) in enumerate(rows):
                if c != 0:
                    continue
                v = embed(frame, box)
                if v is None:
                    continue
                sims = {
                    "card": float(v @ card),
                    "notes": float(v @ notes),
                    "whole": float(v @ whole),
                }
                part = max(sims, key=sims.get)
                if sims[part] < args.min_part:
                    continue
                if part == "whole":
                    stats["whole"] += 1
                    continue
                scores = []
                for side, region in strips(box, ratio[part]):
                    clipped = clip(region)
                    if inside(region, clipped) < 0.5:
                        continue  # mostly outside the picture
                    s = embed(frame, clipped)
                    if s is not None:
                        scores.append((float(s @ other[part]), side, clipped))
                scores.sort(reverse=True)
                good = scores and scores[0][0] >= args.min_strip
                if not good or (len(scores) > 1 and scores[0][0] < scores[1][0] + args.margin):
                    stats["unclear"] += 1
                    continue
                r = scores[0][2]
                # The other part was often boxed separately: its own box is tighter than the strip.
                parts = [
                    b
                    for j, (cj, *b) in enumerate(rows)
                    if j != i and cj == 0 and inside(b, r) >= 0.4
                ]
                if parts:
                    r = max(parts, key=lambda b: inside(b, r))
                u = [min(box[0], r[0]), min(box[1], r[1]), max(box[2], r[2]), max(box[3], r[3])]
                done.append((i, u))
                stats["completed"] += 1
            for i, u in done:
                rows[i][1:] = u
            drop = set()
            for i, u in done:
                if i in drop:
                    continue
                for j, (c, *b) in enumerate(rows):
                    if j != i and c == 0 and j not in drop and inside(b, u) >= 0.6:
                        drop.add(j)
                        stats["dropped_parts"] += 1
            rows = [r for k, r in enumerate(rows) if k not in drop]
            write(args.out / split / "labels" / f"{image.stem}.txt", rows)
    config = {k: str(v) for k, v in vars(args).items()}
    (args.out / "merge.json").write_text(json.dumps({**config, **stats}, indent=2))
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
