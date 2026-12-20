"""Copy-paste composites from the real station camera: new arrangements of real objects.

    python training/real_composites.py private/real-s1/train private/cutouts/s1 \
        --index private/real-s1/cutouts.json --n 2000 --out private/comps/c1

Background = a real frame (with its own labelled objects); 1-5 real product cutouts (SAM 2
masks from other frames of the allowed clips) are pasted at random places, angles and scales,
with a soft contact shadow. The frame's own hands are put back on top, so pasted products sit
under the hands as they would in reality. Labels come from the masks: an object keeps its
label while at least 40% of it stays visible, and its box is the visible extent.
Backgrounds and cutouts come only from the frames in LABELS (the audited training split,
optionally narrowed with --clips), so validation clips stay unseen. Output: images/*.jpg + labels/*.txt (YOLO) + composites.json.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

MIN_VISIBLE = 0.4


def load_cutout(folder, entry):
    rgba = cv2.imread(str(folder / entry["file"]), cv2.IMREAD_UNCHANGED)
    return rgba[:, :, :3], rgba[:, :, 3] > 127


def place_mask(shape, box, mask):
    """A cutout's mask placed back into a full frame at its normalized box."""
    h, w = shape
    full = np.zeros((h, w), bool)
    x0, y0 = round(box[0] * w), round(box[1] * h)
    mh, mw = mask.shape
    full[y0 : y0 + mh, x0 : x0 + mw] = mask[: h - y0, : w - x0]
    return full


def transform(rgb, mask, angle, scale, flip):
    if flip:
        rgb, mask = rgb[:, ::-1], mask[:, ::-1]
    h, w = mask.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(h * sin + w * cos) + 2, int(h * cos + w * sin) + 2
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    rgb = cv2.warpAffine(np.ascontiguousarray(rgb), m, (nw, nh), flags=cv2.INTER_LINEAR)
    alpha = cv2.warpAffine(mask.astype(np.uint8) * 255, m, (nw, nh), flags=cv2.INTER_LINEAR)
    return rgb, alpha


def paste(image, rgb, alpha, cx, cy, rng):
    """Alpha-blend at centre (cx, cy) with a soft shadow; returns the full-frame mask or None."""
    h, w = image.shape[:2]
    ph, pw = alpha.shape
    x0, y0 = int(cx - pw / 2), int(cy - ph / 2)
    if x0 < 0 or y0 < 0 or x0 + pw > w or y0 + ph > h:
        return None
    region = image[y0 : y0 + ph, x0 : x0 + pw].astype(np.float32)
    a = cv2.GaussianBlur(alpha, (3, 3), 0).astype(np.float32)[..., None] / 255
    if rng.random() < 0.7:  # contact shadow: darken a blurred, offset copy of the silhouette
        shift = np.float32([[1, 0, rng.integers(2, 7)], [0, 1, rng.integers(2, 7)]])
        shadow = cv2.warpAffine(alpha, shift, (pw, ph))
        shadow = cv2.GaussianBlur(shadow, (0, 0), 4).astype(np.float32)[..., None] / 255
        region *= 1 - 0.35 * shadow
    gain = rng.uniform(0.85, 1.15)
    region = region * (1 - a) + np.clip(rgb.astype(np.float32) * gain, 0, 255) * a
    image[y0 : y0 + ph, x0 : x0 + pw] = region.astype(np.uint8)
    full = np.zeros((h, w), bool)
    full[y0 : y0 + ph, x0 : x0 + pw] = alpha > 127
    return full


def visible_box(mask):
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    return xs.min() / w, ys.min() / h, (xs.max() + 1) / w, (ys.max() + 1) / h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("labels", type=Path)
    ap.add_argument("cutouts", type=Path)
    ap.add_argument("--index", type=Path, help="audited cutouts.json (default: CUTOUTS/index.json)")
    ap.add_argument("--clips", nargs="+", help="only these clips (default: every frame in LABELS)")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--min-fill", type=float, default=0.25, help="skip masks filling less of the box"
    )
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    clip_of = lambda name: name.rsplit("_", 1)[0]  # noqa: E731 - "<clip>_<ms>"
    index = json.loads((args.index or args.cutouts / "index.json").read_text())
    kept = {p.stem for p in (args.labels / "images").glob("*.jpg")}
    allowed = set(args.clips) if args.clips else {clip_of(f) for f in kept}
    index = [c for c in index if clip_of(c["frame"]) in allowed and c["frame"] in kept]
    by_frame = defaultdict(list)
    for c in index:
        by_frame[c["frame"]].append(c)
    products = [c for c in index if c["cls"] == 0 and c["fill"] >= args.min_fill]
    frames = sorted(f for f in kept if clip_of(f) in allowed)
    (args.out / "images").mkdir(parents=True, exist_ok=True)
    (args.out / "labels").mkdir(parents=True, exist_ok=True)
    report = {
        "backgrounds": len(frames),
        "product_cutouts": len(products),
        "clips": sorted(allowed),
    }
    pasted_total = dropped_total = 0
    for i in range(args.n):
        name = frames[int(rng.integers(len(frames)))]
        image = cv2.imread(str(args.labels / "images" / f"{name}.jpg"))
        h, w = image.shape[:2]
        objects = []  # [cls, full mask, original area, original box or None]
        hands = []
        for c in by_frame.get(name, []):
            rgb, mask = load_cutout(args.cutouts, c)
            full = place_mask((h, w), c["box"], mask)
            if full.sum() < 30:
                continue
            objects.append([c["cls"], full, full.sum(), c.get("label")])
            if c["cls"] == 1:
                hands.append((c, rgb, mask))
        for _ in range(int(rng.integers(1, 6))):
            c = products[int(rng.integers(len(products)))]
            rgb, mask = load_cutout(args.cutouts, c)
            rgb, alpha = transform(
                rgb, mask, rng.uniform(0, 360), rng.uniform(0.8, 1.2), rng.random() < 0.5
            )
            for _ in range(10):
                cx, cy = rng.uniform(0.04 * w, 0.96 * w), rng.uniform(0.04 * h, 0.96 * h)
                full = paste(image, rgb, alpha, cx, cy, rng)
                if full is not None:
                    for obj in objects:
                        obj[1] &= ~full
                    objects.append([0, full, full.sum(), None])
                    pasted_total += 1
                    break
        for c, rgb, mask in hands:  # the frame's own hands go back on top
            x0, y0 = round(c["box"][0] * w), round(c["box"][1] * h)
            mh, mw = mask.shape
            sub = image[y0 : y0 + mh, x0 : x0 + mw]
            m = mask[: sub.shape[0], : sub.shape[1]]
            sub[m] = rgb[: sub.shape[0], : sub.shape[1]][m]
            full = place_mask((h, w), c["box"], mask)
            for obj in objects:
                if obj[0] == 0:
                    obj[1] &= ~full
        lines = []
        for cls, mask, area, box in objects:
            if mask.sum() < MIN_VISIBLE * area or mask.sum() < 30:
                dropped_total += 1
                continue
            # An untouched frame object keeps its reviewed box; a covered one shrinks to what shows.
            x0, y0, x1, y1 = box if box and mask.sum() >= 0.97 * area else visible_box(mask)
            lines.append(
                f"{cls} {(x0 + x1) / 2:.6f} {(y0 + y1) / 2:.6f} {x1 - x0:.6f} {y1 - y0:.6f}"
            )
        if rng.random() < 0.3:  # mild global photometric jitter
            image = cv2.convertScaleAbs(
                image, alpha=rng.uniform(0.85, 1.15), beta=rng.uniform(-12, 12)
            )
        stem = f"comp{args.seed}_{i:05d}"
        cv2.imwrite(str(args.out / "images" / f"{stem}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 90])
        (args.out / "labels" / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    report.update(images=args.n, pasted=pasted_total, labels_dropped_occluded=dropped_total)
    (args.out / "composites.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
