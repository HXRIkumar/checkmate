"""Turn machine labels of the station camera into a reviewed train/validation set.

    .venv/bin/python training/audit_labels.py private/labels/s1 --cutouts private/cutouts/s1 \
        --regions private/dev/s1-empty/plan.json --val-clips s1-clean-2 s1-two-at-once s1-hover \
        --reject private/labels/s1-rejected.json --out private/real-s1

Rules, applied to the teacher's boxes (training/autolabel.py):
  * a "package" box that matches a tray or the scan pad (IoU > 0.3), or is larger than any
    product can be (> 6% of the frame), is the container read as "box": dropped;
  * a package the student found with confidence >= 0.5 that the teacher missed (IoU < 0.3 with
    every teacher box) and that passes the same tests is adopted, and its frame is marked;
  * frames listed in --reject (found wrong during the visual review) are left out.
Frames are split by clip: --val-clips go to validation only and their cutouts are never used
for composites. Review sheets put marked frames first. cutouts.json links every kept box to
its SAM 2 cutout (file name <frame>_<k>_<cls>.png, k = line in the teacher's label file).
"""

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

COLORS = {0: (0, 220, 0), 1: (0, 0, 255)}


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def area(b):
    return (b[2] - b[0]) * (b[3] - b[1])


def inside(a, b):
    """Fraction of box a that lies inside box b."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / area(a) if area(a) > 0 else 0.0


def container(box, regions):
    return area(box) > 0.06 or any(iou(box, r) > 0.3 for r in regions)


def sheet(images, cols=4):
    th, tw = images[0].shape[:2]
    rows = -(-len(images) // cols)
    out = np.full((rows * (th + 4), cols * (tw + 4), 3), 40, np.uint8)
    for i, im in enumerate(images):
        y, x = (i // cols) * (th + 4), (i % cols) * (tw + 4)
        out[y : y + th, x : x + tw] = im
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("labels", type=Path)
    ap.add_argument("--cutouts", type=Path, required=True)
    ap.add_argument("--regions", type=Path, required=True, help="a plan.json of this session")
    ap.add_argument("--val-clips", nargs="+", default=[])
    ap.add_argument("--reject", type=Path)
    ap.add_argument("--extra", type=Path, help="extra teacher boxes (training/prompt_boxes.py)")
    ap.add_argument("--extra-score", type=float, default=0.35)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    extra = json.loads(args.extra.read_text()) if args.extra else {}
    meta = json.loads((args.labels / "autolabel.json").read_text())
    plan = json.loads(args.regions.read_text())
    regions = [*plan["zones"].values(), plan["pad"]]
    rejected = set(json.loads(args.reject.read_text())) if args.reject else set()
    for split in ("train", "val"):
        for kind in ("images", "labels"):
            (args.out / split / kind).mkdir(parents=True, exist_ok=True)
    (args.out / "sheets").mkdir(exist_ok=True)
    log, kept_boxes, review = [], {}, []
    for frame in meta["frames"]:
        name = frame["name"]
        clip = name.rsplit("_", 1)[0]
        if name in rejected:
            log.append({"frame": name, "rejected": True})
            continue
        boxes, dropped, adopted = [], [], []
        for k, (cls, score, *box) in enumerate(frame["teacher"]):
            if cls == 0 and container(box, regions):
                dropped.append({"k": k, "box": box, "score": score})
                continue
            boxes.append((k, cls, box))
        # Largest first, and nothing mostly inside a kept box: the student sometimes boxes a
        # product and, separately, a part of it (the photo card on the sticky-note pack).
        candidates = [(s, 0.5) for s in frame["suggestions"]]
        candidates += [(s, args.extra_score) for s in extra.get(name, [])]
        for (cls, score, *box), threshold in sorted(candidates, key=lambda c: -area(c[0][2:])):
            missed = all(iou(box, b) < 0.3 and inside(box, b) < 0.6 for _, _, b in boxes)
            if cls == 0 and score >= threshold and not container(box, regions) and missed:
                boxes.append((None, 0, box))
                adopted.append({"box": box, "score": score})
        split = "val" if clip in args.val_clips else "train"
        shutil.copy(
            args.labels / "images" / f"{name}.jpg", args.out / split / "images" / f"{name}.jpg"
        )
        (args.out / split / "labels" / f"{name}.txt").write_text(
            "".join(
                f"{c} {(b[0] + b[2]) / 2:.6f} {(b[1] + b[3]) / 2:.6f} {b[2] - b[0]:.6f} {b[3] - b[1]:.6f}\n"
                for _, c, b in boxes
            )
        )
        kept_boxes[name] = {k: (c, b) for k, c, b in boxes if k is not None}
        log.append({"frame": name, "split": split, "dropped": dropped, "adopted": adopted})
        review.append(
            (len(adopted) * 2 + frame["teacher_only"] + frame["student_only"], name, boxes, split)
        )
    cutouts = []
    index_path = args.cutouts / "index.json"
    index = json.loads(index_path.read_text()) if index_path.is_file() else []
    for c in index:
        k = int(c["file"].rsplit("_", 2)[1])
        frame = c["frame"]
        if frame in kept_boxes and k in kept_boxes[frame]:
            cls, box = kept_boxes[frame][k]
            split = "val" if frame.rsplit("_", 1)[0] in args.val_clips else "train"
            cutouts.append({**c, "label": box, "split": split})
    (args.out / "cutouts.json").write_text(json.dumps(cutouts, indent=1))
    review.sort(key=lambda r: -r[0])
    tiles = []
    for _, name, boxes, split in review:
        img = cv2.imread(str(args.out / split / "images" / f"{name}.jpg"))
        img = cv2.resize(img, (480, 270), interpolation=cv2.INTER_AREA)
        for k, c, b in boxes:
            p0, p1 = (int(b[0] * 480), int(b[1] * 270)), (int(b[2] * 480), int(b[3] * 270))
            cv2.rectangle(img, p0, p1, COLORS[c] if k is not None else (255, 0, 255), 2)
        cv2.rectangle(img, (0, 0), (210, 18), (0, 0, 0), -1)
        cv2.putText(img, name, (3, 13), 0, 0.42, (255, 255, 255), 1)
        tiles.append(img)
    for n in range(0, len(tiles), 12):
        cv2.imwrite(
            str(args.out / "sheets" / f"review-{n // 12:03d}.jpg"), sheet(tiles[n : n + 12])
        )
    summary = {
        "frames": {s: sum(1 for r in log if r.get("split") == s) for s in ("train", "val")},
        "rejected": len(rejected),
        "dropped_container_boxes": sum(len(r.get("dropped", [])) for r in log),
        "adopted_student_boxes": sum(len(r.get("adopted", [])) for r in log),
        "cutouts": {s: sum(c["split"] == s for c in cutouts) for s in ("train", "val")},
        "val_clips": args.val_clips,
    }
    (args.out / "audit.json").write_text(json.dumps({"summary": summary, "frames": log}, indent=1))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
