"""Turn a reviewed autolabel folder into a training set (only frames a person accepted).

    python training/apply_review.py private/labels/s1 ~/Downloads/review.json --out private/real-train-s1

`review.json` comes from tools/box_review.html. Frames not marked reviewed are left out, so a
half-finished review can never leak machine labels into training. The output folder has the
images/ and labels/ layout that colab_train.py --extra-train reads.
"""

import argparse
import json
import shutil
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("autolabel_dir", type=Path)
    ap.add_argument("review", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    review = json.loads(args.review.read_text())
    (args.out / "images").mkdir(parents=True, exist_ok=True)
    (args.out / "labels").mkdir(parents=True, exist_ok=True)
    kept = boxes = 0
    for name, frame in review["frames"].items():
        if not frame["reviewed"]:
            continue
        image = args.autolabel_dir / "images" / f"{name}.jpg"
        if not image.is_file():
            raise SystemExit(f"{image} missing: review.json does not belong to this folder")
        shutil.copy(image, args.out / "images" / image.name)
        lines = []
        for c, cx, cy, w, h in frame["boxes"]:
            if c not in (0, 1) or not (0 < w <= 1 and 0 < h <= 1):
                raise SystemExit(f"{name}: invalid box {[c, cx, cy, w, h]}")
            lines.append(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n")
        (args.out / "labels" / f"{name}.txt").write_text("".join(lines))
        kept += 1
        boxes += len(lines)
    info = {
        "source": str(args.autolabel_dir),
        "review": str(args.review),
        "teacher": review.get("teacher"),
        "frames_reviewed": kept,
        "frames_skipped": len(review["frames"]) - kept,
        "boxes": boxes,
        "status": "machine labels reviewed by a person in tools/box_review.html",
    }
    (args.out / "review_info.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
