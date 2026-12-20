"""Extra teacher boxes for a product the generic prompts miss (the sticky-note pack).

    python training/prompt_boxes.py /content/labels-s1/images --prompts "sticky notes" \
        --device cuda --out /content/extra-sticky.json

Grounding DINO with only the given package prompts (plus "hand", ignored). Writes
{frame: [[0, score, x0, y0, x1, y1], ...]}; training/audit_labels.py --extra adopts a box only
where no kept box already covers that object, with the same container tests as every label.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
import teachers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", type=Path)
    ap.add_argument("--prompts", nargs="+", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--min-score", type=float, default=0.25)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    teachers.PACKAGE_PROMPTS = tuple(args.prompts)
    teacher = teachers.GroundingDino(args.device, args.min_score)
    out = {}
    paths = sorted(args.images.glob("*.jpg"))
    for n, path in enumerate(paths):
        dets = teacher([cv2.imread(str(path))])[0]
        out[path.stem] = [[c, round(s, 4), *map(float, b)] for c, s, b in dets if c == 0]
        if n % 100 == 0:
            print(n, len(paths), flush=True)
    args.out.write_text(json.dumps(out))
    print(sum(len(v) for v in out.values()), "boxes on", len(out), "frames")


if __name__ == "__main__":
    main()
