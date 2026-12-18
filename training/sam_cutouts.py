"""Cut labelled objects out of real frames with SAM 2 (box prompts), for copy-paste composites.

    python training/sam_cutouts.py private/labels/s1 --out private/cutouts/s1 --device cuda

LABEL_DIR is an autolabel folder (images/*.jpg + labels/*.txt, YOLO format). For every box SAM 2
segments the object inside it; the cutout is an RGBA PNG cropped to the box, listed in
index.json with its frame, class, box and how much of the box the mask fills. The composites
(training/real_composites.py) paste these onto other real frames from the same camera.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def read_labels(path, w, h):
    boxes = []
    for line in path.read_text().splitlines():
        cls, cx, cy, bw, bh = line.split()
        cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
        boxes.append((int(cls), [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]))
    return boxes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("labels", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="sam2.1_b.pt")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    from ultralytics import SAM

    model = SAM(args.model)
    args.out.mkdir(parents=True, exist_ok=True)
    index = []
    images = sorted((args.labels / "images").glob("*.jpg"))
    for n, image_path in enumerate(images):
        image = cv2.imread(str(image_path))
        h, w = image.shape[:2]
        boxes = read_labels(args.labels / "labels" / f"{image_path.stem}.txt", w, h)
        if not boxes:
            continue
        result = model(image, bboxes=[b for _, b in boxes], device=args.device, verbose=False)[0]
        masks = result.masks.data.cpu().numpy().astype(bool)
        for k, ((cls, box), mask) in enumerate(zip(boxes, masks, strict=True)):
            x0, y0 = max(0, int(box[0]) - 3), max(0, int(box[1]) - 3)
            x1, y1 = min(w, int(np.ceil(box[2])) + 3), min(h, int(np.ceil(box[3])) + 3)
            part = mask[y0:y1, x0:x1]
            fill = float(part.mean()) if part.size else 0.0
            name = f"{image_path.stem}_{k}_{cls}.png"
            rgba = np.dstack([image[y0:y1, x0:x1], (part * 255).astype(np.uint8)])
            cv2.imwrite(str(args.out / name), rgba)
            index.append(
                {
                    "file": name,
                    "frame": image_path.stem,
                    "cls": cls,
                    "box": [
                        round(v / s, 5) for v, s in zip((x0, y0, x1, y1), (w, h, w, h), strict=True)
                    ],
                    "fill": round(fill, 3),
                    "outside": round(float(mask.sum() - part.sum()) / max(1, mask.sum()), 3),
                }
            )
        if n % 100 == 0:
            print(n, len(images), len(index), flush=True)
    (args.out / "index.json").write_text(json.dumps(index, indent=1))
    print(f"{len(index)} cutouts from {len(images)} frames")


if __name__ == "__main__":
    main()
