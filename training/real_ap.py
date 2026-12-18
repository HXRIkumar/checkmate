"""Detector accuracy on labelled frames of the real station camera (AP50 per class).

    .venv/bin/python training/real_ap.py models/checkmate-yolo11n-v6.onnx [more models] \
        --data private/real-s1/val --out private/results/real-ap-val.json

DATA holds images/*.jpg and labels/*.txt (YOLO format, 0 = package, 1 = hand). Same AP code
as the teacher benchmark (training/teachers.average_precision): all-point AP at IoU 0.5 and the
best-F1 operating point, plus precision/recall at the runtime threshold 0.5.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from teachers import average_precision

from checkmate.detectors import open_detector


def load(folder):
    data = []
    for image in sorted((Path(folder) / "images").glob("*.jpg")):
        gts = {0: [], 1: []}
        for line in (Path(folder) / "labels" / f"{image.stem}.txt").read_text().splitlines():
            c, cx, cy, w, h = line.split()
            cx, cy, w, h = map(float, (cx, cy, w, h))
            gts[int(c)].append((cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2))
        data.append((image, gts))
    return data


def at_threshold(preds, gts, cls, conf, iou=0.5):
    from checkmate.evaluate import _iou

    tp = n_pred = n_gt = 0
    for p, g in zip(preds, gts, strict=True):
        boxes = [d[2] for d in p if d[0] == cls and d[1] >= conf]
        n_pred, n_gt = n_pred + len(boxes), n_gt + len(g)
        if boxes and g:
            mat = _iou(boxes, g)
            used = set()
            for i in range(len(boxes)):
                j = int(mat[i].argmax())
                if mat[i, j] >= iou and j not in used:
                    used.add(j)
                    tp += 1
    return {"tp": tp, "predicted": n_pred, "labelled": n_gt}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", type=Path, nargs="+")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    data = load(args.data)
    result = {"data": str(args.data), "images": len(data), "models": {}}
    for model in args.models:
        det = open_detector(model, ("CPUExecutionProvider",), (384, 640), 0.05)
        preds = []
        for image, _ in data:
            frame = cv2.imread(str(image))
            preds.append([(d.cls, d.score, d.box) for d in det([frame])[0]])
        row = {}
        for cls, name in ((0, "package"), (1, "hand")):
            gts = [g[cls] for _, g in data]
            row[name] = {
                "ap50": average_precision(preds, gts, cls),
                "at_conf_0.5": at_threshold(preds, gts, cls, 0.5),
            }
        result["models"][model.name] = row
        print(
            model.name,
            " ".join(
                f"{n}: AP50 {row[n]['ap50']['ap50']:.3f} "
                f"(@0.5 {row[n]['at_conf_0.5']['tp']}/{row[n]['at_conf_0.5']['labelled']} found, "
                f"{row[n]['at_conf_0.5']['predicted'] - row[n]['at_conf_0.5']['tp']} false)"
                for n in ("package", "hand")
            ),
            flush=True,
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
