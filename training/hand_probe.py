"""Real-hand detection benchmark on held-out people (HaGRID sample, CC BY-SA 4.0).

    .venv/bin/python training/hand_probe.py models/checkmate-yolo11n.onnx [more models] \
        --data private/assets/hagrid-eval-heldout.npz --out private/results/hand-probe.json

Real photos with every annotated hand box; the people were never used for training crops
(split by user id in training/make_hand_assets.py). Frontal gesture photos, not overhead packing,
so this measures real-hand appearance, not the packing viewpoint. Precision may be understated
where a visible hand was not annotated.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from checkmate.detectors import open_detector
from checkmate.evaluate import _iou, wilson
from checkmate.schema import HAND


def probe(model, images, meta, conf, iou=0.5):
    det = open_detector(model, ("CPUExecutionProvider",), (384, 640), 0.1)
    tp = fp = fn = 0
    for raw, m in zip(images, meta, strict=True):
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        gt = m["boxes"]
        pred = [d.box for d in det([img])[0] if d.cls == HAND and d.score >= conf]
        hits = 0
        if gt and pred:
            mat = _iou(gt, pred)
            r, c = linear_sum_assignment(-mat)
            hits = int((mat[r, c] >= iou).sum())
        tp += hits
        fp += len(pred) - hits
        fn += len(gt) - hits
    return {
        "precision": wilson(tp, tp + fp),
        "recall": wilson(tp, tp + fn),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", type=Path, nargs="+")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    data = np.load(args.data, allow_pickle=True)
    images, meta = list(data["images"]), json.loads(str(data["meta"]))
    result = {
        "data": f"{len(images)} held-out real photos, "
        f"{sum(len(m['boxes']) for m in meta)} hand boxes (HaGRID sample)",
        "models": {},
    }
    for model in args.models:
        result["models"][model.name] = {
            f"conf{c}": probe(model, images, meta, c) for c in (0.25, 0.5)
        }
        r = result["models"][model.name]["conf0.5"]
        print(
            f"{model.name}: precision {r['precision']['k']}/{r['precision']['n']} "
            f"recall {r['recall']['k']}/{r['recall']['n']} (conf 0.5, IoU 0.5)"
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
