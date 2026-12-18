"""Real overhead packaging benchmark: RPC checkout images (Wei et al. 2019, CC BY-NC-SA 4.0).

    .venv/bin/python training/rpc_probe.py models/checkmate-yolo11n-v5.onnx [more models] \
        --data private/research/rpc/validation-00000-of-00003.parquet \
        --out private/results/rpc-probe.json

Top-down photos of 3-15 real retail products on a checkout counter, every product boxed. This is
the closest public stand-in for the packing camera: real packaging, overhead, cluttered and
touching. Only the RPC *validation* split is used here; training (detector v6) uses the *test*
split, so no image is in both. The products themselves (200 SKUs) are shared by both splits, so
this measures new scenes of known products, not unseen products. Needs pyarrow.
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
from checkmate.schema import PACKAGE


def load_rpc(path, limit):
    """[(BGR image, [normalized x0 y0 x1 y1 boxes])] for the first `limit` rows of a shard."""
    import pyarrow.parquet as pq

    rows = pq.ParquetFile(path).iter_batches(batch_size=100)
    out = []
    for batch in rows:
        for r in batch.to_pylist():
            img = cv2.imdecode(np.frombuffer(r["image"]["bytes"], np.uint8), cv2.IMREAD_COLOR)
            h, w = img.shape[:2]
            boxes = [
                (x / w, y / h, (x + bw) / w, (y + bh) / h) for x, y, bw, bh in r["objects"]["bbox"]
            ]
            out.append((img, boxes))
            if len(out) >= limit:
                return out
    return out


def probe(model, data, conf, iou=0.5):
    det = open_detector(model, ("CPUExecutionProvider",), (384, 640), 0.1)
    tp = fp = fn = 0
    images_all_found = 0
    for img, gt in data:
        pred = [d.box for d in det([img])[0] if d.cls == PACKAGE and d.score >= conf]
        hits = 0
        if gt and pred:
            mat = _iou(gt, pred)
            r, c = linear_sum_assignment(-mat)
            hits = int((mat[r, c] >= iou).sum())
        tp += hits
        fp += len(pred) - hits
        fn += len(gt) - hits
        images_all_found += hits == len(gt)
    return {
        "precision": wilson(tp, tp + fp),
        "recall": wilson(tp, tp + fn),
        "images_every_product_found": wilson(images_all_found, len(data)),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", type=Path, nargs="+")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--images", type=int, default=400)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    data = load_rpc(args.data, args.images)
    result = {
        "data": f"{len(data)} RPC validation checkout images, {sum(len(b) for _, b in data)} "
        "product boxes (real, overhead)",
        "models": {},
    }
    for model in args.models:
        result["models"][model.name] = {f"conf{c}": probe(model, data, c) for c in (0.25, 0.5)}
        r = result["models"][model.name]["conf0.5"]
        print(
            f"{model.name}: precision {r['precision']['k']}/{r['precision']['n']} "
            f"recall {r['recall']['k']}/{r['recall']['n']} "
            f"all-found images {r['images_every_product_found']['k']}/{len(data)} (conf 0.5, IoU 0.5)"
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
