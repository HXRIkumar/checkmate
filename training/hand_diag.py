"""Diagnose real-hand misses: hand size at the network input and recall at looser thresholds."""

import json
import sys

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = str(__import__("pathlib").Path(__file__).resolve().parent.parent)
sys.path.insert(0, ROOT)
from checkmate.detectors import OnnxDetector  # noqa: E402
from checkmate.evaluate import _iou  # noqa: E402

data = np.load(f"{ROOT}/private/assets/hagrid-eval-heldout.npz", allow_pickle=True)
images, meta = list(data["images"]), json.loads(str(data["meta"]))
sizes = []
for raw, m in zip(images[:50], meta[:50], strict=True):
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    for x, y, r, b in m["boxes"]:
        sizes.append(max((r - x) * img.shape[1], (b - y) * img.shape[0]) * 640 / max(img.shape[:2]))
print(
    "eval image size",
    img.shape,
    "hand box max side at 640 input: median",
    round(float(np.median(sizes)), 1),
    "p10",
    round(float(np.percentile(sizes, 10)), 1),
    "p90",
    round(float(np.percentile(sizes, 90)), 1),
)
for tag in ("v3",):
    det = OnnxDetector(
        f"{ROOT}/models/checkmate-yolo11n-{tag}.onnx", ("CPUExecutionProvider",), (384, 640), 0.1
    )
    for conf, thr in ((0.25, 0.5), (0.25, 0.3), (0.1, 0.3)):
        tp = n_pred = 0
        n_gt = 0
        for raw, m in zip(images, meta, strict=True):
            img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            pred = [d.box for d in det([img])[0] if d.cls == 1 and d.score >= conf]
            n_gt += len(m["boxes"])
            n_pred += len(pred)
            if pred:
                mat = _iou(m["boxes"], pred)
                r, c = linear_sum_assignment(-mat)
                tp += int((mat[r, c] >= thr).sum())
        print(tag, f"conf {conf} IoU {thr}: recall {tp}/{n_gt}, precision {tp}/{n_pred}")
