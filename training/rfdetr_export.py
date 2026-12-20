"""Export an RF-DETR checkpoint to ONNX, plus the class sidecar DetrDetector reads.

    python rfdetr_export.py /content/out-rfdetr/checkpoint_best_ema.pth --out /content/rfdetr-export

The sidecar `<model>.classes.json` maps each logit column to our class (0 package, 1 hand,
-1 unused). RF-DETR's column order follows the dataset's class names; the mapping is checked
here rather than assumed: the script runs the model on labelled validation images and reports
which column fires on which labelled class.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--val", type=Path, default=Path("/content/rf-data/valid"))
    args = ap.parse_args()
    from rfdetr import RFDETRNano

    model = RFDETRNano(pretrain_weights=str(args.checkpoint))
    args.out.mkdir(parents=True, exist_ok=True)
    model.export(output_dir=str(args.out))
    onnx = sorted(args.out.rglob("*.onnx"))[0]
    import onnxruntime as ort

    s = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
    outs = s.get_outputs()
    box_i = next(i for i, o in enumerate(outs) if o.shape[-1] == 4)
    h, w = (int(v) for v in s.get_inputs()[0].shape[2:4])
    mean, std = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
    votes = {}
    for label in sorted((args.val / "labels").glob("*.txt"))[:150]:
        rows = [line.split() for line in label.read_text().splitlines() if line.strip()]
        img = cv2.imread(str(args.val / "images" / (label.stem + ".jpg")))
        if not rows or img is None:
            continue
        x = (cv2.cvtColor(cv2.resize(img, (w, h)), cv2.COLOR_BGR2RGB) / 255 - mean) / std
        res = s.run(None, {s.get_inputs()[0].name: x.transpose(2, 0, 1)[None].astype(np.float32)})
        boxes, logits = res[box_i][0], res[1 - box_i][0]
        for c, cx, cy, bw, bh in rows:
            # The most confident query centred inside the labelled box votes with its top column.
            inside = (np.abs(boxes[:, 0] - float(cx)) < float(bw) / 2) & (
                np.abs(boxes[:, 1] - float(cy)) < float(bh) / 2
            )
            if not inside.any():
                continue
            q = int(np.flatnonzero(inside)[np.argmax(logits[inside].max(axis=1))])
            col = int(np.argmax(logits[q]))
            votes.setdefault(int(c), {}).setdefault(col, 0)
            votes[int(c)][col] = votes[int(c)][col] + 1
    columns = logits.shape[-1]
    class_map = [-1] * columns
    for cls, cols in votes.items():
        class_map[max(cols, key=cols.get)] = cls
    sidecar = onnx.with_suffix(".classes.json")
    sidecar.write_text(json.dumps(class_map))
    print("onnx", onnx, [(o.name, o.shape) for o in outs])
    print("votes (label class -> logit column counts)", votes)
    print("class_map", class_map, "->", sidecar)


if __name__ == "__main__":
    main()
