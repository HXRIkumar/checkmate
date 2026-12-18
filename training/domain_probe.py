"""Domain-gap probe: does the SIMULATED-trained detector fire on real photos?

    .venv/bin/python training/domain_probe.py private/research/grocery.zip --out private/results/domain-probe.json

Uses the public Grocery Store Dataset (Klasson et al., MIT licence) test split: real photos of
packaged goods (positives) and of fruit/vegetables (not packages). There are no box labels and
the photos are not overhead, so this is a coarse image-level probe — the fraction of images with
at least one confident `package` box — not a detection benchmark. Images are read from the zip
in memory and never copied into the repository.
"""

import argparse
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from checkmate.config import load
from checkmate.detectors import OnnxDetector


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("archive", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--model", type=Path, help="ONNX detector (default: the configured one)")
    args = ap.parse_args()
    cfg = load()
    model = args.model or cfg.model_path()
    detector = OnnxDetector(model, ("CPUExecutionProvider",), cfg.detector.input, 0.1)
    fired = defaultdict(lambda: [0, 0])
    hands = defaultdict(int)
    with zipfile.ZipFile(args.archive) as z:
        names = [n for n in z.namelist() if "/dataset/test/" in n and n.lower().endswith(".jpg")]
        for name in names:
            group = name.split("/dataset/test/")[1].split("/")[0]  # Fruit, Vegetables, Packages
            image = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                continue
            dets = detector([image])[0]
            fired[group][1] += 1
            fired[group][0] += any(d.cls == 0 and d.score >= args.conf for d in dets)
            hands[group] += any(d.cls == 1 and d.score >= args.conf for d in dets)
    result = {
        "data": "Grocery Store Dataset test split (real photos, MIT licence); no box labels",
        "conf": args.conf,
        "groups": {
            g: {
                "images": n,
                "with_package_box": k,
                "rate": round(k / n, 3),
                "with_hand_box": hands[g],
            }
            for g, (k, n) in sorted(fired.items())
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
