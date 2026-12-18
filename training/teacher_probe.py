"""Zero-shot teachers vs our trained students on the two real held-out benchmarks.

    python training/teacher_probe.py --rpc validation-00000-of-00003.parquet \
        --hands hagrid-eval-heldout.npz --teachers owlv2 gdino yoloe \
        --students models/checkmate-yolo11n-v6.onnx --out teacher-probe.json

RPC (400 overhead checkout scenes, package boxes only, no hands in view) scores the package
class; HaGRID held-out people (400 photos, hand boxes; packages are not annotated there) scores
the hand class. Same AP50 / best-F1 code for every model. Teachers run on a GPU (Colab T4).
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from rpc_probe import load_rpc
from teachers import TEACHERS, Student, average_precision


def load_hands(path, limit):
    data = np.load(path, allow_pickle=True)
    meta = json.loads(str(data["meta"]))
    out = []
    for raw, m in list(zip(data["images"], meta, strict=True))[:limit]:
        out.append((cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR), m["boxes"]))
    return out


def run(model, bench, cls):
    preds, start = [], time.perf_counter()
    for img, _ in bench:
        preds += model([img])
    seconds = (time.perf_counter() - start) / len(bench)
    return {
        **average_precision(preds, [g for _, g in bench], cls),
        "s_per_image": round(seconds, 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rpc", type=Path, required=True)
    ap.add_argument("--hands", type=Path, required=True)
    ap.add_argument("--images", type=int, default=400)
    ap.add_argument("--teachers", nargs="*", default=list(TEACHERS))
    ap.add_argument("--students", type=Path, nargs="*", default=[])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    benches = {
        "rpc_package": (load_rpc(args.rpc, args.images), 0),
        "hagrid_hand": (load_hands(args.hands, args.images), 1),
    }
    result = json.loads(args.out.read_text()) if args.out.is_file() else {}
    models = [(t, lambda t=t: TEACHERS[t](args.device)) for t in args.teachers]
    models += [(s.stem, lambda s=s: Student(s)) for s in args.students]
    for name, make in models:
        model = make()
        result[name] = {b: run(model, bench, cls) for b, (bench, cls) in benches.items()}
        print(name, json.dumps(result[name]), flush=True)
        args.out.write_text(json.dumps(result, indent=2))
        del model


if __name__ == "__main__":
    main()
