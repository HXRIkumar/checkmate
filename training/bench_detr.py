"""Latency of a DETR-family ONNX detector on this machine (CPU and Core ML providers).

    .venv/bin/python training/bench_detr.py models/checkmate-rfdetr-nano-ep3.onnx --out private/results/bench-mac-rfdetr.json

Same protocol as `python -m checkmate bench` (batch 1, warm-up, median of repeated runs on a
real frame), but through DetrDetector, which the YOLO bench cannot load.
"""

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np

from checkmate.detectors import DetrDetector


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reps", type=int, default=60)
    args = ap.parse_args()
    frame = np.random.default_rng(0).integers(0, 255, (384, 640, 3), np.uint8)
    rows = []
    for providers in (
        ("CPUExecutionProvider",),
        ("CoreMLExecutionProvider", "CPUExecutionProvider"),
    ):
        start = time.perf_counter()
        det = DetrDetector(args.model, providers)
        load = time.perf_counter() - start
        for _ in range(5):
            det([frame])
        times = []
        for _ in range(args.reps):
            t = time.perf_counter()
            det([frame])
            times.append((time.perf_counter() - t) * 1000)
        rows.append(
            {
                "providers": det.providers,
                "input": list(det.size),
                "ms_p50": round(float(np.median(times)), 2),
                "ms_p95": round(float(np.percentile(times, 95)), 2),
                "load_s": round(load, 2),
            }
        )
        print(rows[-1], flush=True)
    result = {
        "machine": {"platform": platform.platform(), "load_average_1m_5m_15m": os.getloadavg()},
        "note": "end to end per frame: resize + normalize + inference + decode",
        "rows": rows,
    }
    args.out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
