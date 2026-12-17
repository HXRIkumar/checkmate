"""Benchmark the exported detector with PyTorch (MPS, CPU) and native Core ML on Apple silicon.

Run with the optional vision environment (torch, coremltools), not the lightweight runtime:
    .vision/bin/python training/bench_mac_torch.py models/ --out private/results/bench-mac-torch.json
Same protocol as checkmate.bench: 3x384x640 inputs, warm-up, median and p95 per batch call.
"""

import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np


def timed(fn, runs, sync=lambda: None):
    for _ in range(10):
        fn()
    sync()
    out = []
    for _ in range(runs):
        t = time.perf_counter()
        fn()
        sync()
        out.append((time.perf_counter() - t) * 1000)
    out.sort()
    return statistics.median(out), out[min(len(out) - 1, int(0.95 * len(out)))]


def torch_rows(path, runs):
    import torch

    rows = []
    # TorchScript bakes CPU-side anchor constants and cannot move to MPS; use the checkpoint.
    from ultralytics import YOLO

    model = YOLO(str(path)).model.fuse().eval()
    for device in ("mps", "cpu"):
        if device == "mps" and not torch.backends.mps.is_available():
            continue
        net = model.to(device)
        for half in (False, True) if device == "mps" else (False,):
            m = net.half() if half else net.float()
            for batch in (1, 8):
                x = torch.rand(batch, 3, 384, 640, device=device)
                x = x.half() if half else x
                sync = torch.mps.synchronize if device == "mps" else (lambda: None)
                with torch.inference_mode():
                    p50, p95 = timed(lambda m=m, x=x: m(x), runs if batch == 1 else runs // 4, sync)
                rows.append(
                    {
                        "backend": f"PyTorch {device.upper()}",
                        "model": "PyTorch checkpoint (fused)",
                        "precision": "FP16" if half else "FP32",
                        "batch": batch,
                        "ms_p50": round(p50, 2),
                        "ms_p95": round(p95, 2),
                        "images_per_s": round(batch * 1000 / p50, 1),
                    }
                )
                print(rows[-1], flush=True)
    return rows


def coreml_rows(path, runs, units_list=("ALL", "CPU_AND_NE", "CPU_AND_GPU", "CPU_ONLY")):
    import coremltools as ct

    rows = []
    for units in units_list:
        t = time.perf_counter()
        model = ct.models.MLModel(str(path), compute_units=getattr(ct.ComputeUnit, units))
        load = time.perf_counter() - t
        spec = model.get_spec()
        name = spec.description.input[0].name
        kind = spec.description.input[0].type.WhichOneof("Type")
        if kind == "imageType":
            from PIL import Image

            feed = {name: Image.fromarray(np.zeros((384, 640, 3), np.uint8))}
        else:
            feed = {name: np.random.rand(1, 3, 384, 640).astype(np.float32)}
        p50, p95 = timed(lambda m=model, f=feed: m.predict(f), runs)
        rows.append(
            {
                "backend": f"Core ML {units}",
                "model": "mlpackage FP16",
                "precision": "FP16",
                "batch": 1,
                "ms_p50": round(p50, 2),
                "ms_p95": round(p95, 2),
                "images_per_s": round(1000 / p50, 1),
                "load_s": round(load, 2),
            }
        )
        print(rows[-1], flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--runs", type=int, default=60)
    ap.add_argument("--skip-torch", action="store_true")
    ap.add_argument("--units", nargs="*", default=["ALL", "CPU_AND_NE", "CPU_AND_GPU", "CPU_ONLY"])
    args = ap.parse_args()
    rows = []
    script = next(args.models.glob("*.pt"), None)
    if script and not args.skip_torch:
        rows += torch_rows(script, args.runs)
    package = next(args.models.glob("*.mlpackage"), None)
    if package:
        rows += coreml_rows(package, args.runs, args.units)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({"machine": platform.platform(), "input": "3x384x640", "rows": rows}, indent=2)
    )


if __name__ == "__main__":
    main()
