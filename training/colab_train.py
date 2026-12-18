"""Train, validate, export and benchmark the CHECKMATE package/hand detector on a Colab GPU.

Runs on the remote VM (not on the Mac). Upload `checkmate/synth.py` and `checkmate/schema.py`
to /content/checkmate first. Every image is SIMULATED (procedural domain randomization).

    python colab_train.py --epochs 40 --train 4000 --val 500
Outputs land in /content/out: weights, exports, metrics.json, bench_gpu.json, train log.
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, "/content")
OUT = Path("/content/out")
DATA = Path("/content/data/synth-det")


def _shard(args):
    import cv2
    import numpy as np

    from checkmate import synth

    split, start, n, seed, data, assets_path = args
    data = Path(data)
    assets = synth.load_assets(assets_path) if assets_path else None
    rng = np.random.default_rng(seed)
    boxes = 0
    for i in range(start, start + n):
        frame, labels = synth.random_still(rng, assets=assets)
        frame = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
        cv2.imwrite(
            str(data / "images" / split / f"{i:05d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92]
        )
        (data / "labels" / split / f"{i:05d}.txt").write_text(
            "".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in labels)
        )
        boxes += len(labels)
    return split, n, boxes


def generate(n_train, n_val, procs, assets_path=None):
    for split in ("train", "val"):
        (DATA / "images" / split).mkdir(parents=True, exist_ok=True)
        (DATA / "labels" / split).mkdir(parents=True, exist_ok=True)
    jobs = []
    for split, n, base in (("train", n_train, 1000), ("val", n_val, 9000)):
        step = -(-n // (procs * 4))
        jobs += [
            (split, s, min(step, n - s), base + s, str(DATA), assets_path)
            for s in range(0, n, step)
        ]
    started = time.time()
    counts = {}
    with Pool(procs) as pool:
        for split, n, boxes in pool.imap_unordered(_shard, jobs):
            c = counts.setdefault(split, {"images": 0, "boxes": 0})
            c["images"] += n
            c["boxes"] += boxes
    (DATA / "data.yaml").write_text(
        f"path: {DATA}\ntrain: images/train\nval: images/val\nnames:\n  0: package\n  1: hand\n"
    )
    (DATA / "PROVENANCE.txt").write_text(
        "SIMULATED procedural stills from checkmate.synth"
        + (
            f"; cut-paste real crops from {assets_path} (Grocery Store Dataset train, MIT)"
            if assets_path
            else ""
        )
        + "\n"
    )
    counts["seconds"] = round(time.time() - started, 1)
    return counts


def bench_torch(model_path, batches=(1, 8, 32), reps=50):
    import torch
    from ultralytics import YOLO

    net = YOLO(model_path).model.cuda().eval()
    rows = []
    for half in (False, True):
        m = net.half() if half else net.float()
        for b in batches:
            x = torch.rand(b, 3, 384, 640, device="cuda")
            x = x.half() if half else x
            with torch.inference_mode():
                for _ in range(10):
                    m(x)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                t = time.perf_counter()
                for _ in range(reps):
                    m(x)
                torch.cuda.synchronize()
            dt = (time.perf_counter() - t) / reps
            rows.append(
                {
                    "backend": "PyTorch CUDA",
                    "precision": "FP16" if half else "FP32",
                    "batch": b,
                    "input": "640x384",
                    "ms_per_batch": round(dt * 1000, 3),
                    "images_per_s": round(b / dt, 1),
                    "peak_gpu_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
                }
            )
            print(rows[-1], flush=True)
    return rows


def bench_ort(onnx_path, batches=(1, 8, 32), reps=50):
    import numpy as np
    import onnxruntime as ort

    rows = []
    for provider in ("CUDAExecutionProvider", "CPUExecutionProvider"):
        if provider not in ort.get_available_providers():
            continue
        sess = ort.InferenceSession(onnx_path, providers=[provider])
        name = sess.get_inputs()[0].name
        for b in batches if provider != "CPUExecutionProvider" else (1, 8):
            x = np.random.rand(b, 3, 384, 640).astype(np.float32)
            for _ in range(5):
                sess.run(None, {name: x})
            n = reps if provider != "CPUExecutionProvider" else 10
            t = time.perf_counter()
            for _ in range(n):
                sess.run(None, {name: x})
            dt = (time.perf_counter() - t) / n
            rows.append(
                {
                    "backend": f"ONNX Runtime {provider.replace('ExecutionProvider', '')}",
                    "precision": "FP32",
                    "batch": b,
                    "input": "640x384",
                    "ms_per_batch": round(dt * 1000, 3),
                    "images_per_s": round(b / dt, 1),
                }
            )
            print(rows[-1], flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--train", type=int, default=4000)
    ap.add_argument("--val", type=int, default=500)
    ap.add_argument("--model", default="yolo11n.pt")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--skip-data", action="store_true")
    ap.add_argument("--assets", help="npz from training/make_assets.py (cut-paste real crops)")
    ap.add_argument("--tag", default="", help="suffix for data/run/output folders, e.g. v2")
    ap.add_argument("--no-bench", action="store_true")
    ap.add_argument(
        "--extra-train", help="folder with images/ and labels/ of real photos to mix in"
    )
    ap.add_argument("--cache", default="ram", help="ram, disk or none (ram OOMs above ~5k images)")
    ap.add_argument("--data-only", action="store_true", help="build the dataset, then stop")
    args = ap.parse_args()
    args.cache = False if args.cache == "none" else args.cache
    global OUT, DATA
    suffix = f"-{args.tag}" if args.tag else ""
    OUT, DATA = Path(f"/content/out{suffix}"), Path(f"/content/data/synth-det{suffix}")
    run = f"det{suffix}"
    OUT.mkdir(parents=True, exist_ok=True)
    info = {"args": vars(args), "python": platform.python_version()}
    if not args.skip_data:
        info["dataset"] = generate(args.train, args.val, os.cpu_count() or 2, args.assets)
        print("dataset", info["dataset"], flush=True)
    if args.extra_train:
        import shutil

        extra = Path(args.extra_train)
        names = sorted((extra / "images").glob("*.jpg"))
        for image in names:
            shutil.copy(image, DATA / "images" / "train" / image.name)
            shutil.copy(extra / "labels" / (image.stem + ".txt"), DATA / "labels" / "train")
        info["extra_train"] = {"source": str(extra), "images": len(names)}
        print("extra real training images", len(names), flush=True)
    if args.data_only:  # build the dataset for another trainer (e.g. RF-DETR) and stop
        (OUT / "data_info.json").write_text(json.dumps(info, indent=2))
        return
    import torch
    import ultralytics
    from ultralytics import YOLO

    info.update(
        torch=torch.__version__,
        ultralytics=ultralytics.__version__,
        gpu=torch.cuda.get_device_name(0),
    )
    started = time.time()
    model = YOLO(args.model)
    model.train(
        data=str(DATA / "data.yaml"),
        epochs=args.epochs,
        imgsz=640,
        batch=args.batch,
        cache=args.cache,
        workers=2,
        seed=0,
        project="/content/runs",
        name=run,
        exist_ok=True,
        patience=12,
        close_mosaic=5,
        degrees=10,
        flipud=0.2,
        mosaic=1.0,
        mixup=0.05,
        plots=True,
        verbose=False,
    )
    info["train_seconds"] = round(time.time() - started, 1)
    best = f"/content/runs/{run}/weights/best.pt"
    val = YOLO(best).val(
        data=str(DATA / "data.yaml"),
        imgsz=640,
        batch=32,
        plots=True,
        project="/content/runs",
        name=f"val{suffix}",
        exist_ok=True,
    )
    names = val.names
    info["val"] = {
        "mAP50": round(float(val.box.map50), 4),
        "mAP50_95": round(float(val.box.map), 4),
        "precision": round(float(val.box.mp), 4),
        "recall": round(float(val.box.mr), 4),
        "per_class": {
            names[int(c)]: {
                "precision": round(float(val.box.p[i]), 4),
                "recall": round(float(val.box.r[i]), 4),
                "mAP50": round(float(val.box.ap50[i]), 4),
                "mAP50_95": round(float(val.box.ap[i]), 4),
            }
            for i, c in enumerate(val.box.ap_class_index)
        },
        "data": "SIMULATED validation stills (same generator, different seeds)",
    }
    print("val", info["val"], flush=True)
    exports = {}
    for fmt, kw in (
        ("onnx", {"dynamic": True, "simplify": True, "opset": 17}),
        ("torchscript", {}),
        ("coreml", {"half": True, "nms": False}),
    ):
        try:
            exports[fmt] = str(YOLO(best).export(format=fmt, imgsz=(384, 640), **kw))
        except Exception as exc:  # export failures are reported, not hidden
            exports[fmt] = f"FAILED: {exc!r}"
        print("export", fmt, exports[fmt], flush=True)
    info["exports"] = exports
    bench = [] if args.no_bench else bench_torch(best)
    if not args.no_bench and not exports["onnx"].startswith("FAILED"):
        bench += bench_ort(exports["onnx"])
    info["bench_gpu"] = bench
    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        check=False,
        capture_output=True,
        text=True,
    ).stdout
    info["nvidia_smi"] = smi.strip()
    (OUT / "train_info.json").write_text(json.dumps(info, indent=2))
    subprocess.run(
        f"cp -r /content/runs/{run}/weights /content/runs/{run}/results.csv "
        f"/content/runs/val{suffix} {OUT}/ 2>/dev/null; true",
        shell=True,
        check=False,
    )
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
