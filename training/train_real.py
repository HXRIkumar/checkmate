"""Fine-tune the detector on real frames from the station camera; validate on held-out clips.

    python train_real.py --model base.pt --train /content/real-train /content/comps \
        --val /content/real-val --epochs 40 --tag r1

Every folder holds images/*.jpg and labels/*.txt (YOLO format, 0 = package, 1 = hand).
Validation uses only REAL frames from development clips that are not trained on (their
cutouts are also kept out of the copy-paste composites). Session-2 (test) recordings never
appear here. Outputs land in /content/out-<tag>: weights, ONNX (dynamic and static 384x640),
Core ML, train_info.json with the real-validation metrics.
"""

import argparse
import json
import platform
import subprocess
import time
from pathlib import Path


def count(folder):
    images = sorted((Path(folder) / "images").glob("*.jpg"))
    boxes = [0, 0]
    for image in images:
        label = Path(folder) / "labels" / f"{image.stem}.txt"
        for line in label.read_text().splitlines() if label.is_file() else []:
            boxes[int(line.split()[0])] += 1
    return {"images": len(images), "packages": boxes[0], "hands": boxes[1]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="start weights, e.g. checkmate-yolo11n-v6.pt")
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--root", type=Path, default=Path("/content"), help="work folder")
    ap.add_argument("--device", default=None, help="e.g. mps on a Mac (default: the GPU)")
    args = ap.parse_args()
    root = args.root.resolve()
    out = root / f"out-{args.tag}"
    out.mkdir(parents=True, exist_ok=True)
    data = {
        "path": "/",
        "train": [str(Path(p) / "images") for p in args.train],
        "val": str(Path(args.val) / "images"),
        "names": {0: "package", 1: "hand"},
    }
    yaml_path = out / "data.yaml"
    yaml_path.write_text(json.dumps(data, indent=2))  # JSON is valid YAML
    info = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "train_sets": {p: count(p) for p in args.train},
        "val_set": count(args.val),
        "python": platform.python_version(),
    }
    print(json.dumps(info), flush=True)
    import torch
    import ultralytics
    from ultralytics import YOLO

    info.update(torch=torch.__version__, ultralytics=ultralytics.__version__)
    info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else args.device
    started = time.time()
    YOLO(args.model).train(
        data=str(yaml_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        cache="disk",
        workers=2,
        seed=0,
        device=args.device,
        project=str(root / "runs"),
        name=args.tag,
        exist_ok=True,
        patience=15,
        close_mosaic=5,
        degrees=10,
        flipud=0.2,
        mosaic=1.0,
        mixup=0.05,
        plots=True,
        verbose=False,
    )
    info["train_seconds"] = round(time.time() - started, 1)
    best = str(root / "runs" / args.tag / "weights" / "best.pt")
    val = YOLO(best).val(
        data=str(yaml_path),
        imgsz=args.imgsz,
        batch=32,
        plots=True,
        device=args.device,
        project=str(root / "runs"),
        name=f"val-{args.tag}",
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
        "data": "REAL frames of held-out development clips (machine labels, audited)",
    }
    print("val", json.dumps(info["val"]), flush=True)
    exports = {}
    for name, fmt, kw in (
        ("onnx", "onnx", {"dynamic": True, "simplify": True, "opset": 17}),
        ("onnx_static", "onnx", {"dynamic": False, "simplify": True, "opset": 17}),
        ("coreml", "coreml", {"half": True, "nms": False}),
    ):
        try:
            path = Path(YOLO(best).export(format=fmt, imgsz=(384, 640), **kw))
            if fmt == "onnx":  # both ONNX exports write best.onnx: keep each under its own name
                suffix = "-static" if name == "onnx_static" else "-dynamic"
                path = path.rename(path.with_name(path.stem + suffix + ".onnx"))
            exports[name] = str(path)
        except Exception as exc:  # export failures are reported, not hidden
            exports[name] = f"FAILED: {exc!r}"
        print("export", name, exports[name], flush=True)
    info["exports"] = exports
    (out / "train_info.json").write_text(json.dumps(info, indent=2))
    subprocess.run(
        f"cp -r '{root}/runs/{args.tag}/weights' '{root}/runs/{args.tag}/results.csv' "
        f"'{root}/runs/val-{args.tag}' '{out}/' 2>/dev/null; true",
        shell=True,
        check=False,
    )
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
