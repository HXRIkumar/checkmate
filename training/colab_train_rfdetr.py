"""Train RF-DETR (Roboflow, Apache 2.0; DINOv2 backbone, real-time DETR) on the YOLO11 dataset.

    python colab_train_rfdetr.py --data /content/data/synth-det-arch --epochs 12 --out /content/out-rfdetr

`--data` is the folder colab_train.py builds (images/{train,val}, labels/{train,val}); it is
linked into the train/valid/test layout RF-DETR reads, so both architectures see identical
images and labels. Validation doubles as RF-DETR's "test" split (it is the simulated validation
set either way; the real benchmarks are training/rpc_probe.py and hand_probe.py on the Mac).
"""

import argparse
import json
import os
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--out", type=Path, default=Path("/content/out-rfdetr"))
    args = ap.parse_args()
    # Hard links, not symlinks: RF-DETR rejects split folders that resolve outside its root.
    layout = Path("/content/rf-data")
    for split, src in (("train", "train"), ("valid", "val"), ("test", "val")):
        for kind in ("images", "labels"):
            folder = layout / split / kind
            if folder.is_symlink():
                folder.unlink()
            folder.mkdir(parents=True, exist_ok=True)
            for f in (args.data / kind / src).iterdir():
                if not (folder / f.name).exists():
                    os.link(f, folder / f.name)
    (layout / "data.yaml").write_text(
        "train: train/images\nval: valid/images\ntest: test/images\nnc: 2\nnames: ['package', 'hand']\n"
    )
    import rfdetr
    import torch
    from rfdetr import RFDETRNano

    args.out.mkdir(parents=True, exist_ok=True)
    info = {
        "args": {k: str(v) for k, v in vars(args).items()},
        "rfdetr": getattr(rfdetr, "__version__", "?"),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "train_images": len(list((args.data / "images" / "train").glob("*.jpg"))),
    }
    print("info", info, flush=True)
    model = RFDETRNano()
    started = time.time()
    model.train(
        dataset_dir=str(layout),
        epochs=args.epochs,
        batch_size=args.batch,
        grad_accum_steps=args.grad_accum,
        lr=args.lr,
        output_dir=str(args.out),
    )
    info["train_seconds"] = round(time.time() - started, 1)
    print("trained", info["train_seconds"], flush=True)
    try:
        model.export(output_dir=str(args.out))
        onnx = sorted(args.out.rglob("*.onnx"))
        info["onnx"] = [str(p) for p in onnx]
        import onnxruntime as ort

        s = ort.InferenceSession(str(onnx[0]), providers=["CPUExecutionProvider"])
        info["onnx_io"] = {
            "inputs": [(i.name, i.shape, i.type) for i in s.get_inputs()],
            "outputs": [(o.name, o.shape, o.type) for o in s.get_outputs()],
        }
    except Exception as exc:  # reported, not hidden
        info["export"] = f"FAILED: {exc!r}"
    print("export", info.get("onnx_io", info.get("export")), flush=True)
    (args.out / "train_info.json").write_text(json.dumps(info, indent=2, default=str))


if __name__ == "__main__":
    main()
