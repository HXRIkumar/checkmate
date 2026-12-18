"""Colab cell: RF-DETR Nano fine-tuned on the real-camera set (the same images as YOLO round r3).

Needs /content/real-s1b (audited frames incl. the sticky-note relabel) and /content/comps-r3
from round r3, and training/{colab_train_rfdetr,rfdetr_export}.py under /content/training.
Run `colab exec -s cm-real --timeout 0 -f training/colab_cell_rfdetr_real.py`; outputs in
/content/out-r4.tgz (ONNX + class sidecar, metrics). Starts from RF-DETR's COCO weights.
"""

import os
import subprocess
import sys
import time
from pathlib import Path


def run(cmd, log):
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd="/content")
    while p.poll() is None:
        time.sleep(30)
        print("alive", time.strftime("%H:%M:%S"), flush=True)
    return p.returncode


root = Path("/content/rf-real")
for src, split in (
    ("/content/real-s1b/train", "train"),
    ("/content/comps-r3", "train"),
    ("/content/real-s1b/val", "val"),
):
    for kind in ("images", "labels"):
        dst = root / kind / split
        dst.mkdir(parents=True, exist_ok=True)
        for f in (Path(src) / kind).iterdir():
            if not (dst / f.name).exists():
                os.link(f, dst / f.name)
with open("/content/train-r4.log", "w") as log:
    pip = [sys.executable, "-m", "pip", "install", "-q", "rfdetr[train,loggers]", "onnxruntime"]
    print("pip", run(pip, log), flush=True)
    train = [sys.executable, "/content/training/colab_train_rfdetr.py", "--data", str(root)]
    train += ["--epochs", "10", "--out", "/content/out-r4"]
    print("train", run(train, log), flush=True)
    export = [sys.executable, "/content/training/rfdetr_export.py"]
    export += ["/content/out-r4/checkpoint_best_ema.pth", "--out", "/content/out-r4/export"]
    print("export", run(export, log), flush=True)
    tar = ["tar", "czf", "/content/out-r4.tgz", "out-r4/export", "out-r4/metrics.csv"]
    tar += ["out-r4/train_info.json", "train-r4.log"]
    print("tar", run(tar, log), flush=True)
print("exit")
