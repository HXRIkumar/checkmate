"""Colab cell: RF-DETR Nano on the dataset colab_cell_arch.py already built in this session.

Run after the arch cell, in the same session (`colab exec -s cm-arch --timeout 0 -f
training/colab_cell_rfdetr.py`). Outputs /content/out-rfdetr; log /content/train-rfdetr.log.
"""

import subprocess
import sys
import time


def run(cmd, log):
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd="/content")
    while p.poll() is None:
        time.sleep(30)
        print("alive", time.strftime("%H:%M:%S"), flush=True)
    return p.returncode


with open("/content/train-rfdetr.log", "w") as log:
    pip = [sys.executable, "-m", "pip", "install", "-q", "rfdetr[train,loggers]", "onnxruntime"]
    print("pip", run(pip, log), flush=True)
    rf = [
        sys.executable,
        "/content/colab_train_rfdetr.py",
        "--data",
        "/content/data/synth-det-arch",
    ]
    print("rfdetr", run([*rf, "--epochs", "12"], log), flush=True)
print("exit")
