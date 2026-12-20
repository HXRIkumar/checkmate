"""Colab cell, round r4: v6 fine-tuned on the real frames with one box per product.

Uploads: /content/r4-code.tgz (training/train_real.py), /content/base.pt (v6 weights) and
/content/data-r4.tar (train/ and val/ from training/merge_split_products.py). Same recipe as
r1 (783 real frames, 40 epochs), only the labels differ. Outputs in /content/out-r4.tgz.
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


with open("/content/train-r4.log", "w") as log:
    for archive in ("r4-code.tgz", "data-r4.tar"):
        print("untar", run(["tar", "xf", f"/content/{archive}", "-C", "/content"], log), flush=True)
    pip = [sys.executable, "-m", "pip", "install", "-q", "ultralytics", "onnx", "onnxslim"]
    print("pip", run(pip, log), flush=True)
    train = [sys.executable, "/content/training/train_real.py", "--model", "/content/base.pt"]
    train += ["--train", "/content/real-s1p/train", "--val", "/content/real-s1p/val"]
    print("train", run([*train, "--epochs", "40", "--tag", "r4"], log), flush=True)
    tar = ["tar", "czf", "/content/out-r4.tgz", "out-r4", "train-r4.log"]
    print("tar", run(tar, log), flush=True)
print("exit")
