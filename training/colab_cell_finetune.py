"""Colab cell: fine-tune the chosen detector on reviewed frames from the real station.

Uploads first (see RESUME.md): checkmate/{__init__,synth,schema}.py into /content/checkmate/,
training/colab_train.py, private/assets/v3-train.npz as /content/assets.npz, the base
checkpoint as /content/base.pt (e.g. models/checkmate-yolo11n-v6.pt) and the reviewed set from
training/apply_review.py packed as /content/real.tgz (top folder `real/`). Then
`colab exec -s cm-ft --timeout 0 -f training/colab_cell_finetune.py`; outputs /content/out-ft.

Recipe: start from the base weights, 1,500 fresh simulated stills so the simulated domain is not
forgotten, every reviewed real frame, 30 epochs (Ultralytics picks AdamW with a small learning
rate for a run this short). Session-2 recordings are never in here: they are the test.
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


with open("/content/train-ft.log", "w") as log:
    pip = [sys.executable, "-m", "pip", "install", "-q", "ultralytics", "onnx", "onnxslim"]
    print("pip", run(pip, log), flush=True)
    print("untar", run(["tar", "xzf", "/content/real.tgz", "-C", "/content"], log), flush=True)
    train = [
        sys.executable,
        "/content/colab_train.py",
        "--model",
        "/content/base.pt",
        "--tag",
        "ft",
    ]
    train += ["--train", "1500", "--val", "300", "--epochs", "30", "--no-bench", "--cache", "disk"]
    train += ["--assets", "/content/assets.npz", "--extra-train", "/content/real"]
    print("train", run(train, log), flush=True)
print("exit")
