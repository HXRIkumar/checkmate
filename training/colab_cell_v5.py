"""Colab cell for detector v5: as v4, with labelled packets pasted onto the real photos (--paste-packages).

Uploaded with checkmate/synth.py, checkmate/schema.py, training/colab_train.py,
training/make_hand_assets.py and private/assets/v3-train.npz (as /content/assets.npz), then run
with `colab exec -s cm-v5 --timeout 0 -f training/colab_cell_v5.py`. Runs in the foreground of
the kernel so the free-tier runtime stays active. Held-out people are never exported.
"""

import subprocess
import sys
import time

URL = "https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p/resolve/main/hagrid-sample-30k-384p.zip"


def run(cmd, log):
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd="/content")
    while p.poll() is None:
        time.sleep(30)
        print("alive", time.strftime("%H:%M:%S"), cmd[1] if len(cmd) > 1 else cmd[0], flush=True)
    return p.returncode


with open("/content/train-v5.log", "w") as log:
    print(
        "pip",
        run([sys.executable, "-m", "pip", "install", "-q", "ultralytics", "onnx", "onnxslim"], log),
        flush=True,
    )
    print("wget", run(["wget", "-q", "-O", "/content/hagrid.zip", URL], log), flush=True)
    print(
        "export",
        run(
            [
                sys.executable,
                "/content/make_hand_assets.py",
                "/content/hagrid.zip",
                "--crops",
                "/content/unused_crops.npz",
                "--eval",
                "/content/unused_eval.npz",
                "--yolo-dir",
                "/content/real_hands",
                "--yolo-images",
                "3000",
                "--paste-packages",
            ],
            log,
        ),
        flush=True,
    )
    print(
        "train",
        run(
            [
                sys.executable,
                "/content/colab_train.py",
                "--epochs",
                "25",
                "--tag",
                "v5",
                "--no-bench",
                "--cache",
                "disk",
                "--assets",
                "/content/assets.npz",
                "--extra-train",
                "/content/real_hands",
            ],
            log,
        ),
        flush=True,
    )
print("exit")
