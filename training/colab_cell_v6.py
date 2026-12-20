"""Colab cell for detector v6: as v5, plus 3,000 real overhead RPC checkout images with pasted real hands.

Uploaded with checkmate/synth.py, checkmate/schema.py, training/colab_train.py,
training/make_hand_assets.py, training/make_rpc_assets.py and private/assets/v3-train.npz (as /content/assets.npz), then run
with `colab exec -s cm-v6 --timeout 0 -f training/colab_cell_v6.py`. Runs in the foreground of
the kernel so the free-tier runtime stays active. Held-out people are never exported.
"""

import subprocess
import sys
import time

URL = "https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p/resolve/main/hagrid-sample-30k-384p.zip"
RPC = (
    "https://huggingface.co/datasets/benjamintli/retail-product-checkout/resolve/main/"
    "data/test-0000{}-of-00011.parquet"
)


def run(cmd, log):
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd="/content")
    while p.poll() is None:
        time.sleep(30)
        print("alive", time.strftime("%H:%M:%S"), cmd[1] if len(cmd) > 1 else cmd[0], flush=True)
    return p.returncode


with open("/content/train-v6.log", "w") as log:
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
    # RPC test split only (training/rpc_probe.py benchmarks on the validation split).
    shards = [f"/content/rpc-test-{i}.parquet" for i in (0, 1)]
    for i, shard in enumerate(shards):
        print("wget rpc", run(["wget", "-q", "-O", shard, RPC.format(i)], log), flush=True)
    print(
        "export rpc",
        run(
            [
                sys.executable,
                "/content/make_rpc_assets.py",
                *shards,
                "--crops",
                "/content/unused_crops.npz",
                "--yolo-dir",
                "/content/real_hands",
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
                "v6",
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
