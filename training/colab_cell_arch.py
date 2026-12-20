"""Colab cell: architecture comparison on exactly the v6 data (RF-DETR Nano and YOLO26n).

Same uploads as colab_cell_v6.py plus training/colab_train_rfdetr.py, then
`colab exec -s cm-arch --timeout 0 -f training/colab_cell_arch.py`. The v6 data steps are
unchanged (seeded), the dataset is built once (`colab_train.py --data-only`), then RF-DETR
Nano trains on it (outputs /content/out-rfdetr) and YOLO26n trains on it with the v6 recipe
(outputs /content/out-arch). Only the architecture differs from v6.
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


with open("/content/train-arch.log", "w") as log:
    print(
        "pip",
        run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "ultralytics",
                "onnx",
                "onnxslim",
                "rfdetr[train,loggers]",
                "onnxruntime",
            ],
            log,
        ),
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
    base = [sys.executable, "/content/colab_train.py", "--tag", "arch", "--cache", "disk"]
    data = [*base, "--data-only", "--assets", "/content/assets.npz"]
    print("data", run([*data, "--extra-train", "/content/real_hands"], log), flush=True)
    rf = [
        sys.executable,
        "/content/colab_train_rfdetr.py",
        "--data",
        "/content/data/synth-det-arch",
    ]
    print("rfdetr", run([*rf, "--epochs", "12"], log), flush=True)
    y26 = [*base, "--skip-data", "--model", "yolo26n.pt", "--epochs", "25", "--no-bench"]
    print("yolo26n", run(y26, log), flush=True)
print("exit")
