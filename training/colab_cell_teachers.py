"""Colab cell: zero-shot teacher benchmark (training/teacher_probe.py) on a T4.

Uploaded first: /content/code.tgz (checkmate/*.py, training/{teachers,teacher_probe,rpc_probe}.py)
and /content/hagrid-eval-heldout.npz. Run with
`colab exec -s cm-teach --timeout 0 -f training/colab_cell_teachers.py`; results in
/content/teacher-probe.json. The RPC validation shard is fetched from Hugging Face directly.
"""

import subprocess
import sys
import time

RPC = (
    "https://huggingface.co/datasets/benjamintli/retail-product-checkout/resolve/main/"
    "data/validation-00000-of-00003.parquet"
)


def run(cmd, log):
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd="/content")
    while p.poll() is None:
        time.sleep(30)
        print("alive", time.strftime("%H:%M:%S"), flush=True)
    return p.returncode


with open("/content/teachers.log", "w") as log:
    print("untar", run(["tar", "xzf", "/content/code.tgz", "-C", "/content"], log), flush=True)
    print(
        "pip",
        run([sys.executable, "-m", "pip", "install", "-q", "ultralytics", "onnxruntime"], log),
        flush=True,
    )
    print("wget", run(["wget", "-q", "-O", "/content/rpc-val-0.parquet", RPC], log), flush=True)
    for teacher in ("yoloe", "owlv2", "gdino"):
        cmd = [
            sys.executable,
            "/content/training/teacher_probe.py",
            "--rpc",
            "/content/rpc-val-0.parquet",
        ]
        cmd += ["--hands", "/content/hagrid-eval-heldout.npz", "--teachers", teacher]
        cmd += ["--out", "/content/teacher-probe.json"]
        print(teacher, run(cmd, log), flush=True)
print("exit")
