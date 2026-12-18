"""Colab cell: auto-label the session-1 (development) recordings and cut out every object.

Uploaded first: /content/code.tgz (checkmate/*.py, training/*.py, the v6 student ONNX) and
/content/dev/<clip>.mp4 (normalized by tools/ingest_footage.py; one file at a time, as the
upload API refuses very large files). Session 2 is the held-out test and is never uploaded
for training. Run with
`colab exec -s cm-real --timeout 0 -f training/colab_cell_real.py`; outputs in
/content/out-real.tgz (labels-s1/ from autolabel.py, cutouts-s1/ from sam_cutouts.py).
"""

import glob
import subprocess
import sys
import time


def run(cmd, log):
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd="/content")
    while p.poll() is None:
        time.sleep(30)
        print("alive", time.strftime("%H:%M:%S"), flush=True)
    return p.returncode


with open("/content/real.log", "w") as log:
    print("untar", run(["tar", "xzf", "/content/code.tgz", "-C", "/content"], log), flush=True)
    pip = [sys.executable, "-m", "pip", "install", "-q", "av", "onnxruntime", "ultralytics"]
    print("pip", run(pip, log), flush=True)
    videos = sorted(glob.glob("/content/dev/*.mp4"))
    cmd = [sys.executable, "/content/training/autolabel.py", *videos, "--out", "/content/labels-s1"]
    cmd += ["--teacher", "gdino", "--device", "cuda", "--every-ms", "400"]
    cmd += ["--student", "/content/models/checkmate-yolo11n-v6.onnx"]
    print("autolabel", run(cmd, log), flush=True)
    cmd = [sys.executable, "/content/training/sam_cutouts.py", "/content/labels-s1"]
    cmd += ["--out", "/content/cutouts-s1", "--device", "cuda"]
    print("sam", run(cmd, log), flush=True)
    tar = ["tar", "czf", "/content/out-real.tgz", "labels-s1", "cutouts-s1", "real.log"]
    print("tar", run(tar, log), flush=True)
print("exit")
