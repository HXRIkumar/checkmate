"""Colab cell: build the real-camera dataset from the auto-labels and fine-tune one round.

Needs /content/labels-s1 and /content/cutouts-s1 (training/colab_cell_real.py) and uploads:
/content/train-code.tgz (training/{audit_labels,train_real,real_composites}.py),
/content/regions.json (session-1 zones and pad) and /content/base.pt (start weights).
Settings come from /content/round.json, e.g.
{"tag": "r2", "train": ["/content/real-s1/train", "/content/comps-r2"], "composites": 2000}
("composites": N builds N copy-paste composites from the training split first).
Run `colab exec -s cm-real --timeout 0 -f training/colab_cell_train_real.py`; outputs in
/content/out-<tag>.tgz. Validation clips never reach training or the composites.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

VAL_CLIPS = ["s1-clean-2", "s1-two-at-once", "s1-hover"]


def run(cmd, log):
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd="/content")
    while p.poll() is None:
        time.sleep(30)
        print("alive", time.strftime("%H:%M:%S"), flush=True)
    return p.returncode


cfg = json.loads(Path("/content/round.json").read_text())
tag = cfg["tag"]
with open(f"/content/train-{tag}.log", "w") as log:
    print(
        "untar", run(["tar", "xzf", "/content/train-code.tgz", "-C", "/content"], log), flush=True
    )
    audit = [sys.executable, "/content/training/audit_labels.py", "/content/labels-s1"]
    audit += ["--cutouts", "/content/cutouts-s1", "--regions", "/content/regions.json"]
    audit += ["--val-clips", *VAL_CLIPS, "--out", "/content/real-s1"]
    if cfg.get("reject"):
        audit += ["--reject", cfg["reject"]]
    if not Path("/content/real-s1/audit.json").is_file() or cfg.get("reaudit"):
        print("audit", run(audit, log), flush=True)
    if cfg.get("composites") and not Path(f"/content/comps-{tag}").is_dir():
        comps = [sys.executable, "/content/training/real_composites.py", "/content/real-s1/train"]
        comps += ["/content/cutouts-s1", "--index", "/content/real-s1/cutouts.json"]
        comps += ["--n", str(cfg["composites"]), "--seed", str(cfg.get("seed", 0))]
        comps += ["--out", f"/content/comps-{tag}"]
        print("composites", run(comps, log), flush=True)
    base = cfg.get("base", "/content/base.pt")
    train = [sys.executable, "/content/training/train_real.py", "--model", base]
    train += ["--train", *cfg["train"], "--val", "/content/real-s1/val"]
    train += ["--epochs", str(cfg.get("epochs", 40)), "--tag", tag]
    print("train", run(train, log), flush=True)
    tar = ["tar", "czf", f"/content/out-{tag}.tgz", f"out-{tag}", f"train-{tag}.log"]
    print("tar", run(tar, log), flush=True)
print("exit")
