#!/bin/zsh
# Train the detector on a free Colab T4 from this Mac. Usage (from CHECKMATE/):
#   zsh training/colab_run.sh start  v3 [--assets]   # session, upload, start training (blocking cell)
#     ASSETS=private/assets/v3-train.npz zsh training/colab_run.sh start v3 --assets   # other pack
#   zsh training/colab_run.sh status v3              # progress over SSH (does not touch the kernel)
#   zsh training/colab_run.sh fetch  v3              # download /content/out-<tag> into private/colab/<tag>
#   zsh training/colab_run.sh stop   v3              # release the VM (saves free GPU quota)
#
# Lessons from 18 Dec: (1) a training process started detached from the kernel lets the runtime
# look idle and the free tier culls it after ~10-20 min, so `start` runs it inside a busy cell;
# (2) `colab exec` gives up after 30 s of silence unless --timeout is raised; (3) a second exec
# queues behind a busy cell, so `status` uses SSH with a throwaway key (not ~/.ssh).
set -u
ACTION=$1; TAG=$2; WITH_ASSETS=${3:-}
HERE=${0:A:h}/..
COLAB="$HERE/../.venv/bin/colab"          # the CLI lives in the parent workspace environment
KEY="$HERE/private/colab/key"             # throwaway SSH key, git-ignored
SESSION="cm-$TAG"
ASSETS=${ASSETS:-$HERE/private/assets/grocery-train.npz}
mkdir -p "$HERE/private/colab"
[[ -f $KEY ]] || ssh-keygen -q -t ed25519 -N "" -C checkmate-colab -f "$KEY"

case $ACTION in
start)
  $COLAB sessions 2>/dev/null | grep -q "\[$SESSION\]" || $COLAB new -s $SESSION --gpu T4 || exit 1
  echo "import os; os.makedirs('/content/checkmate', exist_ok=True)" | $COLAB exec -s $SESSION
  printf '"""remote copy"""\n' > "$HERE/private/colab/__init__.py"
  $COLAB upload -s $SESSION "$HERE/private/colab/__init__.py" /content/checkmate/__init__.py
  $COLAB upload -s $SESSION "$HERE/checkmate/synth.py" /content/checkmate/synth.py
  $COLAB upload -s $SESSION "$HERE/checkmate/schema.py" /content/checkmate/schema.py
  $COLAB upload -s $SESSION "$HERE/training/colab_train.py" /content/colab_train.py
  EXTRA=""
  if [[ -n $WITH_ASSETS ]]; then
    $COLAB upload -s $SESSION "$ASSETS" /content/assets.npz
    EXTRA=', "--assets", "/content/assets.npz"'
  fi
  cat > "$HERE/private/colab/cell.py" <<EOF
import subprocess, sys, time
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics", "onnx", "onnxslim"])
with open("/content/train-$TAG.log", "w") as log:
    p = subprocess.Popen([sys.executable, "/content/colab_train.py", "--epochs", "25", "--tag", "$TAG",
                          "--no-bench"$EXTRA], stdout=log, stderr=subprocess.STDOUT, cwd="/content")
    while p.poll() is None:
        time.sleep(30)
        print("alive", time.strftime("%H:%M:%S"), flush=True)
print("exit", p.returncode)
EOF
  # Keep this running (e.g. in its own terminal): the busy cell is what keeps the VM alive.
  $COLAB exec -s $SESSION --timeout 0 -f "$HERE/private/colab/cell.py"
  ;;
status)
  $COLAB ssh -s $SESSION -i "$KEY" -- \
    "wc -l < /content/runs/det-$TAG/results.csv 2>/dev/null; ls /content/out-$TAG 2>/dev/null; tail -c 300 /content/train-$TAG.log | tr '\r' '\n' | tail -1"
  ;;
fetch)
  echo "import subprocess; subprocess.run('cd /content && tar czf out-$TAG.tgz out-$TAG', shell=True)" | $COLAB exec -s $SESSION
  $COLAB download -s $SESSION /content/out-$TAG.tgz "$HERE/private/colab/out-$TAG.tgz" && \
    tar xzf "$HERE/private/colab/out-$TAG.tgz" -C "$HERE/private/colab"
  ;;
stop)
  $COLAB stop -s $SESSION
  ;;
esac
