# RESUME — how to pick CHECKMATE up again (state at 18 Dec 2026, ~12:00 IST)

If a session, a chat or a Colab VM is lost, everything needed to continue is named here.
Nothing below depends on temporary folders; private data and models stay git-ignored.

## Where things are

| What | Where / name |
| --- | --- |
| Project | `~/Downloads/CHECKMATE Workspace/CHECKMATE` (its own git repo; parent folder is not a repo) |
| Branch | `night-1218` (all work); `main` = the 16 Dec baseline. No remote, nothing pushed. |
| Frozen system versions | tags `sim-frozen-v1`, `sim-frozen-v1.2`, `sim-frozen-v1.3` (current) |
| Progress log | `PROGRESS.md` (done / next / decisions / questions) |
| Results write-up | `docs/SIMULATED_RESULTS.md`, `docs/BENCHMARKS.md`, `docs/MODEL.md` |
| Review images | `private/review/` (regenerate: `.venv/bin/python tools/review_samples.py`) |

## Environments

| Env | Path | Used for |
| --- | --- | --- |
| Runtime | `CHECKMATE/.venv` (Python 3.12) | everything in `checkmate/`, tests, evaluation, ONNX/CoreML EP |
| Vision | `CHECKMATE/.vision` (Python 3.11, torch 2.15, coremltools 9, ultralytics) | MPS / Core ML benchmarks, Core ML export |
| Colab CLI | `CHECKMATE Workspace/.venv/bin/colab` (parent folder) | free T4 sessions |

## Colab (free tier, no compute units, never pay)

- Check access: `../.venv/bin/colab usage` and `../.venv/bin/colab sessions` (from `CHECKMATE/`).
  If login expired: run `Connect Colab.command` in the parent folder.
- Sessions used on 18 Dec: `cm` (v1 training), `v2`, `v2b` (lost: free tier culled an
  idle-looking kernel), `v2c` (v2 training, finished, outputs downloaded, stopped), `probe`.
  No session is running. `colab usage` may still report one assignment briefly after a stop.
- Train/monitor/fetch/stop with one script: `zsh training/colab_run.sh start|status|fetch|stop <tag>`
  (`start <tag> --assets` uses the real-photo cut-paste pack `private/assets/grocery-train.npz`,
  rebuilt by `training/make_assets.py`).

## Models (`models/`, git-ignored; verify with `shasum -a 256`)

| File | SHA-256 (first 16) | What |
| --- | --- | --- |
| `checkmate-yolo11n.onnx` | `309b718ffb12062c` | detector v1 (synthetic stills, 40 epochs on T4) |
| `checkmate-yolo11n-static.onnx` | `42f5b7465e47bf9d` | same, static 1×3×384×640 for the CoreML EP (`configs/mac-coreml.toml`) |
| `checkmate-yolo11n-int8.onnx` | `f8b8f2fbb05d19e9` | INT8 QDQ, decode head in float (`configs/cpu-int8.toml`) |
| `checkmate-yolo11n.mlpackage` / `.torchscript` / `.pt` | — | Core ML FP16, TorchScript, Ultralytics checkpoint |
| `checkmate-yolo11n-v2.onnx` | `572495a191b726cc` | detector v2: cut-paste real textures + hard negatives (25 epochs on T4) |
| `checkmate-yolo11n-v2-static.onnx` | `d450b76bf23c8616` | v2 for the CoreML EP — **recommended for real trials** (`configs/mac-coreml-v2.toml`) |
| `checkmate-yolo11n-v2.pt` | `a4ce893b3434d712` | v2 checkpoint, start here for real-frame fine-tuning |

## Data (`data/`, git-ignored; regenerate with `python -m checkmate synth`)

| Set | Seeds | Status |
| --- | --- | --- |
| `sim-v1` (fixed layout) | dev 100, test 200/201 | test used once by v1.0; now development data |
| `sim-v2` (session layouts) | dev 110, test 300/301 | test used once by v1.1; now development data |
| `sim-v3` | test 400/401 | used once by v1.2 |
| `sim-v4` | test 500/501 | used once by v1.3 — **do not tune on it** |
| next fresh split | e.g. seeds 600/601 | for the next system version |

Commands: `.venv/bin/python -m checkmate synth --out data/sim-v5 --dev-seeds --test-seeds 600 601`

## Key result folders (`private/results/`)

| Folder | Content |
| --- | --- |
| `eval-v4split-v13-modelv1` | **headline**: v1.3 on sim-v4 (scan-only, learned, oracle) |
| `eval-v3split-v12-modelv1`, `eval-v2split-modelv1`, `eval-test-frozen-v1` | earlier versions on their own locked splits |
| `eval-v2split-classical` | classical trackers on sim-v2 test |
| `diag-*` | development diagnostics (dev data only) |
| `bench-mac*.json`, `colab/out/bench_t4_extra.json`, `domain-probe.json` | benchmarks, real-photo probe |

Summarize any of them: `.venv/bin/python tools/summarize_results.py eval-v4split-v13-modelv1`

## Everyday commands (from `CHECKMATE/`)

```sh
.venv/bin/python -m unittest discover -s tests          # 68 tests
.venv/bin/python -m checkmate demo --out private/demo-x --config configs/mac-coreml.toml
.venv/bin/python -m checkmate evaluate data/sim-v4 --split test --methods scan-only,learned,oracle \
    --config configs/mac-coreml.toml --out private/results/eval-new
.venv/bin/python -m checkmate live data/sim-v4/swap_fix-s500/plan.json --source data/sim-v4/swap_fix-s500/clip.mp4 --config configs/mac-coreml.toml
```

## Open items

1. Real footage: record (docs/CAPTURE.md), label (`tools/annotator.html`), evaluate.
2. Detector domain gap: v2 halves false "package" firing on real fruit/vegetable photos and
   nearly removes false hands, but misses real hands; fine-tune `checkmate-yolo11n-v2.pt` on
   ~200 labelled real frames (`training/colab_run.sh`).
3. Full stacking (a packet completely covered by a later one) still holds the seal.
4. Physical-camera run of `checkmate live`.
