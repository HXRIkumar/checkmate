# RESUME — how to pick CHECKMATE up again (updated 19 Dec 2026, 22:30 IST)

If a session, a chat or a Colab VM is lost, everything needed to continue is named here.
Nothing below depends on temporary folders; private data and models stay git-ignored.

## Where things are

| What | Where / name |
| --- | --- |
| Project | `~/Downloads/CHECKMATE Workspace/CHECKMATE` (its own git repo; parent folder is not a repo) |
| Branch | `night-1218` (all work); `main` = the 16 Dec baseline. Remote: private GitHub repo, `night-1218` pushed. |
| Frozen system versions | tags `sim-frozen-v1`, `sim-frozen-v1.2`, `sim-frozen-v1.3`; real footage: `real-frozen-v1` (locked test), `real-frozen-v2` (current) |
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
  idle-looking kernel), `v2c` (v2 training), `cm-v3` (HaGRID processing + v3 training via
  `training/colab_run.sh`), `cm-v4`, `cm-v5` (`training/colab_cell_v4.py` / `_v5.py`: download
  HaGRID, export real photos of training people, train), `probe`. All finished, outputs
  downloaded to `private/colab/out-*`, sessions stopped.
- Session `cm-v6` (18 Dec afternoon): `training/colab_cell_v6.py` = v5 recipe + 3,000 RPC
  overhead checkout images (test split) with pasted real hands. Finished, fetched to
  `private/colab/out-v6`, installed, session stopped.
- Session `cm-teach` (18 Dec evening): zero-shot teacher benchmark (`training/colab_cell_teachers.py`)
  and an auto-label test; results in `private/results/teacher-probe.json`; stopped.
- Session `cm-arch` (18-19 Dec night), now **stopped**; history kept below.
- **No Colab session is running** (19 Dec ~00:45 IST). Waiting for Hari's footage.
- Earlier note on `cm-arch`: YOLO26n finished (fetched to
  `private/colab/out-arch`, installed). RF-DETR Nano is training there with
  `training/colab_cell_rfdetr.py` (log `/content/train-rfdetr.log`, outputs
  `/content/out-rfdetr`, ~9-10 min per epoch, 12 epochs planned, ends ~01:00 IST). The epoch-3
  checkpoint was exported (`training/rfdetr_export.py /content/rfdetr-ep3.pth --out
  /content/rfdetr-ep3`, absolute path required) and installed as
  `models/checkmate-rfdetr-nano-ep3.onnx` (+ `.classes.json`, sha `ca0526e664f47adf`). To finish:
  export `/content/out-rfdetr/checkpoint_best_ema.pth` the same way, re-run the probes, then
  `colab stop -s cm-arch`. Do not connect a GPU runtime in the browser meanwhile: the free tier
  gives one GPU at a time. Check with
  `colab ssh -s cm-arch -i private/colab/key -- tail -c 400 /content/train-arch.log`; fetch with
  `tar` + `colab download` as in `training/colab_run.sh fetch`, then stop the session.
- Free-tier T4 allocation can fail with HTTP 503 after a long day of use; it came back within
  about an hour. `.vision/` (PyTorch MPS + transformers) can run the teachers on the Mac instead.
- Real overhead benchmark data: `private/research/rpc/validation-00000-of-00003.parquet`
  (RPC validation shard, 316 MB, from huggingface.co/datasets/benjamintli/retail-product-checkout;
  CC BY-NC-SA 4.0). Needs `pyarrow` in `.venv` (installed with `uv pip`).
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
| `checkmate-yolo11n-v2.pt` | `a4ce893b3434d712` | v2 checkpoint |
| `checkmate-yolo11n-v3.onnx` / `-v3-static.onnx` | `0990c4cbaabd9c36` / `bd05793250a5b588` | detector v3: real HaGRID hands + real distractors (`configs/mac-coreml-v3.toml`) |
| `checkmate-yolo11n-v3.pt` | `c323c74163fb696d` | v3 checkpoint |
| `checkmate-yolo11n-v4*.onnx`, `.pt` | `06e1b660fba5cd8d` (onnx) | v4: + 3,000 real HaGRID photos (hands only) — package shortcut |
| `checkmate-yolo11n-v5.onnx` / `-v5-static.onnx` / `.pt` | `9ec2f972123daa19` / `da452023126be367` / `aa5a51861d2511ed` | v5: v4 + pasted labelled packets (no non-commercial data); `configs/mac-coreml-v5.toml` |
| `checkmate-yolo11n-v6.onnx` / `-v6-static.onnx` / `.pt` | `1ff6994203744fb3` / `6bc9d900a6dbcb5c` / `1d3569598e0ec241` | **v6 (recommended, non-commercial: RPC licence)**: v5 + RPC overhead images with pasted hands; `configs/mac-coreml-v6.toml`; start fine-tuning from `.pt` |
| `checkmate-yolo26n.onnx` / `-static.onnx` / `.pt` | `7d7ca3a77d9aacce` / `069bbef1d504d177` / `16cff88db3a0f971` | YOLO26n on exactly the v6 data (architecture study; ties v6); `configs/mac-coreml-yolo26n.toml` |
| `checkmate-yolo11n-r5.onnx` / `-static` / `.pt` | `55a29884cb8f5ff4` / `7afc752901348e56` / `e63613c36ff9abdd` | **R5, the frozen real-v1 detector** (v6 + 783 real frames, repaired labels); `configs/real-v1.toml` |
| `checkmate-yolo11n-r1/r2/r4*` | r1 `63df7cfa5f0d100e`, r2 `5d7f60441e189019`, r4 `56b36599aa571df7` (onnx) | earlier real rounds (docs/REAL_RESULTS.md) |
| `dinov2-small-lean.onnx` | `47ceba4eeafaa9f7` | product recognition for `configs/real-v2.toml`: same numbers, faster (`training/export_dinov2.py`) |
| `dinov2-small.onnx` | - | product recognition, exported by `training/export_dinov2.py` from `private/research/dinov2-small` |
| `checkmate-rfdetr-nano.onnx` (+ `.classes.json`) | `55dbd15f2bf6a4ad` | RF-DETR Nano, v6 data, best EMA after 7 epochs: most accurate on real data, 72 ms/frame on the Mac CPU; `configs/mac-cpu-rfdetr.toml` (points at the epoch-3 file `checkmate-rfdetr-nano-ep3.onnx`, `ca0526e664f47adf`, used for the simulated packing run) |

## Data (`data/`, git-ignored; regenerate with `python -m checkmate synth`)

| Set | Seeds | Status |
| --- | --- | --- |
| `sim-v1` (fixed layout) | dev 100, test 200/201 | test used once by v1.0; now development data |
| `sim-v2` (session layouts) | dev 110, test 300/301 | test used once by v1.1; now development data |
| `sim-v3` | test 400/401 | used once by v1.2 |
| `sim-v4` | test 500/501 | v1.3 locked result; also v1-vs-v2 detector comparison |
| `sim-v5` | test 600/601 | v1–v5 detector comparison (system v1.3) |
| next fresh split | e.g. seeds 700/701 | for the next system or model version |

Real-photo assets (`private/assets/`): `grocery-train.npz` (Grocery Store Dataset train crops),
`hagrid-hands-train.npz` (3,001 hand crops, training people), `hagrid-eval-heldout.npz` (400
photos / 502 hands, held-out people), `v3-train.npz` (hands + distractors). Rebuild with
`training/make_assets.py` and `training/make_hand_assets.py` (the latter on Colab: 1 GB zip).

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
.venv/bin/python -m unittest discover -s tests          # 86 tests
.venv/bin/python -m checkmate demo --out private/demo-x --config configs/mac-coreml.toml
.venv/bin/python -m checkmate evaluate data/sim-v4 --split test --methods scan-only,learned,oracle \
    --config configs/mac-coreml.toml --out private/results/eval-new
.venv/bin/python -m checkmate live data/sim-v4/swap_fix-s500/plan.json --source data/sim-v4/swap_fix-s500/clip.mp4 --config configs/mac-coreml.toml
```

## Open items

1. Real footage: done for one station (docs/REAL_RESULTS.md); new clips needed for a fresh test of real-v2.
2. Detector: v6 finds 2,816/2,898 real overhead products (RPC held-out scenes) and 448/502 real
   hands; fine-tune `checkmate-yolo11n-v6.pt` on ~200 labelled frames from the real camera
   (packets and hands) and re-run `training/rpc_probe.py`, `hand_probe.py`, `domain_probe.py`.
3. Full stacking (a packet completely covered by a later one) still holds the seal.
4. Physical-camera run of `checkmate live`.
