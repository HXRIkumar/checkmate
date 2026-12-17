# CHECKMATE — visual verification of scan-to-bag packing

**A barcode scan proves an item was scanned. It does not prove where the item went.** A packer
filling two orders at once can scan every product correctly and still drop one into the wrong
bag; scan counts match, the mistake ships. CHECKMATE watches the packing table with one overhead
camera and answers, for every scanned unit:

> *Did the packet that was scanned visibly end up in the bag its order expects — and if not, was
> the mistake visibly corrected before sealing?*

![CHECKMATE evidence video (SIMULATED clip)](docs/assets/demo.gif)

<sub>SIMULATED scene rendered by `checkmate.synth`; detector, tracker, binder and ledger run for
real. Boxes: packets tied to a scan (green ok · red wrong bag · gold check), dotted = hand.</sub>

> [!IMPORTANT]
> **Status — simulation-validated prototype.** Every accuracy number below comes from
> procedurally generated clips with exact labels. **No real packing footage has been evaluated
> yet.** The recording guide, annotation tool and one-command evaluation are ready for it.

## What it does

```mermaid
flowchart LR
    V[Video<br/>ms clock] --> D[YOLO11n detector<br/>packages + hands<br/>ONNX Runtime]
    D --> T[ByteTrack<br/>time-aware Kalman]
    T --> B[Scan binder<br/>identity verify + repair]
    S[Scan feed] --> B
    B --> L[Causal ledger<br/>place · remove · wrong bag · fix]
    S --> L
    L --> R[6 decision states<br/>+ evidence]
    R --> A[Alerts<br/>raise → verified clear]
    L -.-> X[(Audited run<br/>replayable)]
```

Every scanned unit ends in exactly one state, with timestamps and a reason:

| State | Meaning |
| --- | --- |
| `VERIFIED_CORRECT` | Observed release into the expected bag, still visible there |
| `CONFIRMED_WRONG_PLACEMENT` | Observed release into the other bag (or an extra unit) — alert stays open |
| `WRONG_THEN_CORRECTED` | Observed mistake **and** observed, verified fix — the original error stays in the audit trail |
| `UNSCANNED_ITEM` | A packet settled in a bag with no scan behind it |
| `SCAN_NOT_ASSOCIATED` | A scan that could not be tied to exactly one physical packet |
| `UNCERTAIN` | The camera did not see enough (hidden transfer, lost path) — **never forced into right/wrong** |

## Engineering highlights

- **Decision core kept, perception made replaceable.** The original causal, audited ledger is the
  single decision authority. The new learned path emits the same evidence stream as the classical
  tracker, so `audit`, `score` and `render` work unchanged and comparisons are like for like.
- **Detector trained on the free Colab T4** — YOLO11n fine-tuned on 4,000 domain-randomized
  synthetic stills (29.6 min), exported to ONNX / TorchScript / Core ML / INT8; the runtime needs
  only ONNX Runtime + NumPy.
- **ByteTrack written from scratch on a millisecond clock** (phone video has variable frame rate),
  class-separated two-stage association.
- **Identity that survives overlap.** Measured failure: tracker ID swaps when a carried packet
  passes over resting ones, even with perfect boxes. Fix: occlusion-aware crossing handling,
  appearance verification against the scan-time crop, Hungarian swap repair.
- **Oracle ablation** (ground-truth boxes) separates perception errors from association/decision
  errors — every fix tonight was found by tracing a failure to its layer.
- **Evaluation that cannot flatter itself:** five metric levels, Wilson 95% intervals with counts,
  locked test split by session/seed, SIMULATED vs RECORDED never pooled, an unobservable event
  answered `UNCERTAIN` scored as correct and a guess scored as wrong.
- **Tamper-evident runs:** source/plan/trace/code hashes; `audit` replays every decision from
  stored evidence.

## Results — SIMULATED locked test split

RESULTS_PLACEHOLDER

## Hardware benchmarks (detector, 3×384×640)

BENCH_PLACEHOLDER

## Quick start

```sh
# environment (Python 3.12): uv venv --python 3.12 .venv && uv pip install -r requirements-dev.txt
.venv/bin/python -m checkmate demo --out private/demo-run            # SIMULATED clip → evidence video
.venv/bin/python -m checkmate synth --out data/sim-v1                 # 30 scripted clips, dev/test by seed
.venv/bin/python -m checkmate evaluate data/sim-v1 --split test \
    --methods scan-only,spatial,appearance,learned,oracle --out private/results/eval
.venv/bin/python -m checkmate analyse PLAN.json VIDEO.mp4 --config configs/default.toml --out private/results/run1
.venv/bin/python -m checkmate audit private/results/run1 --source VIDEO.mp4
.venv/bin/python -m checkmate render private/results/run1 VIDEO.mp4 --out private/results/run1.mp4
.venv/bin/python -m checkmate bench models/checkmate-yolo11n.onnx --out private/results/bench.json
.venv/bin/python -m unittest discover -s tests                        # 60 tests
```

Real footage: follow [docs/CAPTURE.md](docs/CAPTURE.md), label with
[`tools/annotator.html`](docs/ANNOTATE.md) (offline, keyboard-driven, validates against the
scorer), then run `evaluate` on the folder. Models are git-ignored; see
[docs/MODEL.md](docs/MODEL.md) to reproduce them on a free Colab T4.

## Limitations (read before trusting a number)

- **Simulated evidence only.** The detector was trained and tested on synthetic scenes from the
  same generator family; a real-footage domain gap is expected and unmeasured.
- **One overhead view cannot see depth.** Release is inferred from hand clearance + stillness
  inside the bag opening. Opaque bags that swallow a packet only show the crossing of the opening.
  See [docs/OBSERVABILITY.md](docs/OBSERVABILITY.md).
- **Identical packets** can only be told apart by an unbroken track; appearance repair cannot
  separate true lookalikes.
- **Small samples.** 20 test clips from 2 simulated sessions: intervals are wide and clips within a
  session are correlated. Treat results as feasibility evidence, not generalization.
- Scan input is a structured event file, not scanner hardware; there is no live-camera loop yet.

## Repository map

| Path | What |
| --- | --- |
| `checkmate/` | Library and CLI (`python -m checkmate …`) — see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) |
| `configs/default.toml` | Every tunable; its digest is stored in each run |
| `training/` | Colab T4 training/export/benchmark script, Core ML export, Mac torch benchmarks |
| `tools/annotator.html` | Offline labelling tool for real recordings |
| `tests/` | Unit, integration and end-to-end tests (incl. audit replay of a simulated clip) |
| `docs/` | [Assessment](docs/ASSESSMENT.md) · [Architecture](docs/ARCHITECTURE.md) · [Observability](docs/OBSERVABILITY.md) · [Model](docs/MODEL.md) · [Benchmarks](docs/BENCHMARKS.md) · [Simulated results](docs/SIMULATED_RESULTS.md) · [Capture](docs/CAPTURE.md) · [Evaluate](docs/EVALUATE.md) · [Classical baseline](docs/BASELINE.md) |
| `PROGRESS.md` | Work log, decisions and open questions |

Private recordings, labels, models and results live under `private/`, `data/` and `models/`
and are never committed.
