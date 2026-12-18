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
  appearance verification against the scan-time crop, Hungarian swap repair among packets
  that overlapped (fired on dev clips with perfect boxes; re-links are checked against ground
  truth in every evaluation).
- **Oracle ablation** (ground-truth boxes) separates perception errors from association/decision
  errors — every fix tonight was found by tracing a failure to its layer.
- **Evaluation that cannot flatter itself:** five metric levels, Wilson 95% intervals with counts,
  locked test split by session/seed, SIMULATED vs RECORDED never pooled, an unobservable event
  answered `UNCERTAIN` scored as correct and a guess scored as wrong.
- **Tamper-evident runs:** source/plan/trace/code hashes; `audit` replays every ledger state from
  stored evidence.

## Results — SIMULATED locked test split

20 clips from 2 simulated sessions never used during development (117 labelled units, 18 wrong
placements, 16 clean orders). System frozen and tagged (`sim-frozen-v1`) before the run.
Brackets: Wilson 95% intervals. Full tables, protocol and failure analysis:
[docs/SIMULATED_RESULTS.md](docs/SIMULATED_RESULTS.md).

| Method (same clips, labels, rules) | Wrong-placement recall | Alert precision | Clean orders with a false alert | Corrections recognised | Unit decisions matching labels |
| --- | --- | --- | --- | --- | --- |
| Scan-only (counts) | 0/18 | — | — | — | CLASSICAL_SCANONLY_README |
| Classical baseline (foreground + SIFT) | CLASSICAL_APPEAR_README |
| **Learned (YOLO11n + ByteTrack + binder)** | **16/18** [67–97%] | **16/16** [81–100%] | **0/16** | 6/10 | **100/116** [79–91%] |
| Oracle boxes (perception upper bound) | 15/18 | 15/15 | 0/16 | 7/10 | 99/116 |

- **Never reported a wrong placement as correct**; never showed "verified" while a labelled error
  was open. Every non-matching decision is an abstention or a correction that was made but not
  seen (alert stays open — the safe direction).
- The two missed wrong placements are the deliberately **hidden** releases: unobservable by
  construction, answered with a check.
- **Scan → packet association 114/114.** Frame level: package P/R 99.9%/99.6%, IDF1 0.975,
  MOTA 0.990.
- **Learned ≈ oracle** ⇒ on simulated data perception is not the bottleneck; the weakest link is
  recognising corrections when a packet is picked up beside others (6/10) and small packets
  engulfed by a hand.

## Hardware benchmarks

Detector at 3×384×640, batch 1 (full tables, conditions and caveats:
[docs/BENCHMARKS.md](docs/BENCHMARKS.md)):

| Device | Backend | p50 latency | Throughput |
| --- | --- | ---: | ---: |
| **Apple M4 Neural Engine** | Core ML FP16 | **1.79 ms** | 559 img/s |
| Apple M4 | ONNX Runtime + CoreML EP, static shape | 5.1 ms | 195 img/s |
| Apple M4 GPU | PyTorch MPS FP16 | 12.2 ms | 82 img/s (261 at batch 8) |
| Apple M4 CPU | ONNX Runtime FP32 / INT8 | 24–64 ms (load-dependent) | INT8 2.3× FP32 at batch 8 |
| Tesla T4 (Colab free) | ONNX Runtime CUDA FP32 | 4.0 ms | 249 img/s (PyTorch FP16 b32: 749) |

**End to end on the MacBook (decode → detector → ByteTrack → binder → ledger): 71 FPS, mean
latency 11 ms, worst-clip p95 19 ms**, with decisions identical to the FP32 CPU path. Findings
worth keeping: pinning ONNX shapes made the CoreML EP 7× faster; naive INT8 destroyed every
detection (YOLO's concatenated box/score head) until the decode tail was kept in float; for a
live camera, batching only adds latency.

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
