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
> **Status — decision system validated in simulation; perception measured on real photos.**
> End-to-end packing accuracy comes from procedurally generated clips with exact labels.
> The detectors are additionally measured on **real held-out photos** (overhead retail products,
> hands of unseen people). **No real packing footage has been evaluated yet**; the recording
> plan, model-assisted labelling and one-command evaluation are ready for it.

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
- **Real-data detector work on a free T4, every step measured:** six detector versions; real
  hands of held-out people 69 → 448/502 and real overhead products 672 → 2,816/2,898 (both ~98–99%
  precision), after diagnosing a context gap and two partial-label shortcuts ("real photo ⇒ no
  packet", "real packet photo ⇒ no hand") and fixing each with a one-variable ablation.
- **Architecture study on identical data:** YOLO11n vs YOLO26n (NMS-free family) vs RF-DETR
  Nano (DINOv2 backbone, Apache 2.0). RF-DETR is the most accurate on real data (hands of unseen
  people 448 → 494 of 502) but ~25× slower on a laptop, so it serves offline analysis while YOLO
  runs the 30 fps loop — a measured trade-off, not a default.
- **Foundation models as teachers, not runtime:** zero-shot Grounding DINO labels new footage
  (AP50 0.991 products / 0.975 hands on real held-out data, no training); the 2.6M-parameter
  student cross-checks it, disagreements go first to an offline box-review page, and only
  reviewed frames are used for fine-tuning ([MODEL.md](docs/MODEL.md), [ANNOTATE.md](docs/ANNOTATE.md)).
- **Oracle ablation** (ground-truth boxes) separates perception errors from association/decision
  errors — every fix was found by tracing a failure to its layer, on development data only.
- **Observed vs inferred, explicitly.** A packet hidden inside the hand that carries it is linked
  through the hand as *inferred* evidence: it can keep an identity alive but can never place or
  remove anything, and decisions that relied on it say so.
- **An independent adversarial review** of the code and claims was run and acted on (scoring of
  hidden events, seal outcome, unit pairing, false unscanned alarms, unbacked numbers).
- **Evaluation that cannot flatter itself:** five metric levels, Wilson 95% intervals with counts,
  locked test split by session/seed, SIMULATED vs RECORDED never pooled, an unobservable event
  answered `UNCERTAIN` scored as correct and a guess scored as wrong.
- **Tamper-evident runs:** source/plan/trace/code hashes; `audit` replays every ledger state from
  stored evidence.

## Results — SIMULATED, locked test splits

Each system version was frozen and run **once** on a split it had never seen (new sessions,
new bag/pad geometry). The scorer counts a hidden event as correct only when answered
UNCERTAIN, and every decisive wrong state as a failure. Brackets are Wilson 95% intervals.
Protocol, history and failure analysis: [docs/SIMULATED_RESULTS.md](docs/SIMULATED_RESULTS.md).

**System v1.3 on sim-v4** (20 clips, 2 sessions, 117 units, 18 wrong placements):

| Method (same clips, labels, rules) | Wrong clips blocked | Correct clips released | Units decided correctly | Decided wrongly | Corrections recognised |
| --- | --- | --- | --- | --- | --- |
| Scan-only (counts) | **0/8** | 10/12 | 94/116 | 20/116 | 0/10 |
| Classical foreground + SIFT ¹ | 8/8 | 0/12 | 2/116 | 0/116 | 0/10 |
| **Learned v1.3** | **8/8** [68–100%] | **9/12** [47–91%] | **113/116** [93–99%] | **2/116** | **8/10** |
| Oracle boxes (perception upper bound) | 8/8 | 10/12 | 111/116 | 4/117 | 9/10 |

¹ measured on the sim-v2 test split (same protocol): it abstains on 112/114 units.

- **No wrong placement was ever decided "correct"** and no frame ever showed "verified" while a
  labelled error was open — on all four locked splits. The 3 non-matching units are one
  abstention and two corrections that were made but not seen (the alert stays open).
- Wrong-placement alerts: recall 16/18 (both misses are the deliberately **hidden** releases,
  answered UNCERTAIN), precision 16/16, 0/16 clean orders with a false alert, median 533 ms from
  release to alert (incl. the 400 ms stillness dwell).
- Scan → packet association 114/114; identity re-links checked against ground truth 11/11;
  frame level: package P/R 99.9% / 99.8%, MOTA 0.994, IDF1 0.972.
- **The honest history:** v1.0 looked fine on a fixed-geometry test split, but the first split
  with new session layouts released only 2/12 correct clips. Perfect boxes (oracle) failed the
  same way, which located the problem in association, not detection. Two measured fixes later
  (v1.2, v1.3), each confirmed on a fresh split: 9/12.

## Perception on REAL held-out photos

The packing simulator cannot tell whether a detector works on real images, so every detector
is also scored on two real benchmarks it never trained on: 400 overhead checkout scenes (2,898
real products, RPC validation split) and 400 photos of 220 people whose hands never appeared in
training (502 hands, HaGRID). Same AP50 code for every model (`training/teacher_probe.py`).

| Detector | Size · licence | Real products AP50 · found | Real hands AP50 · found | Mac M4 per frame |
| --- | --- | ---: | ---: | ---: |
| v1 (synthetic only) | 2.6M · AGPL | — · 1,758/2,898 | — · 69/502 | 2.9 ms |
| v5 (+ real hand photos) | 2.6M · AGPL | 0.442 · 672 | 0.970 · 449 | 2.9 ms |
| v6 (+ real overhead products) | 2.6M · AGPL | 0.992 · 2,816 | 0.962 · 448 | 2.9 ms |
| YOLO26n, v6 data | 2.4M · AGPL | 0.992 · 2,825 | 0.959 · 448 | 2.7 ms |
| **RF-DETR Nano, v6 data** | 30M · Apache 2.0 | **0.996 · 2,860** | **0.992 · 494** | 72 ms (CPU) |
| Grounding DINO base, **zero-shot** | large · Apache 2.0 | 0.991 · — | 0.975 · — | ~2.5 s (MPS) |

"found" = recall at confidence 0.5, IoU 0.5 (precision 98–99% for v6, YOLO26n and RF-DETR).
Caveats: the RPC scenes are new, but the 200 products and the counter also appear in training;
RPC is licensed non-commercial (CC BY-NC-SA 4.0), so models trained with it are too.
RF-DETR's better boxes did **not** give better packing decisions in simulation (6/12 correct
orders released vs 9-10 for YOLO): the tracker and binder were tuned on YOLO's scores, so
swapping the detector needs re-tuning — measured, not assumed. Full
history, including the two partial-label shortcuts that v4 → v6 fixed: [docs/MODEL.md](docs/MODEL.md).

**From new footage to a fine-tuned model without drawing boxes from scratch:**

```mermaid
flowchart LR
    R[Recordings<br/>session 1] --> F[Frame sampler<br/>skip near-duplicates]
    F --> G[Grounding DINO<br/>zero-shot teacher]
    F --> S[Current student<br/>YOLO / RF-DETR]
    G --> Q{Agree?}
    S --> Q
    Q -- disagree first --> H[Box review page<br/>tools/box_review.html]
    Q -- agree --> H
    H --> A[Accepted frames only] --> T[Fine-tune on Colab T4] --> E[Locked evaluation<br/>on session 2]
```

## Hardware benchmarks

Detector at 3×384×640, batch 1 (full tables, conditions and caveats:
[docs/BENCHMARKS.md](docs/BENCHMARKS.md)):

| Device | Backend | p50 latency | Throughput |
| --- | --- | ---: | ---: |
| **Apple M4 Neural Engine** | Core ML FP16 | **1.79 ms** | 559 img/s |
| Apple M4 | ONNX Runtime + CoreML EP, static shape | 5.1 ms | 195 img/s |
| Apple M4 GPU | PyTorch MPS FP16 | 16.3 ms | 61 img/s (307 at batch 8) |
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
.venv/bin/python -m unittest discover -s tests                        # 68 tests
```

Real footage: follow [docs/CAPTURE.md](docs/CAPTURE.md), label with
[`tools/annotator.html`](docs/ANNOTATE.md) (offline, keyboard-driven, validates against the
scorer), then run `evaluate` on the folder. Models are git-ignored; see
[docs/MODEL.md](docs/MODEL.md) to reproduce them on a free Colab T4.

## Limitations (read before trusting a number)

- **Simulated packing, real-photo probes.** Six detector versions were measured on real
  photos ([MODEL.md](docs/MODEL.md)). The recommended v6 finds 2,816/2,898 real products in
  held-out overhead checkout scenes (99% precision) and 448/502 real hands of held-out people
  (98%) — but the products and counter are the ones it trained on, close-up hand-held items are
  still weak, and v6 weights are non-commercial (RPC licence). The end-to-end packing decision is
  measured on simulated clips only; real packing footage is needed before any real claim.
- **One overhead view cannot see depth.** Release is inferred from hand clearance + stillness
  inside the bag opening. Opaque bags that swallow a packet only show the crossing of the opening.
  See [docs/OBSERVABILITY.md](docs/OBSERVABILITY.md).
- **Identical packets** can only be told apart by an unbroken track; appearance repair cannot
  separate true lookalikes.
- **Small samples.** Each locked split has 20 clips from 2 simulated sessions: intervals are wide
  and clips within a session are correlated. Treat results as feasibility evidence.
- **Full stacking.** A packet completely covered by a later one is not visible, so its order cannot
  be verified at the end (the system holds the seal rather than assume it is still there).
- **Inferred carry is a judgement call.** A packet hidden in the carrying hand is linked through
  the hand; a sleight of hand that swaps packets inside a fist would not be seen. Such decisions
  are marked `inferred_carry_ms` so they can be audited or disabled (`carry_ms = 0`).
- Scan input is a structured event file, not scanner hardware. `checkmate live` runs on a camera
  or a paced file, but has not been measured with a physical camera.

## Repository map

| Path | What |
| --- | --- |
| `checkmate/` | Library and CLI (`python -m checkmate …`) — see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) |
| `configs/default.toml` | Every tunable; its digest is stored in each run |
| `training/` | Colab T4 training/export/benchmark script, Core ML export, Mac torch benchmarks |
| `tools/annotator.html` | Offline event labelling (scans, placements) for real recordings |
| `tools/box_review.html` | Offline review/correction of machine box labels, disagreement-first |
| `training/teachers.py`, `autolabel.py`, `apply_review.py` | Zero-shot teachers, auto-labelling, reviewed-set export |
| `training/*_probe.py` | Real held-out benchmarks (overhead products, hands, grocery photos) |
| `tests/` | Unit, integration and end-to-end tests (incl. audit replay of a simulated clip) |
| `docs/` | [Assessment](docs/ASSESSMENT.md) · [Architecture](docs/ARCHITECTURE.md) · [Observability](docs/OBSERVABILITY.md) · [Model](docs/MODEL.md) · [Benchmarks](docs/BENCHMARKS.md) · [Simulated results](docs/SIMULATED_RESULTS.md) · [Recording plan](docs/RECORDING_PLAN.md) · [Capture](docs/CAPTURE.md) · [Annotate](docs/ANNOTATE.md) · [Evaluate](docs/EVALUATE.md) · [Classical baseline](docs/BASELINE.md) |
| `PROGRESS.md` | Work log, decisions and open questions |

Private recordings, labels, models and results live under `private/`, `data/` and `models/`
and are never committed.
