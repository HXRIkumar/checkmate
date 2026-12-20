# CHECKMATE — visual verification of scan-to-bag packing

**A barcode scan proves an item was scanned. It does not prove where the item went.** A packer
filling two orders at once can scan every product correctly and still drop one into the wrong
box; scan counts match, the mistake ships. CHECKMATE watches the packing table with one overhead
camera and answers, for every scanned item:

> *Did the product that was scanned visibly end up in the box its order expects — and if not, was
> the mistake visibly corrected before sealing?*

![Real test clip: two products go into the wrong boxes, the alarm names them, both fixes are verified](docs/assets/demo-real.gif)

<sub>**Real footage, locked test clip** (never used for training or tuning). Green = the right
product in the right box, red = wrong box, gold = check, dotted = hand. Evidence video rendered
from an audited run by `checkmate render`.</sub>

> [!IMPORTANT]
> **Status — works on real footage from one packing station; not yet shown across stores.**
> On a locked test session it had never seen (6 clips, 31 items), it decided **28/31 items
> correctly**, caught **3/3** products put in the wrong box (the simulator-tuned version: 0/3)
> and verified both corrections, with no wrong-box alarm on a correct order.
> One table, one packer, seven products, and labels made by AI agents (two independent passes
> agreed on all 65 test events). Details and limits: [docs/REAL_RESULTS.md](docs/REAL_RESULTS.md).

## Results on real footage

Locked test, run once ([full report](docs/REAL_RESULTS.md)). Scan counting is what most packing
desks rely on today; "before" is this project's system as tuned in simulation.

| 6 test clips, 31 items | Scan counts only | Before (simulator-tuned) | **CHECKMATE, real-v1** |
| --- | ---: | ---: | ---: |
| Items decided correctly | 27/31 | 1/31 | **28/31** |
| Products in the wrong box, caught | 0/3 | 0/3 | **3/3** |
| Corrections recognised and verified | 0/2 | 0/2 | **2/2** |
| Wrongly packed clips blocked | 1/3 | 3/3 ¹ | **3/3** |
| Correctly packed clips released | 3/3 | 0/3 | **2/3** |
| Clean orders with a wrong-box alarm | - | 0/5 | **0/5** |
| Product on the scan pad named correctly (1 photo each) | - | - | **30/30** |
| Alarm after the mistake (median) | - | - | **433 ms** |

¹ it blocked every clip, right or wrong. The one correct order held back by real-v1 was a false
"unscanned item" alarm: the sticky-note pack was detected in two parts.

**Since then: real-v2** fixes the errors left on the practice clips (55/55 items, 6/6 correct orders
released) and runs at 42.8 fps instead of 29.3. Run on the same test clips as a *second look*, it decided
30/31 items correctly; one correct order is still held back by the same false alarm. Those clips had
been used before, so the locked 28/31 remains the result to quote.

How the test was kept honest: the phone was taken down and re-mounted for the test session; its
labels were written twice, independently, and their hashes committed **before any model saw those
clips** ([docs/REAL_FOOTAGE.md](docs/REAL_FOOTAGE.md)); every design decision used the practice
session only; the frozen system ran on the test clips exactly once.

**What moved it, on the 10 practice clips** (same 55 scanned items throughout):

| Step | Items decided correctly | Correct orders released |
| --- | ---: | ---: |
| Detector and logic tuned in simulation | 0/55 | 0/7 |
| Detector fine-tuned on 783 auto-labelled real frames | 11/55 | 0/7 |
| A product hidden in the hand is followed to where the hand lets go | 24/55 | 0/7 |
| Identity = which catalogue product (DINOv2, one photo each) | 29/55 | 0/7 |
| Recognising the product re-links its path after the carry | 48/55 | 4/7 |
| A track that silently jumped to another product is let go | 53/55 | 4/6 ¹ |
| Recognised packets link at once; alarms only for unaccounted items; labels repaired (real-v1) | 54/55 | 5/6 |
| One box per split pack; stolen tracks released while packets touch (real-v2) | **55/55** | **6/6** |

¹ from here an item that was never scanned counts as an error the system must flag, so one clip
moved from "correct" to "must be blocked".

## How it works

```mermaid
flowchart LR
    V[Overhead video<br/>ms clock] --> D[YOLO11n<br/>products + hands<br/>fine-tuned on real frames]
    D --> T[ByteTrack<br/>from scratch]
    T --> B[Scan binder<br/>hand-off + identity]
    P[(Product photos<br/>1 per product)] --> E[DINOv2<br/>which product?]
    E --> B
    S[Scan feed] --> B
    B --> L[Causal ledger<br/>place · remove · wrong box · fix]
    L --> R[6 decision states<br/>+ evidence]
    R --> A[Alarms<br/>raise → verified clear]
    L -.-> X[(Audited run<br/>replayable)]
```

Every scanned item ends in exactly one state, with timestamps and a reason:

| State | Meaning |
| --- | --- |
| `VERIFIED_CORRECT` | Seen released into its own box, still there |
| `CONFIRMED_WRONG_PLACEMENT` | Seen released into the other box — the alarm stays open |
| `WRONG_THEN_CORRECTED` | The mistake **and** its fix were both seen; the error stays in the audit trail |
| `UNSCANNED_ITEM` | A product settled in a box with no scan behind it (named from the catalogue) |
| `SCAN_NOT_ASSOCIATED` | A scan that could not be tied to exactly one product |
| `UNCERTAIN` | The camera did not see enough — **never forced into right or wrong** |

## From phone footage to a working system

```mermaid
flowchart LR
    R[Practice clips] --> G[Grounding DINO<br/>zero-shot labels]
    G --> X[Cross-check with<br/>current detector]
    X --> A[Rule audit<br/>trays and pad are not products]
    A --> C[Catalogue repairs<br/>split packs, missed products]
    C --> F[Fine-tune YOLO11n<br/>783 frames, 40 epochs]
    F --> P[Practice clips<br/>end to end]
    P -- every failure traced --> C
    P --> Z[Freeze] --> T[Locked test<br/>run once]
```

- **Nobody drew boxes.** Grounding DINO labelled 1,020 frames on a free Colab T4; rules removed
  the 2,317 boxes that were really the trays or the scan pad; the product photos rebuilt 400
  split boxes and restored 151 missing ones in the training frames. Every repair was found by tracing a wrong decision.
- **Two-part products:** the sticky-note pack was labelled as card + notes, so the detector
  output two packets and the system saw an unscanned one. Its photo tells the halves apart.
- **The tracker lies quietly:** ByteTrack twice moved a product's track onto the one that landed
  beside it, without ever losing it. Only recognising the product reveals that.

## Engineering highlights

- **One causal, audited decision core.** Simulated and real runs, classical and learned trackers
  all feed the same ledger; `audit` replays every decision from the stored evidence, and every
  re-link by recognition is its own audited event.
- **Identity by catalogue, not by tracking.** One photo per product is enough for DINOv2-small
  (computed on the CPU, only when needed): 30/30 products named correctly
  on the locked test, from one photo each. Adding a product means
  adding a photo, not retraining.
- **Detectors compared on real held-out photos** (below); RF-DETR and the NMS-free YOLO26 drop
  into the same pipeline through one adapter interface (`checkmate/detectors.py`).
- **Built on a free GPU and a laptop:** Colab's free T4 when it was available, the Mac's GPU
  otherwise; no paid compute.

## Earlier results, in simulation

The system was designed on procedurally generated clips with exact labels; each version was
frozen and run once on a split it had never seen. On its last locked split (20 clips, 117 items),
v1.3 blocked 8/8 wrong orders, released 9/12 correct ones and decided 113/116 items correctly,
where scan counts alone blocked 0/8. The same system scored 0/55 on the first real practice
clips, which is why the real-footage work above exists. Details:
[docs/SIMULATED_RESULTS.md](docs/SIMULATED_RESULTS.md).

## Perception on real held-out photos

Every detector is also scored on two public real benchmarks it never trained on: 400 overhead
checkout scenes (2,898 products, RPC validation split) and 400 photos of 220 people whose hands
never appeared in training (502 hands, HaGRID). Same AP50 code for every model.

| Detector | Size · licence | Real products AP50 · found | Real hands AP50 · found | Mac M4 per frame |
| --- | --- | ---: | ---: | ---: |
| v1 (synthetic only) | 2.6M · AGPL | — · 1,758/2,898 | — · 69/502 | 2.9 ms |
| v6 (+ real photos; start of the real-footage fine-tune) | 2.6M · AGPL | 0.992 · 2,816 | 0.962 · 448 | 2.9 ms |
| YOLO26n, v6 data | 2.4M · AGPL | 0.992 · 2,825 | 0.959 · 448 | 2.7 ms |
| **RF-DETR Nano, v6 data** | 30M · Apache 2.0 | **0.996 · 2,860** | **0.992 · 494** | 72 ms (CPU) |
| Grounding DINO base, **zero-shot** | large · Apache 2.0 | 0.991 · — | 0.975 · — | ~2.5 s (MPS) |

"found" = recall at confidence 0.5, IoU 0.5. The RPC scenes are new but share their 200
products with training, and RPC is licensed non-commercial (CC BY-NC-SA 4.0), so models trained
with it (v6 and everything fine-tuned from it) are too. On the real packing camera v6 still saw
only half the products: good scores on public photos did not transfer to a cardboard tray.
History, including two partial-label shortcuts: [docs/MODEL.md](docs/MODEL.md).

## Speed

Detector at 3×384×640, batch 1 (conditions and caveats: [docs/BENCHMARKS.md](docs/BENCHMARKS.md)):

| Device | Backend | p50 latency | Throughput |
| --- | --- | ---: | ---: |
| **Apple M4 Neural Engine** | Core ML FP16 | **1.79 ms** | 559 img/s |
| Apple M4 | ONNX Runtime + Core ML EP, static shape | 5.1 ms | 195 img/s |
| Apple M4 GPU | PyTorch MPS FP16 | 16.3 ms | 61 img/s (307 at batch 8) |
| Apple M4 CPU | ONNX Runtime FP32 / INT8 | 24–64 ms (load-dependent) | INT8 2.3× FP32 at batch 8 |
| Tesla T4 (Colab free) | ONNX Runtime CUDA FP32 | 4.0 ms | 249 img/s (PyTorch FP16 b32: 749) |

**End to end with product recognition on the M4 MacBook: 42.8 frames per second** (real-v1: 29.3;
one real clip, four alternating runs each). That is faster than a 30 fps camera on average; a
frame in which several packets are recognised can still take over 50 ms
([details](docs/REAL_RESULTS.md#5-speed)).

## Quick start

```sh
# environment (Python 3.12): uv venv --python 3.12 .venv && uv pip install -r requirements-dev.txt
.venv/bin/python -m checkmate demo --out private/demo-run            # SIMULATED clip → evidence video
.venv/bin/python -m checkmate evaluate private/dev --split dev \
    --methods scan-only,learned --config configs/real-v2.toml --out private/results/my-run
.venv/bin/python -m checkmate audit private/results/my-run/runs/learned/CLIP --source CLIP.mp4
.venv/bin/python -m checkmate render private/results/my-run/runs/learned/CLIP CLIP.mp4 \
    --products configs/products.json --out evidence.mp4
.venv/bin/python -m checkmate live PLAN.json --source 0 --config configs/real-v2.toml   # camera
.venv/bin/python -m unittest discover -s tests                        # 86 tests
```

Your own footage: record by [docs/RECORDING_PLAN.md](docs/RECORDING_PLAN.md), ingest with
`tools/ingest_footage.py`, label events with [`tools/annotator.html`](docs/ANNOTATE.md), put one
photo per product in the catalogue folder, and run `evaluate`. Models are git-ignored; every
training step is scripted for a free Colab T4 or a Mac GPU (`training/`).

## Limitations (read before trusting a number)

- **One station.** One table, one packer, seven products, one camera position per session, 6
  test clips. The system is fine-tuned for this camera; another store needs its own practice
  clips and product photos (the pipeline above automates most of it).
- **AI-made labels.** Events and training boxes were labelled by AI agents. The test labels were
  made twice, independently, and agree on all 65 events; no person has reviewed them yet.
- **The scan feed is a file** with the time and product of each scan (what a scanner logs), not
  scanner hardware. `checkmate live` runs on a camera but was not measured with one.
- **One overhead view cannot see depth.** Release is inferred from a clear hand plus stillness
  inside the box. A packet fully covered by a later one is not visible, so its order cannot be
  verified at the end (the system holds the seal). See [docs/OBSERVABILITY.md](docs/OBSERVABILITY.md).
- **Identical products are interchangeable** to the system, which is right for checking an order
  but not for telling two copies of the same item apart.
- **Seven catalogue products.** Recognition among hundreds of lookalikes is not tested.

## Repository map

| Path | What |
| --- | --- |
| `checkmate/` | Library and CLI (`python -m checkmate …`) — see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) |
| `checkmate/appearance.py` | Product recognition: DINOv2 embeddings against one photo per product |
| `configs/real-v2.toml` | The current system for real footage |
| `configs/real-v1.toml` | The frozen system used for the locked test on real footage |
| `tools/ingest_footage.py`, `contact_sheet.py`, `write_labels.py` | Phone footage → prepared clips → reviewable labels |
| `tools/run_locked_test.sh` | The single locked run on the test session (refuses to run twice) |
| `tools/annotator.html`, `tools/box_review.html` | Offline labelling and review pages |
| `training/autolabel.py`, `audit_labels.py` | Zero-shot labels with cross-check, then rule audit |
| `training/merge_split_products.py`, `complete_labels.py` | Label repairs driven by the product photos |
| `training/train_real.py`, `real_ap.py`, `sku_probe.py` | Fine-tuning and scoring on real frames |
| `training/*_probe.py`, `bench_*.py` | Public-photo benchmarks and hardware benchmarks |
| `tests/` | Unit, integration and end-to-end tests (incl. audit replay of a simulated clip) |
| `docs/` | [Real results](docs/REAL_RESULTS.md) · [Real footage protocol](docs/REAL_FOOTAGE.md) · [Assessment](docs/ASSESSMENT.md) · [Architecture](docs/ARCHITECTURE.md) · [Observability](docs/OBSERVABILITY.md) · [Model](docs/MODEL.md) · [Benchmarks](docs/BENCHMARKS.md) · [Simulated results](docs/SIMULATED_RESULTS.md) · [Recording plan](docs/RECORDING_PLAN.md) · [Annotate](docs/ANNOTATE.md) · [Evaluate](docs/EVALUATE.md) · [Classical baseline](docs/BASELINE.md) |
| `PROGRESS.md` | Work log, decisions and open questions |

Private recordings, labels, models and results live under `private/`, `data/` and `models/`
and are never committed.
