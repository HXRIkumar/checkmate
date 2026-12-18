# Model card — `checkmate-yolo11n` (package + hand detector)

| | |
| --- | --- |
| Task | Detect `package` (0) and `hand` (1) boxes in overhead packing video |
| Architecture | YOLO11n (Ultralytics 8.4.245), 2.6 M parameters, COCO-pretrained, fine-tuned |
| Input | 3 × 384 × 640 RGB, letterboxed (16:9 video → 640 × 360 + padding), values / 255 |
| Output | Raw head `(batch, 6, 5040)`: cx, cy, w, h (input px), 2 class scores; NMS in `detectors.py` |
| Training data | **SIMULATED only**: 4,000 domain-randomized stills (20,413 boxes) from `checkmate.synth` |
| Validation | 500 SIMULATED stills from different seeds (2,471 boxes) |
| Training | Colab free tier, Tesla T4 15 GB, 40 epochs, batch 32, 640 px, AMP; 29.6 min (+7.2 min data generation) |
| Augmentation | Ultralytics defaults + mosaic, mixup 0.05, rotation ±10°, vertical flip 0.2 |

## Validation (SIMULATED — same generator as training)

| Class | Precision | Recall | mAP50 | mAP50-95 |
| --- | ---: | ---: | ---: | ---: |
| all | 0.993 | 0.998 | 0.9997 | 0.984 |
| package | 0.987 | 0.995 | 0.9994 | 0.971 |
| hand | 0.999 | 1.000 | 1.000 | 0.998 |

These numbers show the detector learned the synthetic domain. **They say nothing about real
footage**: textures, hands, lighting and camera noise in real recordings differ. Expect a domain
gap; measure it with `checkmate evaluate` on labelled real clips before any claim.

## Real-photo probe (domain gap, measured)

No real packing footage exists yet, so the closest available real data is the public Grocery
Store Dataset (Klasson et al., MIT licence): photos of products in a store, not overhead, no box
labels. `training/domain_probe.py` reports the share of images with at least one confident
(≥ 0.5) box. On its **test** split:

| Real photos | Images | With a "package" box | With a "hand" box |
| --- | ---: | ---: | ---: |
| Packaged goods | 781 | 99.1% | 92% |
| Fruit | 1,117 | **91.2%** | 94% |
| Vegetables | 587 | **95.7%** | 93% |

Detector v1 has sensitivity but almost no specificity on real images: trained only on scenes in
which every textured blob is a packet or a hand, it calls apples "hands" and cabbages "packages"
(`private/review/5-real-photo-probe.jpg`). This is the main reason no real-world claim is made.

## Detector v2 — cut-paste real crops (18 Dec, measured)

Same architecture and recipe except: half of the packets wear a **real packaging photo**, and
0–4 **real fruit/vegetable crops** per still are pasted as **unlabelled distractors** (hard
negatives), both from the Grocery Store Dataset **train** split (`training/make_assets.py`), so
the probe above (test split) stays disjoint. 4,000 stills, 25 epochs (v1: 40) on a free T4,
19 min. Synthetic validation: mAP50 0.990, mAP50-95 0.963 (harder val set than v1's).

| Real photos (test split) | v1 "package" | **v2 "package"** | v1 "hand" | **v2 "hand"** |
| --- | ---: | ---: | ---: | ---: |
| Packaged goods (781) | 99.1% | 94.4% | 92% | 9.7% |
| Fruit (1,117) — not packages | 91.2% | **41.3%** | 94% | **3.0%** |
| Vegetables (587) — not packages | 95.7% | **41.7%** | 93% | **2.6%** |

False "package" firing on non-packages more than halved, false "hand" almost eliminated, at a
cost of ~5 points of package sensitivity. Still far from usable: 41% false firing, and on the
sample photo v2 misses a real hand and the carton it holds (synthetic hands are cartoon-like).

Same locked packing split (sim-v4, system v1.3), v1 vs v2: wrong clips blocked 8/8 vs 8/8,
correct clips released 9/12 vs 10/12, units correct 113/116 vs 112/116, decided wrongly 2 vs 2,
recall 16/18 vs 16/18, precision 16/16 vs 16/16, IDF1 0.972 vs 0.985. **Recommendation:** use v2
(`configs/mac-coreml-v2.toml`) for the first real recordings; v1 stays the code default so earlier
results remain reproducible. The decisive next step is fine-tuning on labelled real frames.

## Detector v3 — real hands from HaGRID (18 Dec, measured)

v2 was nearly blind to real hands. Looking at its training stills explained part of it: Grocery
package photos are often hand-held, so v2's real "package" textures contained real hands
labelled as packages. v3 therefore drops the real package textures and adds **3,001 real hand
crops from 1,697 people** (HaGRID 30k/384p sample, CC BY-SA 4.0), pasted with a soft matte at any
rotation, while keeping the real fruit/vegetable distractors. 220 other people (400 photos, 502
hand boxes) are held out as a **real-hand benchmark** (`training/hand_probe.py`). Same recipe,
25 epochs on a free T4 (19 min). The EgoHands archive (first choice) is no longer online.

| Measured on real photos | v1 | v2 | **v3** |
| --- | ---: | ---: | ---: |
| Real hands, held-out people — recall (conf 0.5, IoU 0.5) | 69/502 | 6/502 | **35/502** |
| Real hands — precision | 69/1,175 | 6/65 | **35/270** |
| Real hands — recall at conf 0.1, IoU 0.3 | — | — | 141/502 |
| Fruit photos with a "package" box | 91% | 41% | **8.8%** |
| Vegetable photos with a "package" box | 96% | 42% | **7.0%** |
| Packaged-goods photos with a "package" box | 99% | 94% | 59% |
| Fruit photos with a "hand" box | 94% | 3% | 34% |

Packing task (frozen v1.3 system, fresh locked split sim-v5, seeds 600/601):

| Detector | Wrong clips blocked | Correct clips released | Units correct | Decided wrongly | Corrections |
| --- | ---: | ---: | ---: | ---: | ---: |
| v1 | 8/8 | 9/12 | 111/116 | 2/116 | 8/10 |
| v2 | 8/8 | 8/12 | 111/116 | 2/116 | 8/10 |
| v3 | 8/8 | 8/12 | 110/116 | 4/118 | 7/10 |

**What this shows.** Every detector is safe on the simulated packing task (all wrong clips
blocked) and they differ only within noise there; the differences are on real images, where each
version trades one weakness for another. The held-out hands are not small (median 92 px at the
network input, inside the training range), so the remaining gap is context: the benchmark shows
frontal gesture photos, training showed hands over a table. Cut-paste of real crops cannot
replace labelled frames from the actual camera. **Next step:** label ~200 frames from the first
real recordings and fine-tune from `checkmate-yolo11n-v3.pt` (hand-aware, specific) — compare
with v2 on the same labelled clips before choosing.

## Detectors v4 and v5 — real hand photos in training (18 Dec, measured)

The v3 diagnosis pointed to context, not size: hands were learned only as crops pasted over
tables. **v4** adds 3,000 whole real photos of HaGRID *training* people (hand boxes only) to the
v3 data. That fixed hands but revealed a classic partial-label shortcut: with hands labelled and
packets absent in every real photo, the model learned "real-looking image → no packet".
**v5** is the one-variable fix: the same 3,000 photos with 1–4 labelled procedural packets pasted
onto each (clear of the hands, `synth.paste_packages`). Both: 25 epochs on a free T4 (32–33 min,
disk cache after a RAM-cache out-of-memory kill on the 12.7 GB VM).

| Measured | v1 | v2 | v3 | v4 | **v5** |
| --- | ---: | ---: | ---: | ---: | ---: |
| Real hands of 220 held-out people — recall (conf 0.5, IoU 0.5) | 69/502 | 6/502 | 35/502 | 459/502 | **449/502** |
| Real hands — precision | 6% | 9% | 13% | 99% | **99%** (449/454) |
| Real packaged goods with a "package" box | 99% | 94% | 59% | 0.1% | **9.9%** |
| Fruit / vegetable photos with a "package" box | 91% / 96% | 41% / 42% | 9% / 7% | 0% / 0% | **1.5% / 0.5%** |
| Fruit photos with a "hand" box | 94% | 3% | 34% | 2% | 7% |
| Packing, sim-v5 (frozen v1.3): wrong clips blocked | 8/8 | 8/8 | 8/8 | 8/8 | **8/8** |
| Packing, sim-v5: correct clips released | 9/12 | 8/12 | 8/12 | 9/12 | **9/12** |
| Packing, sim-v5: units decided correctly | 111/116 | 111/116 | 110/116 | 112/116 | **112/116** |

**Reading it honestly.**
- The hand result is strong but *within one photo collection*: training and evaluation people
  are disjoint, the viewpoint and style are shared (frontal gesture photos). Close-up, cropped
  hands such as the hand-held carton in `private/review/5-real-photo-probe.jpg` are still missed.
- Real *packaging* is the open gap: pasted flat packets recovered only 0.1% → 9.9% on grocery
  cartons and cups, which look unlike the flat printed packets the system is built for. The
  packing camera's own labelled frames are required here.
- Every version stays safe on the simulated packing task.

## Detector v6 — real overhead packaging (18 Dec, measured)

A better real benchmark first: `training/rpc_probe.py` scores package boxes on 400 held-out RPC
*validation* checkout images (2,898 real products photographed top-down on a counter, Wei et al.
2019). It showed v4/v5 had bought real hands with real packaging (v5 found 672/2,898). **v6** adds
3,000 RPC *test*-split images (no image shared with the benchmark) to the v5 recipe, with 1–2 real
hand crops of HaGRID training people pasted onto 70% of them (`synth.paste_hands`). 25 epochs,
free T4, 62 min.

| Measured (conf 0.5, IoU 0.5) | v1 | v2 | v3 | v4 | v5 | **v6** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Real overhead products (RPC) — recall | 1,758/2,898 | 1,949 | 1,215 | 139 | 672 | **2,816** (97%) |
| Real overhead products — precision | 49% | 73% | 76% | 97% | 91% | **99%** (2,816/2,849) |
| RPC images with every product found | 35/400 | 67 | 8 | 0 | 1 | **338/400** |
| Real hands, 220 held-out people — recall | 69/502 | 6 | 35 | 459 | 449 | **448** |
| Real hands — precision | 6% | 9% | 13% | 99% | 99% | **98%** |
| Grocery photos: packaged / fruit / veg with a "package" box | 99/91/96% | 94/41/42% | 59/9/7% | 0/0/0% | 10/1.5/0.5% | **28/10/4%** |
| Simulated packing sim-v5: blocked / released / units | 8/8, 9/12, 111 | 8/8, 8/12, 111 | 8/8, 8/12, 110 | 8/8, 9/12, 112 | 8/8, 9/12, 112 | **8/8, 9/12, 111** |

**Reading it honestly.**
- 97% on RPC is *new scenes of the same 200 products, counter and camera* as the RPC training
  images — strong evidence for real overhead packaging in a fixed station, not for unseen
  products or a different camera. That is also exactly the shape of the real deployment: one
  station, a known catalogue, so the method transfers; the number does not until measured there.
- Hands held (448/502) while packaging recovered: the two partial-label shortcuts are closed by
  pasting the missing class into each real source.
- Still open: hand-held close-ups (the grocery probe) and the user's own camera.
- Licence: RPC is CC BY-NC-SA 4.0, so **v6 weights are non-commercial**; v5 has no NC data.

**Recommendation:** `configs/mac-coreml-v6.toml` for the first real recordings (non-commercial
use), v5 if a commercial path matters; fine-tune from `checkmate-yolo11n-v6.pt` on ~200 labelled
frames from the real station. v1 remains the code default so every earlier result reproduces.

## Architecture study — same data, different detector (18 Dec night, measured)

Exactly the v6 training images and labels (seeded generation, `colab_train.py --data-only`),
trained on the free T4; only the architecture changes. Same held-out real benchmarks and the
same simulated packing split as every detector version (sim-v5 is a development split by now:
it has scored seven detectors, so it ranks them but is no longer a fresh claim).

| Measured | YOLO11n (v6) | YOLO26n | RF-DETR Nano |
| --- | ---: | ---: | ---: |
| Parameters / licence | 2.6M · AGPL | 2.4M · AGPL | 30M · Apache 2.0 |
| Training (free T4) | 62 min, 25 epochs | 68 min, 25 epochs | 7 epochs × ~9-10 min, stopped by choice (still improving; box matching runs on the 2-core CPU) |
| Real overhead products (RPC) AP50 · recall at 0.5 | 0.992 · 2,816/2,898 | 0.992 · 2,825/2,898 | **0.996 · 2,860/2,898** |
| RPC images with every product found | 338/400 | 346/400 | **371/400** |
| Real hands (held-out people) AP50 · recall at 0.5 | 0.962 · 448/502 | 0.959 · 448/502 | **0.992 · 494/502** |
| Simulated packing: blocked · released · units | 8/8 · 9/12 · 111/116 | 8/8 · 10/12 · 112/116 | 8/8 · 6/12 · 109/116 (epoch-3 export) |
| Mac M4, p50 per frame | 2.91 ms (Core ML) | 2.72 ms (Core ML) | 72 ms (CPU); 143 ms via Core ML EP |

RF-DETR Nano is the most accurate on both real benchmarks after seven epochs (numbers are the
best-EMA checkpoint, `models/checkmate-rfdetr-nano.onnx`; the epoch-3 export scored 2,847 and
492), and the gap is largest where it matters most for generalization: real hands of people
never seen (448 → 494 of 502, precision 98.8%). It is ~25× slower on the Mac (DINOv2 backbone, 384×384
input; the ONNX Runtime Core ML provider falls back to the CPU for parts of it), so it fits
offline analysis of recordings and GPU machines, not the 30 fps live loop. Decision: YOLO in
the live loop; RF-DETR for offline analysis and as the starting point if real footage shows
the small model's limits. In the end-to-end packing simulation RF-DETR is *worse* (6/12 correct orders released, 6/118
units decided wrongly vs 2-3) although its frame-level boxes are as good (package P/R ~100%,
MOTA 0.989): the tracker and binder thresholds (track high/low score, faint-box rule) were tuned
on YOLO's score distribution, and a DETR's calibrated scores differ. Better per-frame detection
does not transfer to decisions without re-tuning on development clips; that re-tuning is the
next step if RF-DETR is used. RF-DETR's class columns were checked on labelled images at export
(`training/rfdetr_export.py`), not assumed.

YOLO26n ties YOLO11n within noise on every accuracy row and on latency (the Mac was under
load average ~10 from other programs during the benchmark, so CPU timings there are not
comparable). Its export uses the one-to-many head plus NMS; with two classes and a dozen boxes
NMS is not a cost worth removing here. Conclusion so far: the architecture is not the
bottleneck; data is (v5 → v6 moved real-product recall from 672 to 2,816 with the same model).

## Foundation-model teachers — zero-shot, for labelling real footage (18 Dec, measured)

New real footage shows items no dataset contains. Text-prompted open-vocabulary detectors need
no training, so they can label it; the 2.6M-parameter student is then fine-tuned on the reviewed
labels and stays the only model in the packing loop. `training/teacher_probe.py` scores every
model with the same AP50 code on the same held-out real benchmarks (prompts fixed in
`training/teachers.py`, written for grocery items, not tuned on the benchmarks):

| Model (zero-shot unless noted) | Licence | Real overhead products (RPC) AP50 · P · R | Real hands (HaGRID held-out) AP50 · P · R | Time per image |
| --- | --- | --- | --- | --- |
| **Grounding DINO base** | Apache 2.0 | **0.991** · 0.97 · 0.96 | **0.975** · 0.93 · 0.97 | 0.55–0.70 s (T4), 2.2–2.9 s (Mac MPS) |
| OWLv2 base (ensemble) | Apache 2.0 | 0.976 · 0.93 · 0.94 | 0.900 · 0.86 · 0.87 | 0.47–0.98 s (T4) |
| YOLOE-11L | AGPL-3.0 | 0.863 · 0.89 · 0.88 | 0.490 · 0.79 · 0.54 | 0.03–0.05 s (T4) |
| our v5 (trained) | — | 0.442 · 0.60 · 0.51 | 0.970 · 0.96 · 0.94 | 0.018 s (Mac CPU) |
| **our v6 (trained)** | non-commercial | **0.992** · 0.99 · 0.97 | 0.962 · 0.96 · 0.93 | 0.018 s (Mac CPU) |

P and R are at each model's best-F1 score threshold. The Grounding DINO row is after a fix:
its class was first taken from the decoded phrase text, which gave one packet a package box and a
hand box when a query's phrase mixed both prompts (seen on a simulated clip). Classes now come
from per-token scores and a near-identical box of the other class is suppressed; the fix raised
AP50 from 0.983 / 0.971 to 0.991 / 0.975. OWLv2 and YOLOE were measured before the shared
cross-class suppression was added. Reading it:
- Grounding DINO beats the trained v6 on real hands and matches it on real overhead products
  it was never trained for, but is ~35× slower on a GPU than v6 is on a laptop CPU: a teacher, not
  a runtime model. That is the standard pattern (foundation model labels, edge model deploys).
- On cartoon-like simulated frames the teachers are much weaker (missed packets, a packet called
  "hand"); they are used only on real footage.

`training/autolabel.py` turns recordings into provisional YOLO labels: frames every 400 ms with
near-duplicates skipped, Grounding DINO boxes (≥ 0.3, boxes over 25% of the frame dropped
because an open container also reads as "box"), and the student run on the same frames. Frames
where teacher and student disagree are written first to `review/` (teacher solid, student-only
dashed), so review effort goes where an error is likely. Machine labels stay out of every test
set until a person has reviewed them.

## Exports (files are git-ignored; verify by hash)

| File | Format | SHA-256 (first 16) | Notes |
| --- | --- | --- | --- |
| `models/checkmate-yolo11n.onnx` | ONNX opset 17, dynamic batch/size, FP32 | `309b718ffb12062c` | Runtime default (ONNX Runtime CPU / CoreML EP / CUDA EP) |
| `models/checkmate-yolo11n.torchscript` | TorchScript | `68e03e2973df8f92` | PyTorch MPS/CPU benchmarks |
| `models/checkmate-yolo11n.mlpackage` | Core ML ML Program, FP16 | — | Converted on the Mac (`training/export_coreml.py`); confident boxes within 0.41 px of TorchScript |
| `models/checkmate-yolo11n-int8.onnx` | ONNX QDQ INT8 (static, per-channel) | — | `python -m checkmate bench` creates it; see BENCHMARKS.md for the accuracy check |
| `models/checkmate-yolo11n.pt` | Ultralytics checkpoint | `2be6561521c059bf` | For further fine-tuning |
| `models/checkmate-yolo11n-v2.onnx` | detector v2, ONNX dynamic | `572495a191b726cc` | cut-paste real crops |
| `models/checkmate-yolo11n-v2-static.onnx` | detector v2, static 1×3×384×640 | `d450b76bf23c8616` | CoreML EP profile `configs/mac-coreml-v2.toml` |
| `models/checkmate-yolo11n-v2.pt` | detector v2 checkpoint | `a4ce893b3434d712` | cut-paste real packages + distractors |
| `models/checkmate-yolo11n-v3.onnx` | detector v3, ONNX dynamic | `0990c4cbaabd9c36` | real hands + distractors |
| `models/checkmate-yolo11n-v3-static.onnx` | detector v3, static | `bd05793250a5b588` | `configs/mac-coreml-v3.toml` |
| `models/checkmate-yolo11n-v3.pt` | detector v3 checkpoint | `c323c74163fb696d` | real hand crops + distractors |
| `models/checkmate-yolo11n-v4.onnx` / `-v4-static.onnx` / `.pt` | detector v4 | `06e1b660fba5cd8d` / `454cd28da4a84110` / `467ec5bfeb6a0f6f` | + 3,000 real hand photos |
| `models/checkmate-yolo11n-v5.onnx` / `-v5-static.onnx` / `.pt` | detector v5 (no NC data) | `9ec2f972123daa19` / `da452023126be367` / `aa5a51861d2511ed` | + pasted labelled packets on the real photos |
| `models/checkmate-yolo11n-v6.onnx` / `-v6-static.onnx` / `.pt` | **detector v6 (recommended, non-commercial)** | `1ff6994203744fb3` / `6bc9d900a6dbcb5c` / `1d3569598e0ec241` | + 3,000 RPC overhead images with pasted hands |

The Core ML export on Linux failed (`coremltools` 9.0 vs NumPy ≥ 2.3 scalar cast); the Mac
conversion uses a narrow, documented shim for that cast.

## Reproduce

```sh
# on a Colab GPU VM (free T4), after uploading checkmate/synth.py and checkmate/schema.py
python colab_train.py --epochs 40 --train 4000 --val 500
# on the Mac
.vision/bin/python training/export_coreml.py models/checkmate-yolo11n.torchscript
```

## Intended use and limits

- Intended: the CHECKMATE research prototype, fixed overhead camera, open containers.
- Not intended: identifying products (SKUs come from the scan), people, or anything outside the
  table. The detector does not know which bag a packet belongs to; the ledger decides that.
- Known weaknesses to expect on real video: unseen packaging textures, real hand shapes and
  sleeves, motion blur, specular highlights on film wrap, packets inside deep bags.
- Licence: Ultralytics YOLO is AGPL-3.0. It is used here for training and export only; the
  CHECKMATE runtime loads the ONNX graph with ONNX Runtime. Review the licence before any
  commercial deployment.

## Next step for real data

Sample ~200 frames from real dev clips, pre-label them with this model, correct the boxes in an
annotation tool (CVAT, Label Studio), fine-tune on the T4 with `colab_train.py --skip-data`
pointed at the real set mixed with synthetic stills, and compare detector P/R on held-out real
frames before and after.
