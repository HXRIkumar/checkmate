# PROGRESS — overnight session 18 Dec 2026 (branch `night-1218`)

Live log for Hari. Newest first.

## Night 2: real footage (19 Dec, from 02:05 IST)

Hari's recordings arrived: 12 development clips (session 1) and 6 test clips (session 2, phone
re-mounted), plus product photos P1-P7. Plan for the night: label, train on session 1 only,
evaluate once on session 2, report every training round. Details: `docs/REAL_FOOTAGE.md`.

- **02:10** Ingest: every clip carries a wrong -90° rotation tag (phone pointing straight down);
  fixed 180° turn instead, one re-encode, `checkmate prepare`, hashes in `manifest.json`.
- **02:20-02:45** Session-2 labels written by hand (1 fps sheets, then 200 ms zoom strips): 30
  scans, 35 box events, zones measured on the empty frame. Hashes written at 02:45; the doc holding them was git-ignored by mistake and first committed in `b107863` (04:55), still
  **before any model touched a session-2 frame**. A second, independent labelling pass
  (separate agent, no access to the first) is running for comparison.
- **02:40** Session-1 event labels: three labelling agents in parallel (for tuning only).
- **02:45** Colab T4 (free): Grounding DINO auto-labels on every session-1 clip, v6 as
  cross-check, then SAM 2 cutouts of every object for copy-paste composites.
- **03:00-04:40** Results so far in `docs/REAL_RESULTS.md`: session-2 labels confirmed by an
  independent pass (65/65 events, 56 ms mean difference); detector R1 on real frames: product
  AP50 0.690 -> 0.964, hand 0.608 -> 0.962; R2 (+composites) ~equal; products recognised from
  one photo each (DINOv2): 53/53 dev scans. End-to-end on dev: 0/55 -> 24/55 units with the R1
  detector and the new hand-off rule (binding.py v1.4); not yet good enough to run the test.
- **Paused 04:40 (usage limit).** To resume: (1) fetch R3 from Colab session `cm-real`
  (`fetch_round.sh r3`, then `real_ap.py`); (2) run dev with `binding.appearance = "catalog"`
  (catalogue identity, `private/sku/refs`), tune on dev only; (3) freeze, run session 2 once
  (`checkmate evaluate private/holdout --split holdout`), run `sku_probe.py --test`; (4) demo
  video on a session-2 clip, README. Dev runs `real-dev-r1-dino-b-v14b` / `r1-hsv-cc15` were
  still running locally at the pause.
- **06:40-10:15** Practice clips 0/55 -> 54/55 items, each failure traced and fixed (catalogue
  identity, recognition re-links broken paths, tracks that jump to another product are let go,
  unscanned alarms only for unaccounted items); sticky-note labels repaired, R5 trained on the
  Mac GPU (Colab had no T4 all morning; R3 was lost when its VM was recycled).
- **10:15 LOCKED TEST, run once** (tag `real-frozen-v1`, `docs/REAL_RESULTS.md`): **28/31 items
  correct** (simulator-tuned system 1/31), wrong placements **3/3** caught (0/3), both corrections
  verified, 3/3 wrong clips blocked, 2/3 correct clips released, 0/5 clean orders with a wrong-box
  alarm, median alarm 433 ms; product on the pad named 30/30 from one photo each.
- README rewritten around the real results; demo GIF from the audited test run of `s2-swap`.
- **21:40-22:30 real-v2** (tag `real-frozen-v2`): split sticky-note pack merged into one box,
  stolen tracks released while packets touch, threaded decoding, leaner recogniser. Practice clips
  54/55 -> **55/55**, correct orders released 5/6 -> **6/6**, speed 29.3 -> **42.8 fps** measured in
  turns. Second look at the test clips (not a fresh test): 28/31 -> 30/31; the false alarm in
  `s2-clean-2` remains. Six helper agents hit the usage limit without reporting; their drafts
  were recovered, checked and finished by hand.

### Questions for Hari (night 2)
- The README's GIF shows your hands and table. OK to keep it in the (private) repo?
- Can you spot-check a few test labels in `tools/annotator.html`? They are AI-made
  (`label_source: provisional`); your check would let the docs say "human-verified".
- Next unbiased number: 4-6 new clips, recorded like session 2, would give real-v2 a fresh test.

- Written, waiting for data: `training/audit_labels.py` (drops trays/pad read as "box", adopts
  confident student boxes, split by clip), `training/real_composites.py` (new arrangements of
  real cutouts, hands kept on top, visibility-aware labels), `training/train_real.py`
  (validation on held-out real clips), `training/sku_probe.py` (which product is on the pad).

## Night 1 (18 Dec)

Every accuracy number in this part is on **SIMULATED** clips: no real recordings existed yet.

## Done
- **04:40** System frozen: commit `b1aeec4`, tag `sim-frozen-v1`, config digest
  `0d23df3563ec3d2b`. Locked test split (20 clips, seeds 200/201) running: learned + oracle on the
  Mac, classical baselines (scan-only, spatial, appearance) offloaded to the Colab VM.
- **04:38** Dev split (10 clips, seed 100), learned detector: decisions 52/58 match labels;
  wrong-placement recall 8/9 (miss = deliberately hidden release), precision 8/8; clean orders
  with false alert 0/8; corrections 4/5; scan association 57/57; IDF1 0.952. Classical
  spatial/appearance abstain on 57/59 units (sleeved arm + packet merge into one foreground blob).
- **04:33** Core ML export done natively on the Mac (Linux export failed: coremltools 9.0 vs
  NumPy ≥ 2.3); confident boxes within 0.41 px of TorchScript.
- **04:25** Detector trained on the T4: 4,000 SIMULATED stills, 40 epochs, 29.6 min; synthetic
  val mAP50 0.9997 / mAP50-95 0.984. T4 benchmark: ORT CUDA 4.0 ms (b1), PyTorch FP16 749 img/s (b32).
- **04:05–04:20** Dev-split failure tracing with the oracle detector: 40/59 → 54/58. Fixes:
  crossing detection over coasting tracks + appearance swap repair; opt-in ledger `bridge_ms`
  (gap ≤ 220 ms, the ledger's own documented limit; Ledger default 0, learned config 220, audited);
  identity doubt grace.
- **03:55–04:05** Config, ONNX/oracle detectors, binder, verdict states, alerts, pipeline,
  evaluation harness, CLI, 60 tests (all pass), HTML annotator (47 headless checks).
- **03:45** Synthetic scene generator; ByteTrack from scratch; T4 training launched.
- **03:40** GPU check: Colab free tier **Tesla T4 15,360 MiB**, torch 2.14 / CUDA 13.0,
  4096² matmul **4.09 TFLOPS FP32 / 26.5 TFLOPS FP16**. Balance 0.00 compute units (no spend).
- **03:38** Git initialised inside `CHECKMATE/` only; baseline on `main`, work on `night-1218`.
  Existing tests 36/36 pass.

## Morning session (10:05–12:00 IST)
- **10:07** Colab re-checked: login valid, T4 allocatable (test session started, `nvidia-smi`
  OK, stopped). Free tier only; no compute units spent.
- **Independent review: all findings addressed** (commit `4025b78` and later):
  hidden events scored only by abstention; "decided wrongly" counts every decisive wrong state;
  seal outcome per clip (released when correct / blocked when wrong); units paired by id; surplus
  known at scan time; WRONG_THEN_CORRECTED requires the final location; no premature unscanned
  check near a lost/coasting unit; re-link while coasting; local swap repair; re-links checked
  against ground truth; cached runs refused on config mismatch; MPS benchmark re-run into a
  saved file; wording fixed (bridge_ms default, latency basis, audit coverage).
- **Fresh locked split per version** (each seen once): v1.0 sim-v1, v1.1 sim-v2, v1.2 sim-v3,
  **v1.3 sim-v4: 8/8 wrong clips blocked, 9/12 correct clips released, 113/116 units correct,
  2/116 decided wrongly, recall 16/18 (misses = hidden releases), precision 16/16, 0/16 clean
  orders with a false alert.** Scan-only blocks 0/8; classical blocks 8/8 but releases 0/12.
- v1.1 on sim-v2 (new session layouts) released only 2/12 correct clips — oracle too — so the
  decision layer, not the detector, had overfit one geometry. Fixed on dev data:
  v1.2 ledger `ambiguous_overlap` 0.80 for per-packet detections (box-corner hypothesis measured
  and refuted first); v1.3 inferred hand-carry continuity (never places or removes; marked).
- **Detector v2** (cut-paste real textures + real distractor negatives): two free-tier sessions
  were culled while training ran detached (kernel idle); the third kept the kernel busy and
  finished (25 epochs, 19 min). Real-photo probe: false "package" on fruit/vegetables 91–96% →
  41%, false "hand" ~93% → ~3%, package sensitivity 99% → 94%. In the frozen v1.3 system on the
  locked sim-v4 split it matches v1 (10/12 released vs 9/12, 8/8 blocked, 2 wrong decisions each).
  Recommended for real trials via `configs/mac-coreml-v2.toml`. Colab session stopped.
- **RESUME.md** names every session, file, tag, model hash and command needed to continue.
- **Detector v3 (afternoon, at Hari's request: public hand data on Colab).** EgoHands is offline;
  used the HaGRID 30k sample (CC BY-SA 4.0), split by person: 3,001 hand crops from 1,697 people
  for training, 400 photos / 502 hands from 220 other people as a real-hand benchmark. Found that
  v2's real package textures contained real hands (label noise). v3 = real hands + distractors,
  procedural packages. Real hands: recall 35/502 (v1 69, v2 6), precision 13% (v1 6%, v2 9%);
  produce photos with a false "package" 7-9% (v1 ~93%, v2 ~41%); real packages detected 59%
  (v2 94%). Fresh sim-v5 packing split: v1/v2/v3 all block 8/8, release 9/8/8 of 12.
  Conclusion: synthetic + cut-paste has reached its ceiling; next is fine-tuning on real frames.
- **Detectors v4/v5 (real hand photos in training).** v4 mixed 3,000 real HaGRID photos of
  training people (hands labelled): real hands 459/502 at 99% precision, but real packaging
  detection collapsed to 0.1% — a partial-label shortcut ("real photo ⇒ no packet"). v5 pastes
  labelled packets onto those photos (one-variable fix): hands 449/502 at 99%, packaging 9.9%,
  produce false packets ~1%, simulated packing 8/8 blocked, 9/12 released. **v5 recommended**
  (`configs/mac-coreml-v5.toml`); real packaging still needs real labelled frames.
- **Real overhead benchmark + detector v6.** New `training/rpc_probe.py` on 400 held-out RPC
  checkout images (2,898 real products, top-down) exposed v5 at 672/2,898. v6 adds 3,000 RPC
  test-split images with pasted real hands: **2,816/2,898 at 99% precision, 338/400 images with
  every product found**, real hands 448/502 (98%), simulated packing 8/8 blocked, 9/12 released.
  Same products/counter as training (not unseen products); v6 weights non-commercial (RPC
  CC BY-NC-SA). v6 recommended; v5 kept as the no-NC alternative.

## Evening session (18 Dec, 20:50–)
- **Recording plan** for tonight: `docs/RECORDING_PLAN.md`, 18 short takes with household items
  (session 1 develop, session 2 held out), hand-over into `private/inbox/`.
- **Foundation-model teachers, measured** (`training/teacher_probe.py`, same AP50 code as the
  students): zero-shot Grounding DINO base reaches AP50 **0.991** on real overhead products and
  **0.975** on real hands (v6, trained: 0.992 / 0.962); OWLv2 0.976 / 0.900; YOLOE-11L 0.863 /
  0.490. Too slow for the loop (0.6 s T4, 2.5 s Mac), right for labelling.
- **Model-assisted labelling**: `training/autolabel.py` (teacher labels, student cross-check,
  disagreement-first review queue) → `tools/box_review.html` (offline box editor, tested in a
  browser) → `training/apply_review.py` (only accepted frames become training data) →
  `training/colab_cell_finetune.py`.
- **Bug found by looking at the output**: Grounding DINO classes from phrase text gave one packet
  a package box and a hand box. Fixed with per-token class scores and cross-class suppression;
  re-measured (0.983 → 0.991, 0.971 → 0.975).
- **Architecture study in progress** on exactly the v6 data: YOLO26n (NMS-free; decoder added)
  and RF-DETR Nano (DINOv2 backbone, Apache 2.0).
- TensorRT skipped: every wheel is 3.8–4.3 GB, over the 2 GB download rule.

## Next
1. Tonight's footage: `prepare` each clip, auto-label session 1, review, fine-tune, then one
   locked evaluation on session 2 (`python -m checkmate evaluate`).
2. Finish the architecture comparison; pick the runtime model on real numbers and Mac latency.
3. Full-stacking handling (a packet completely covered by a later one) and a physical-camera
   run of `checkmate live`.

## Decisions (and why)
- **19 Dec: Hari lifted the 2 GB per-file download limit** ("you don't have to follow the 2 GB
  limit"). TensorRT (3.8 GB wheel) is therefore allowed on the Colab VM from now on.
- **Commit style:** small, self-contained commits as work happens (each passes lint + tests),
  pushed to GitHub so the history shows the real progression.
- **Ledger stays the decision authority.** Causal, audited, tested; the learned path emits the
  same Observation stream so audit/score/render are reused unchanged.
- **YOLO11n on domain-randomized synthetic data**, because no real footage exists. Ultralytics
  (AGPL-3.0) for training/export only; runtime is ONNX Runtime.
- **ByteTrack from scratch on the ms clock** (phone VFR; low-score boxes under fingers).
- **Appearance verification + Hungarian repair** — measured need: ID swaps even with perfect boxes.
- **Ledger `bridge_ms` = 220 ms** — measured 1–4 frame dropouts under hands broke paths although
  the ledger's own documented gap limit is 220 ms. Timers restart, so no evidence is invented.
- **Faint matched box ⇒ "not visible", not "weak identity"** — weak evidence of position is not
  evidence of a different identity.
- **Locked test split by seed (session)**; system frozen and tagged before running it.
- **Benchmarks record the machine load**; this Mac runs other workloads (Blender, a VM, a dev
  server) that I did not start and did not stop.
- **One fresh split per version, seen once.** Re-using a seen split for decisions would turn it
  into training data for the rules; used splits become development data.
- **Inferred evidence is allowed only to link identity, never to create an event**, and every
  decision that used it is marked.

## Questions for Hari
- Real setup: open boxes/totes (contents visible) or opaque poly bags? This decides what an
  "observed placement" can mean (docs/OBSERVABILITY.md).
- Can the camera be mounted directly overhead (~1–1.3 m)? Continuity Camera on a fixed arm works.
- OK to fine-tune on ~200 of your real frames on the free T4 (frames stay in your Colab VM and are
  deleted after training)? Nothing has been uploaded except synthetic data and code.
