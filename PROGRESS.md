# PROGRESS — overnight session 18 Dec 2026 (branch `night-1218`)

Live log for Hari. Newest first. Every accuracy number produced tonight is on **SIMULATED**
clips. Zero real packing recordings exist yet.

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

## Status when the session hit its usage limit (~05:35)
- **Classical baselines on the locked test split (Colab):** spatial and appearance trackers
  abstain on 114/118 units and catch 0/18 wrong placements. Scan-only rates 94/116 units as
  correct and misses 20 decisions, because it cannot see destinations. Results are in
  `private/results/colab/eval-test-classical/`; README/SIMULATED_RESULTS placeholders
  `CLASSICAL_*` still need these numbers.
- **Domain-gap probe (real photos, Grocery Store Dataset test split):** the detector fires
  "package" on 99.1% of real package photos, but also on 91% of fruit and 96% of vegetable photos.
  It has almost no specificity on real images, so it must be fine-tuned on real data.
- **Started, not finished:** detector v2 with cut-paste real textures and unlabelled real
  distractors (`training/make_assets.py`, `synth.load_assets`, `random_still(assets=...)`). The
  asset pack is in `private/assets/`. Training on the T4 was **not launched**; `colab_train.py`
  still needs an `--assets` option.
- `synth.make_clip(layout="session")` now randomizes geometry per seed, and truth events carry
  `unit`. The fixed layout reproduces sim-v1 bit for bit (verified).
- **INT8 (decode head kept in float):** dev-split decision check may still be running into
  `private/results/abl-dev-int8`. `INT8_DEV_RESULT` in BENCHMARKS.md is unfilled.

## Independent review findings still open (all should be fixed before quoting numbers)
1. HIGH: `decision_accuracy` ignores `observable` (evaluate.py ~362). Score hidden events
   separately (UNCERTAIN = correct) and fix `wrong_unit_flagged`.
2. HIGH: report seal outcome per clip (released when correct / blocked when wrong) and count
   CHECK alerts on clean orders. Only 4 of 12 correctly packed test clips ended "Seal allowed".
3. HIGH: the test set has fixed geometry and no stacked packets. Use `layout="session"`, add
   stacking, and report per session.
4. Pair truth and decisions by unit ID (truth now carries `unit`); take surplus from scan time
   (extra-unit double count; same-SKU merging).
5. WRONG_THEN_CORRECTED must also require final location == target (verdict.py ~65).
6. "Decided wrongly" must include false UNSCANNED_ITEM / SCAN_NOT_ASSOCIATED. Correct the README
   sentence "every non-matching decision is an abstention".
7. binding: no unscanned alarm near a lost or coasting bound unit; allow re-link while the old
   track coasts.
8. Benchmarks: the PyTorch MPS run-1 numbers were overwritten. Rerun into a new file or drop the
   row. T4 FP16 and end-to-end rows are now in `private/results/colab/out/bench_t4_extra.json`.
9. evaluate must refuse cached runs whose `config_digest` differs.
10. Wording: `bridge_ms` is on (220) in the learned config; the latency basis is "decoded →
    binder"; audit covers ledger states, not verdicts/alerts; repair fired 0 times on test.

## Next
1. Collect test-split results → docs/SIMULATED_RESULTS.md, README tables.
2. Mac benchmarks on a quieter machine: ORT CPU FP32/INT8, ORT CoreML EP, PyTorch MPS, native
   Core ML (ANE/GPU/CPU) → docs/BENCHMARKS.md next to the T4 numbers.
3. INT8 accuracy ablation on dev; demo GIF from the learned detector; senior review pass.

## Decisions (and why)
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

## Questions for Hari
- Real setup: open boxes/totes (contents visible) or opaque poly bags? This decides what an
  "observed placement" can mean (docs/OBSERVABILITY.md).
- Can the camera be mounted directly overhead (~1–1.3 m)? Continuity Camera on a fixed arm works.
- OK to fine-tune on ~200 of your real frames on the free T4 (frames stay in your Colab VM and are
  deleted after training)? Nothing has been uploaded except synthetic data and code.
