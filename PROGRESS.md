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
  (gap ≤ 220 ms, the ledger's own documented limit; off by default, audited); identity doubt grace.
- **03:55–04:05** Config, ONNX/oracle detectors, binder, verdict states, alerts, pipeline,
  evaluation harness, CLI, 60 tests (all pass), HTML annotator (47 headless checks).
- **03:45** Synthetic scene generator; ByteTrack from scratch; T4 training launched.
- **03:40** GPU check: Colab free tier **Tesla T4 15,360 MiB**, torch 2.14 / CUDA 13.0,
  4096² matmul **4.09 TFLOPS FP32 / 26.5 TFLOPS FP16**. Balance 0.00 compute units (no spend).
- **03:38** Git initialised inside `CHECKMATE/` only; baseline on `main`, work on `night-1218`.
  Existing tests 36/36 pass.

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
