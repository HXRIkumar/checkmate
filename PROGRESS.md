# PROGRESS — overnight session 18 Dec 2026 (branch `night-1218`)

Live log for Hari. Newest first within each section. All accuracy numbers produced tonight are on
**SIMULATED** clips unless a line says otherwise. Zero real packing recordings exist yet.

## Done
- **04:00** Pipeline end-to-end on simulated clips with the oracle detector: pair swap → both
  corrections recognised (2/2), F1 1.0. Found and fixed two association failure modes:
  (1) a carried packet crossing a resting one was wrongly treated as an ambiguous overlap;
  (2) ByteTrack identity swaps between overlapping packets → appearance verification + repair.
- **03:50** Colab T4 training job launched (YOLO11n, 4,000 synthetic stills, 40 epochs).
- **03:45** Synthetic scene generator (`checkmate/synth.py`), ByteTrack (`checkmate/tracking.py`).
- **03:40** GPU check: Colab free tier, **Tesla T4 15,360 MiB**, torch 2.14 + CUDA 13.0,
  4096² matmul **4.09 TFLOPS FP32 / 26.5 TFLOPS FP16**. Balance 0.00 compute units (no spend).
- **03:38** Git initialised inside `CHECKMATE/` only (parent untouched, per MIGRATION.md);
  baseline committed to `main`, work on `night-1218`. Existing tests: **36/36 pass**, ruff clean.

## Next
1. Pull trained detector from Colab → ONNX on the Mac → learned pipeline on the 30-clip set.
2. Evaluate scan-only vs classical (spatial, appearance) vs learned vs oracle on identical clips.
3. Benchmarks: ONNX CPU / CoreML / INT8 on M4, PyTorch MPS, T4 PyTorch FP32/FP16 + ORT CUDA.
4. Demo video, README with architecture diagram, results, limitations.

## Decisions (and why)
- **Keep the existing ledger as the decision authority.** It is causal, audited and tested; the
  learned path produces the same Observation stream, so audit/score/render work unchanged.
- **Detector: YOLO11n fine-tuned on domain-randomized synthetic stills.** Real footage does not
  exist yet; synthetic data with exact labels lets the whole system be built and measured now.
  Expect a domain gap — the annotation + auto-label workflow exists to close it with real frames.
  Ultralytics is AGPL-3.0: used for training/export only; the runtime is ONNX Runtime + NumPy.
- **Tracker: ByteTrack written from scratch, time-aware (ms clock).** Packages are low-texture,
  often partly occluded by hands → ByteTrack's low-score second stage is the right fit. Variable
  frame rate from phones requires dt-aware Kalman prediction.
- **Identity across overlaps: appearance (HSV histogram) verification + Hungarian repair.**
  Measured need: oracle detections still produced ID swaps in adjacent placements.
- **Hand class in the detector replaces the foreground-geometry clearance proxy** for release.
- **Oracle-detector ablation** isolates decision/association errors from perception errors.

## Questions for Hari
- Bags in the real setup: open boxes/totes (contents visible from above) or opaque poly bags?
  This decides what "observed placement" can mean (see docs/OBSERVABILITY.md when written).
- Can the camera be mounted directly overhead (~1–1.3 m) rather than angled?
