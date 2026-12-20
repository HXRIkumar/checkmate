# Technical assessment and Stage 1 plan (18 Dec 2026)

> **Kept as written on 18 Dec 2026, before any real recording existed. Real-footage results came later: [REAL_RESULTS.md](REAL_RESULTS.md).**

## 1. What existed before tonight

A careful, causal, auditable **classical** baseline: background subtraction + SIFT print matching
(`camera.py`) feeding a ledger (`ledger.py`) that issues wrong-bag warnings and verified
corrections, with tamper-evident run folders, an independent scorer and an evidence renderer.
36 tests. Zero real recordings evaluated. Recognition experiments (DINOv2, OCR) showed that
product identity must come from the scan, not from vision.

## 2. Verified vs simulated vs unverified

| Claim | Status |
| --- | --- |
| Ledger logic (swap, removal, correction, extra unit, hidden handoff → check) | **Verified** by unit tests on scripted observations |
| Classical tracker on generated pixels | Verified on 9 deterministic pixel trials (simulated) |
| Learned pipeline end to end (video → detector → ByteTrack → binding → ledger → audit) | **Verified on SIMULATED clips** (this session) |
| Detector accuracy on synthetic stills | Measured (SIMULATED validation set) |
| Any accuracy on real packing footage | **Unverified — no recordings exist** |
| Live camera operation, scanner hardware integration | Not implemented; scan feed is a structured file |

## 3. The five highest-impact problems (ranked by effect on the core question)

1. **No real footage.** Every number is simulated. Domain gap of a synthetic-trained detector is
   unknown. → Recording guide + annotator + one-command evaluation are ready; collect 30 clips.
2. **Identity through overlap/occlusion.** Measured: tracker ID swaps when a carried packet passes
   over resting ones, even with perfect boxes. → Appearance verification + Hungarian repair;
   residual cases abstain.
3. **Over-strict path linkage.** Any single missed frame broke a path permanently, turning
   ordinary hand occlusion into abstention (oracle dev: 40/59 correct). → `bridge_ms` (≤ 220 ms,
   the ledger's own documented limit) → 54/58.
4. **Release vs. hover from one top view.** Depth is unobservable; release is inferred from hand
   clearance + stillness inside the opening. → Learned hand class; documented limit
   (docs/OBSERVABILITY.md); recommended physical setup.
5. **Scan-to-packet association.** A scan carries no location. → Strict rule: exactly one
   isolated, hand-free packet on the scan pad within a window, else SCAN_NOT_ASSOCIATED.

## 4. Recommended architecture

See [ARCHITECTURE.md](ARCHITECTURE.md). Keep the ledger as the single decision authority; make
perception replaceable behind the `Observation` interface; measure every perception change with
the oracle ablation so decision errors and perception errors are never confused.

## 5. Stage 1 plan (2–3 days, needs real footage)

| Day | Work | Done when |
| --- | --- | --- |
| 1 AM | Record 30 clips (10 scenarios × 3) in 2 sessions per [CAPTURE.md](CAPTURE.md) | Files hashed in `private/dev` and `private/holdout` |
| 1 PM | Label with `tools/annotator.html` before looking at outputs | `truth.json` + plan patch per clip, `label_source: provisional` |
| 2 AM | Run `evaluate` on dev; sample 200 frames, auto-label with the current detector, correct in CVAT, fine-tune on the T4 | Detector P/R on real dev frames reported |
| 2 PM | Fix the top dev failure mode; freeze config + model hash | One commit tagged `stage1-frozen` |
| 3 | Run once on the locked holdout; write failure analysis | Report with counts, intervals, failures |

## 6. What to record and label

- Phone overhead (landscape, 30 fps, fixed mount), two open containers labelled A and B, a marked
  scan pad, 3–6 distinct packets incl. one lookalike pair, two short order lists.
- First 2 s: empty, still table (calibration for the classical baseline).
- Per clip: one scenario from the list in [CAPTURE.md](CAPTURE.md); say the scenario aloud or note it.
- Labels: `truth.json` (place/remove events with ms, SKU, bag, target), scan rows in
  `plan.json` — both produced by `tools/annotator.html`. Mark hidden events
  `"observable": false`.

## 7. Commands

```sh
python -m checkmate prepare private/dev/clip.mov --session s1 --clip c01 --split dev --out private/dev/c01-input
# annotate with tools/annotator.html, then put clip, plan.json, truth.json in one folder per clip
python -m checkmate evaluate private/dev-set --split dev --out private/results/eval-dev
python -m checkmate analyse PLAN VIDEO --config configs/default.toml --out private/results/run1
python -m checkmate render private/results/run1 VIDEO --out private/results/run1.mp4
```

## 8. Independent work for a team (no file overlap)

| Owner | Task | Touches |
| --- | --- | --- |
| Data 1–2 | Record sessions, consent, hashes, manifest | `private/` only |
| Labelling 1–2 | Annotate clips; second annotator on 20% for agreement | `truth.json` files |
| Perception | Real-frame auto-label → fine-tune → export; detector P/R on real frames | `training/`, `models/` |
| Tracking | Appearance-aware association inside ByteTrack; IDF1 on real tracks | `tracking.py`, tests |
| Decision | Release-vs-hover study on real clips; ledger parameter sweeps on dev only | `ledger.py` via config |
| Evaluation | Session-level bootstrap intervals; per-scenario breakdown | `evaluate.py` |
| Platform | Live camera loop (Continuity Camera) with dropped-frame accounting | new `live.py` |
| Docs/demo | Evidence videos from real runs | `render.py`, docs |
