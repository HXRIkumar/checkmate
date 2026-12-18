# Results on SIMULATED clips (18 Dec 2026)

> **SIMULATED.** Every clip was procedurally rendered by `checkmate.synth` with scripted events
> and exact labels. These results show that the software works end to end and where it fails.
> They are **not** evidence of accuracy on real packing footage.

## Protocol

- **Scenarios** (mirroring docs/CAPTURE.md): clean, swap, swap + fix, two-packet swap + fix,
  remove and return, extra unit, hover over the wrong bag, hidden transfer, unscanned packet,
  lookalike swap. One seed = one simulated session (table, bins, light, packet designs, hand
  colour, pace; from sim-v2 on also **bag and scan-pad geometry**).
- **One fresh locked split per system version.** Every change was developed on dev clips only,
  frozen and tagged, then run **once** on a test split it had never seen. A split that has been
  seen is declared development data afterwards and never reported as a test again.

| System | Tag | What changed | Locked test split (first and only look) |
| --- | --- | --- | --- |
| v1.0 | `sim-frozen-v1` | learned pipeline (YOLO11n + ByteTrack + binder), developed on fixed layout | sim-v1: seeds 200, 201, fixed layout |
| v1.1 | (commit `4025b78`) | fixes from an independent review: no premature unscanned check, re-link while a track coasts, local swap repair | sim-v2: seeds 300, 301, per-session layouts |
| v1.2 | `sim-frozen-v1.2` | ledger overlap limit for per-packet detections (0.30 → 0.80) | sim-v3: seeds 400, 401 |
| v1.3 | `sim-frozen-v1.3` | hand-carry continuity as explicitly *inferred* evidence | **sim-v4: seeds 500, 501** |

- **Scoring** (identical code for every method): labels written by the generator independently
  of the algorithm; units paired by unit id; a unit whose release is labelled
  `observable: false` is correct **only** if answered UNCERTAIN; any decisive state that disagrees
  with the label counts as "decided wrongly", including spurious decisions with no labelled unit.
  Intervals are Wilson 95%; clips within a session are correlated, so they are optimistic.
- Learned runs use `configs/mac-coreml.toml` (decisions identical to the FP32 CPU path on all 59
  dev units, see BENCHMARKS.md).

## Headline — system v1.3 on the locked sim-v4 split

20 clips, 2 sessions, 117 labelled units (2 hidden), 18 wrong placements, 12 correctly packed
and 8 wrongly packed clips.

### Seal decision per clip (what the packer experiences)

| Method | Wrongly packed clips blocked | Correctly packed clips released |
| --- | --- | --- |
| Scan-only (counts) | **0/8** [0–32%] | 10/12 |
| **Learned v1.3** | **8/8** [68–100%] | **9/12** [47–91%] |
| Oracle boxes (perception upper bound) | 8/8 | 10/12 |

### Decisions per unit

| Method | Decided correctly | Decided wrongly | Abstained (observable) | Hidden → UNCERTAIN | Wrong unit flagged | Correction recognised |
| --- | --- | --- | --- | --- | --- | --- |
| Scan-only | 94/116 | 20/116 | 0/114 | 0/2 | 0/18 | 0/10 |
| **Learned v1.3** | **113/116** [93–99%] | **2/116** [0–6%] | 1/114 | **2/2** | **18/18** [82–100%] | 8/10 [49–94%] |
| Oracle boxes | 111/116 | 4/117 | 2/114 | 0/2 † | 18/18 | 9/10 |

† The oracle's ground-truth hand boxes ignore occluders, so it "sees" the hand through the
hidden-transfer occluder and infers the carry; this is a label artefact. The learned detector
cannot see through the occluder and answers UNCERTAIN, as intended.

### Alerts, perception, timing (learned v1.3)

| Wrong-placement recall | Alert precision | Clean orders with a false alert | Release → alert | Scan → packet | Re-links checked | Package P / R | Hand R | MOTA / IDF1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 16/18 (both misses are the hidden releases) | 16/16 | 0/16 | median 533 ms, p95 542 ms (incl. 400 ms dwell) | 114/114 | 11/11 | 99.9% / 99.8% | 89% | 0.994 / 0.972 |

Per session: sim-500 56/58 units, 4/6 released, 4/4 blocked; sim-501 57/58 units, 5/6
released, 4/4 blocked.

Detector v2 (trained before this split was evaluated, see MODEL.md) in the same frozen v1.3
system on the same split: 8/8 blocked, 10/12 released, 112/116 units correct, 2/116 decided
wrongly, recall 16/18, precision 16/16, 0/16 clean false alerts, IDF1 0.985 — equal within noise,
with far better specificity on real photos. The three non-matching units: one abstention (path lost while hovering)
and two corrections that were made but not seen (the alert stays open — the safe direction).

## How the system got here — every row is a first look at a fresh split

| System | Split | Wrong clips blocked | Correct clips released | Units correct | Decided wrongly | Abstained | Corrections |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v1.0 | sim-v1 | 8/8 | 4/12 | 102/116 | 5/117 | 10/114 | 6/10 |
| v1.1 | sim-v2 | 8/8 | 2/12 | 92/116 | 5/119 | 22/114 | 7/10 |
| v1.2 | sim-v3 | 8/8 | 5/12 | 94/116 | 0/116 | 22/114 | 8/10 |
| **v1.3** | **sim-v4** | **8/8** | **9/12** | **113/116** | **2/116** | **1/114** | **8/10** |

The splits differ (sim-v1 has one fixed layout; sim-v2 onwards vary the geometry per session),
so rows are not a controlled ablation. They are the honest history: v1.1 exposed that the
decision layer had been tuned on one geometry; the oracle (perfect boxes) failed the same way,
which located the problem in association, not detection.

### What each step fixed (diagnosed on development data only)

| Step | Measured problem | Evidence | Fix |
| --- | --- | --- | --- |
| v1.0 | ID swaps when a carried packet passes over resting ones | oracle runs still swapped identities | crossing detection, appearance verification, Hungarian repair |
| v1.0 | one missed frame broke a path forever | dropouts of 1–4 frames under hands; ledger's own documented gap limit is 220 ms | opt-in `bridge_ms` |
| v1.1 | persistent false "unscanned item" before re-linking was possible | reviewer probe: alarm at +759 ms, re-link at +1,023 ms | no alarm near a lost/coasting unit; re-link while coasting |
| v1.2 | correct clips held: packets resting close together were "ambiguous" | first hypothesis (box corners) **refuted**: in all 118 ambiguous frames the packets truly overlapped (visibility ~0.5); the learned path still reports two boxes and re-verifies identity | `ambiguous_overlap` 0.80 for per-packet detections (0.30 kept for the classical tracker) |
| v1.3 | small packets engulfed by the carrying hand for ~1 s | 13 of 18 dev failures in one session | the hand's box as an *inferred* observation: links identity only, never places or removes; decisions marked `inferred_carry_ms` |

## Classical baseline (existing foreground + SIFT trackers), sim-v2 test

| Tracker | Wrong clips blocked | Correct clips released | Units correct | Abstained | Wrong placements flagged |
| --- | --- | --- | --- | --- | --- |
| spatial | 8/8 | 0/12 | 2/116 | 112/114 | 0/18 |
| appearance | 8/8 | 0/12 | 2/116 | 112/114 | 0/18 |

Safe but not useful: on scenes with sleeved arms and shadows the foreground blobs merge, the
trackers abstain on nearly every unit and the operator would have to check every bag.

## Earlier results kept for the record

- sim-v1 dev history (oracle boxes): 40/59 → 54/58 decisions after the v1.0 association fixes.
- Evaluation artefact found and fixed: 4,988 package false positives were the burned-in
  SIMULATED watermark (white text read as a printed packet); now a "don't care" region.
- An independent review (18 Dec) found metric issues in the first version of this document
  (hidden events, seal outcome, unit pairing, spurious decisions). All numbers here use the
  corrected scorer; the first frozen run (v1.0) was re-scored from its stored evidence.

## Not yet measured

Real footage; live camera capture; opaque bags; full stacking (a packet completely covered by a
later one is not visible, so its order cannot be verified at the end); more than two sessions per
split; identical units across orders. Real-photo probe of the detector: see MODEL.md.
