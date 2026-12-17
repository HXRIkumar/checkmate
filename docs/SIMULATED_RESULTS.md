# Results on SIMULATED clips (18 Dec 2026)

> **SIMULATED.** Every clip was procedurally rendered by `checkmate.synth` with scripted events
> and exact labels. These results verify that the software works end to end and show where it
> fails. They are **not** evidence of accuracy on real packing footage.

## Protocol

- **Data:** `data/sim-v1`, 10 scenarios × 3 simulated sessions (one seed = one session: table,
  bins, lighting, packet designs, hand colour, worker pace). Scenarios mirror docs/CAPTURE.md:
  clean, swap, swap+fix, two-packet swap+fix, remove-and-return, extra unit, hover over the wrong
  bag, hidden transfer, unscanned packet, lookalike swap.
- **Splits:** dev = seed 100 (10 clips, used for every fix tonight); **test = seeds 200 and 201
  (20 clips), locked.** The system was frozen (commit `b1aeec4`, tag `sim-frozen-v1`, config
  digest `0d23df3563ec3d2b`) before the test split was run once.
- **Labels:** independent of the algorithm (written by the generator from the script). A release
  hidden by an occluder is labelled `observable: false`; answering `UNCERTAIN` there scores as
  correct, any right/wrong answer scores as a failure.
- **Methods on identical clips, labels and rules:** scan-only (counts only), classical spatial and
  appearance trackers (existing baseline), learned (YOLO11n + ByteTrack + binder), oracle
  (ground-truth boxes, same tracker/binder/ledger — the perception upper bound).
- Intervals are Wilson 95%. Clips from the same session are correlated; with 2 test sessions the
  intervals are optimistic.

## Locked test split — 20 clips, 117 labelled units, 18 wrong placements, 16 clean orders

### Decisions per unit

| Method | Decision matches label | Decided wrongly | Abstained (`UNCERTAIN`) | Wrong unit flagged | Correction recognised |
| --- | --- | --- | --- | --- | --- |
| scan-only | CLASSICAL_SCANONLY_DEC |
| classical spatial | CLASSICAL_SPATIAL_DEC |
| classical appearance | CLASSICAL_APPEAR_DEC |
| **learned** | **100/116 = 86%** [79–91] | 4/117 = 3% [1–8] | 12/117 = 10% [6–17] | 18/20 = 90% [70–97] | 6/10 = 60% [31–83] |
| oracle boxes | 99/116 = 85% [78–91] | 1/117 = 1% [0–5] | 16/117 = 14% [9–21] | 16/20 = 80% [58–92] | 7/10 = 70% [40–89] |

"Decided wrongly" for the learned method is 4 corrections that were made but not seen
(`WRONG_THEN_CORRECTED` → `CONFIRMED_WRONG_PLACEMENT`): the alert stays open and the packer is
asked to check — the safe direction. **No wrong placement was ever reported as correct, and no
frame showed "verified" while a labelled error was unresolved (0 of 20 clips).**

### Alerts

| Method | Wrong-placement recall | Alert precision | Clean orders with a false alert | Interaction F1 | Release → alert (video clock) |
| --- | --- | --- | --- | --- | --- |
| scan-only | 0/18 (cannot see destinations) | — | — | — | — |
| **learned** | **16/18 = 89%** [67–97] | **16/16 = 100%** [81–100] | **0/16** [0–19] | 0.91 | median 566 ms, p95 567 ms |
| oracle boxes | 15/18 = 83% [61–94] | 15/15 = 100% [80–100] | 0/16 [0–19] | 0.91 | median 566 ms, p95 567 ms |

The two learned misses are the two deliberately hidden releases (`hidden-s200`, `hidden-s201`):
unobservable by construction, kept in the recall denominator by the scorer, answered with a check.
Alert latency includes the ledger's 400 ms stillness dwell.

### Perception and association (frame level)

| Method | Package precision | Package recall | Hand precision | Hand recall | MOTA | IDF1 | ID switches | Scans bound to the right packet |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| learned | 65,807/65,852 (99.9%) | 65,807/66,090 (99.6%) | 10,953/10,961 (99.9%) | 10,953/11,957 (91.6%) | 0.990 | 0.975 | 19 | **114/114** [97–100] |
| oracle | 66,048/66,048 | 66,048/66,090 | 11,957/11,957 | 11,957/11,957 | 0.998 | 0.971 | 20 | 114/114 |

Hand recall loss comes from arms entering at the frame edge (partial hands). The learned
detector has a slightly *higher* IDF1 than the oracle because it still finds packets under
fingers that the oracle drops below 35% visibility.

**Reading the two rows together:** with perfect boxes the decision layer reaches the same
accuracy (99 vs 100 of 116). On simulated data perception is not the bottleneck; association
during corrections and hand-engulfed small packets are.

## Failure analysis (learned, test split, all 15 non-matching units)

| Count | Labelled → predicted | Root cause (traced in tracks vs ground truth) | Category |
| ---: | --- | --- | --- |
| 7 | VERIFIED_CORRECT → UNCERTAIN (path lost) | Session 200's first packet is small (~77×82 px); the grasping hand engulfs it (visibility 0.15) for ~270 ms, longer than the 220 ms bridge, so the visible chain breaks | Occlusion / observability |
| 4 | WRONG_THEN_CORRECTED → CONFIRMED_WRONG | The correction pick-up from a bag beside other packets loses the path; the fix is not verified, the alert stays open | Missed correction (safe side) |
| 2 | VERIFIED_CORRECT → UNCERTAIN (multiple or overlapping) | Two packets placed touching in the same bag | Overlap ambiguity (by design) |
| 1 | VERIFIED_CORRECT → UNCERTAIN (not visible) | Same engulfing grasp during remove-and-return | Occlusion |
| 1 | NONE → UNSCANNED_ITEM | A packet re-detected inside a bag after its track was lost is flagged as unscanned | Association (safe side) |

Evaluation artefact found and fixed: 4,988 package false positives were the burned-in
SIMULATED watermark (white text read as a printed packet). It is now a "don't care" region;
decisions were never affected (commit `a12be64`).

## How the system got here (dev split only)

| Step | Oracle-box dev decisions | What changed |
| --- | --- | --- |
| first end-to-end run | 40/59 | — |
| + crossing detection over coasting tracks, appearance swap repair | — | ByteTrack swaps measured even with perfect boxes |
| + ledger `bridge_ms` 220 ms (opt-in, audited) | 54/58 | dropouts of 1–4 frames under hands broke paths |
| + learned detector, faint box ⇒ "not visible" | learned 52/58 | weak evidence of position ≠ evidence of another identity |
| + relative-motion occlusion rule | learned dev: recall 8/9, precision 8/8, 0/8 clean false alerts | partly covered boxes jitter |

## Not yet measured

Real footage; live camera capture and dropped frames; operator behaviour; opaque bags; more than
two sessions; lookalike identical units across orders. The next locked split after any change to
the system must be a new session (e.g. seeds 300/301), because this test split has now been seen.
