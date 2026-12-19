# Real-footage results (live log, 19 Dec 2026)

Every number here is on **REAL** recordings from Hari's station camera. Session 1 (12 clips)
is development: training, tuning and every design decision. Session 2 (6 clips, camera
re-mounted) is the locked test, run once per frozen system (see `docs/REAL_FOOTAGE.md`).

## 1. Detector rounds: real validation frames

Validation = 237 frames of three session-1 clips never trained on (`s1-clean-2`,
`s1-two-at-once`, `s1-hover`; 1,496 products, 277 hands). Labels are machine labels (Grounding
DINO, v6 cross-check, rule audit, visual spot checks), not person-reviewed. Same scorer for
every row (`training/real_ap.py`: AP50, and objects found at the runtime threshold 0.5).

| Round | Starts from | Real training data | Product AP50 | Hand AP50 | Products found | Hands found | T4 time |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| R0 | v6 (YOLO11n) | none (synthetic + public photos) | 0.690 | 0.608 | 717/1,496 | 95/277 | - |
| R0 | YOLO26n | none | 0.756 | 0.590 | 843/1,496 | 78/277 | - |
| R0 | RF-DETR Nano | none | 0.905 | 0.875 | 1,302/1,496 | 218/277 | - |
| **R1** | v6 | 783 real frames | **0.964** | **0.962** | 1,411/1,496 | 258/277 | 9.7 min |
| R2 | v6 | R1 + 2,000 copy-paste composites | 0.961 | 0.972 | 1,397/1,496 | 259/277 | 34.6 min |

R2 (composites) is a wash on product AP50 and slightly better on hands and box tightness
(Ultralytics mAP50-95 0.894 vs 0.882). R3 (sticky-note relabel: Grounding DINO prompted for
"sticky notes", adopted under the same audit rules) trained, but the free Colab VM was recycled
before its weights were downloaded; not rerun, since detection is no longer the bottleneck.

## 2. End-to-end decisions: development clips

10 scripted session-1 clips (clean x2, swap-and-fix, take-out-and-return, extra item, missed
scan, two at once, hover, hidden carry, empty table): 55 scanned units, 7 correctly packed
clips, 3 wrongly packed. Decisions are per unit (verified, wrong placement, corrected, missing,
uncertain, unscanned item); a clip is released for sealing only when every unit is verified.

| System | Correct clips released | Wrong clips blocked | Units decided correctly | Wrong-placement recall |
| --- | ---: | ---: | ---: | ---: |
| scan totals only (no camera) | 6/7 | 1/3 | 50/55 | 0/3 (cannot see bags) |
| R0: v6 + logic v1.3 (tuned in simulation) | 0/7 | 3/3* | 0/55 | 0/3 |
| R1 detector + logic v1.3 | 0/7 | 3/3* | 11/55 | 1/3 |
| R1 + v1.4 hand-off (carrier trail), HSV | 0/7 | 3/3* | 24/55 | 1/3 (precision 1/1, 0/13 clean orders alerted) |
| R1 + v1.4, DINOv2 pairwise 0.65/0.50 (first hand-off) | 0/7 | 3/3* | 18/55 | 2/3, but 5/13 clean orders falsely alerted |
| R1 + v1.4 trail hand-off, DINOv2 pairwise 0.65/0.50 | 0/7 | 3/3* | 27/55 | 1/3, 2/13 clean orders falsely alerted |
| R1 + v1.4 trail hand-off, HSV, carry_coverage 0.15 | 0/7 | 3/3* | 25/55 | 1/3 (precision 1/1, 0/13 clean orders alerted) |

Measured re-ID separability on 106 real crops (pad vs bag): DINOv2 same-unit median 0.83 vs
different-product median 0.32 (p99 0.82); HSV 0.55 vs 0.04 (p99 0.88). Product recognition by
catalogue photo (1-shot, pipeline resolution): 52/52 on the pad, 51/54 in the bags. Next:
`binding.appearance = "catalog"` (identity = which catalogue product), implemented, not yet run.

\* blocked, but for the wrong reasons: almost every unit was uncertain or flagged.

**Why the simulator-tuned system fails on real footage** (traced in the binding logs): v6 does
not see products inside the real trays or white bottles on the white pad (0 detections for
P1 in A, P4 in B), so scans stay unbound. With the R1 detector every product is seen, but a
product hidden in the carrying hand reappears in the box as a new track, and the colour
histogram re-link (threshold 0.80, measured from the last *seen* position on the pad) is too
strict across the pad-to-cardboard background change: the item is flagged "unscanned" first.

## 3. Which product is on the pad? (development)

At every labelled scan, the R1 detector's box on the pad (53/53 found) is cropped and matched
to the nearest product prototype. Leave-one-clip-out over the 10 development clips:

| Embedding | 1-shot (one reference photo per product) | Few-shot (+ other clips' crops) |
| --- | ---: | ---: |
| DINOv2-small (self-supervised) | **53/53** | **53/53** |
| HSV colour histogram | 43/53 | 52/53 |
