# Real-footage results (19 Dec 2026)

Every number here is on **REAL** recordings from Hari's station camera (docs/REAL_FOOTAGE.md).
Session 1 (12 clips) is development: training, tuning and every design decision. Session 2 (6
clips, phone taken down and re-mounted) is the locked test: labelled twice independently, the
labels committed first, and run once with the frozen system (`tools/run_locked_test.sh`).

## 1. Locked test: session 2, run once

6 clips recorded after the phone was re-mounted: clean x2, swap-and-fix (two products in the wrong
box, both fixed), a product left in the wrong box, an extra unscanned product, an empty table. 31
items, 3 of them put in the wrong box. Frozen system: commit `fe07ab0`, tag `real-frozen-v1`,
`configs/real-v1.toml`. Same clips, labels and scorer for every column; brackets are Wilson 95%.

| | Scan counts only ¹ | Simulator-tuned v1.3 (before) | **Frozen real-v1** |
| --- | ---: | ---: | ---: |
| Items decided correctly | 27/31 | 1/31 | **28/31** [75-97%] |
| Items decided wrongly | 3 | 34 ² | 2 |
| Products put in the wrong box, caught | 0/3 | 0/3 | **3/3** |
| Corrections recognised and verified | 0/2 | 0/2 | **2/2** |
| Wrongly packed clips blocked | 1/3 | 3/3 ³ | **3/3** |
| Correctly packed clips released | 3/3 | 0/3 | **2/3** |
| Clean orders with a wrong-box or extra alarm | - | 0/5 | **0/5** |
| Interaction F1 | - | 0.00 | **0.94** |
| Alarm after the mistake, median / p95 | - | - | **433 / 523 ms** |

¹ counts scans only; it cannot see where any product went. ² mostly false "unscanned item"
decisions. ³ blocked every clip, right or wrong.

Every alarm named the right product: P1 left in B, P7 ("unscanned, looks like P7"), and both swap
fixes were verified within 0.6 s of the labelled release.

The four errors, as they are:
- `s2-clean-2`: the sticky-note pack was detected in two parts again, the loose part raised a
  false "unscanned item" alarm, and a correct order was held back.
- `s2-wrong-left`: the milk biscuit and the peanut bar were not seen clearly at the end
  ("uncertain"), and the biscuit raised a false unscanned alarm. The clip was rightly blocked
  anyway: P1 was left in B and that was caught.
- `s2-extra`: the sticky notes were uncertain at the end; the clip was rightly blocked anyway.

### Second look: real-v2 on the same test clips (19 Dec, evening)

**Not a fresh test.** These six clips had already been used once, and the errors above were known
when real-v2 was built. Its changes were developed and checked on practice clips only, the label
hashes were unchanged, and it ran on the test clips once (tag `real-frozen-v2`,
`configs/real-v2.toml`). The headline result stays the locked 28/31; new footage is needed for
another unbiased number.

| | Locked test, real-v1 | Second look, real-v2 |
| --- | ---: | ---: |
| Items decided correctly | 28/31 [75-97%] | 30/31 [84-99%] |
| Items decided wrongly | 2 | 2 |
| Products put in the wrong box, caught | 3/3 | 3/3 |
| Corrections recognised and verified | 2/2 | 2/2 |
| Wrongly packed clips blocked | 3/3 | 3/3 |
| Correctly packed clips released | 2/3 | 2/3 |
| Clean orders with a wrong-box or extra alarm | 0/5 | 0/5 |
| Interaction F1 | 0.94 | 0.97 |
| Alarm after the mistake, median / p95 | 433 / 523 ms | 433 / 523 ms |

Still wrong: the false "unscanned item" alarm on the sticky notes in `s2-clean-2`, which holds back
a correct order, and the milk biscuit in `s2-wrong-left` (uncertain, plus a false unscanned
alarm). They were left alone: fixing them from these clips would use up the test.

## 2. What changed the decisions: practice clips (session 1)

10 scripted clips: clean x2, swap-and-fix, take-out-and-return, extra item, missed scan, two at
once, hover, hidden carry, empty table. 55 scanned units; 6 clips packed correctly, 4 not (an
extra item, an item never scanned, a product carried hidden into the wrong box, an empty table).

| System | Units decided correctly | Decided wrongly | Correct clips released | Wrong clips blocked | Wrong placements caught | Clean orders falsely alerted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v6 + simulator logic v1.3 ¹ | 0/55 | 39 | 0/7 | 3/3 ² | 0/3 | 0/13 |
| R1 detector + v1.3 logic ¹ | 11/55 | 50 | 0/7 | 3/3 ² | 1/3 | 1/13 |
| + hand-off from the carrying hand ¹ | 24/55 | 31 | 0/7 | 3/3 ² | 1/3 | 0/13 |
| + catalogue identity ¹ | 29/55 | 13 | 0/7 | 3/3 | 1/3 | 0/13 |
| + recognition re-links a broken path ¹ | 48/55 | 14 | 4/7 | 3/3 | 3/3 | 0/13 |
| + lets go of a track showing another product | 53/55 | 7 | 4/6 | 4/4 | 3/3 | 0/13 |
| R4 detector + immediate re-link of a recognised packet | 53/55 | **0** | 5/6 | 4/4 | 3/3 | 0/13 |
| **R5 detector + alarm only when every scanned copy is accounted for (frozen: `configs/real-v1.toml`)** | **54/55** | 1 | 5/6 | 4/4 | 3/3 | 0/13 |
| **+ one box per split pack, stolen tracks released while packets touch (`configs/real-v2.toml`)** | **55/55** | **0** | **6/6** | 4/4 | 3/3 | 0/13 |

¹ scored before the evaluator counted an item that was never scanned as an expected
"unscanned item" (it concerns only the missed-scan clip, which then counted as packed
correctly). ² blocked for the wrong reason: almost every unit was uncertain or flagged.

What each step fixed, in order:

1. **Detector.** v6 (synthetic + public photos) saw nothing in the cardboard trays and missed
   white bottles on the white pad. 783 auto-labelled real frames fixed that (next section).
2. **Hand-off.** A product hidden in the carrying hand comes back as a new track where the hand
   was a moment ago: the binder keeps 1.5 s of the carrier's positions and links them.
3. **Identity = which product.** Colour histograms fail across the pad-to-cardboard change
   (same unit median correlation 0.55). DINOv2 against one photo per product names 52/52 crops
   on the pad and 51/54 in the trays; that became the identity the binder and ledger use. Units
   of one product are interchangeable for an order, so this is also the right granularity.
4. **Recognition can re-link a path.** The ledger's 220 ms gap rule protects *anonymous* tracks
   from hidden swaps; a packet recognised as the scanned product answers that question directly.
   Each such re-link is an audited event; the placement itself still needs its own dwell.
5. **Tracks that change product.** ByteTrack twice moved a resting product's track onto the
   packet that landed beside it. A unit whose track shows another product for 400 ms lets go.
6. **The re-link race.** The re-link searched near the last sighting; a hand crosses the table
   faster. A newly appeared, recognised packet now links at once (removed 5 of 5 false alarms).
7. **One product, one box (real-v2).** The sticky-note pack was still found as card and notes when
   it lay at an angle. A package box that contains others now absorbs them, and the best part
   counts as a second vote for the whole. On 222 labelled frames of the turned pack, "only half
   found" fell from 62 to 6 and "whole pack found" rose from 111 to 205; other products lost
   stayed at 13 of 4,645. (These counts were taken before the second vote was added.)
8. **Stolen tracks while packets touch (real-v2).** The check in step 5 was off while packets
   touched. It now runs there too, unless the product it sees is already accounted for.

55/55 is on clips the system was tuned on: it shows no known practice error is left, not how it
will do on new footage.

## 3. Detector rounds

Validation: 237 frames of three practice clips never trained on (`s1-clean-2`, `s1-two-at-once`,
`s1-hover`). Labels are machine labels (Grounding DINO teacher, v6 cross-check, rule audit,
catalogue completion, visual spot checks), not person-reviewed. Same scorer for every row
(`training/real_ap.py`: AP at IoU 0.5; found / false at the runtime threshold 0.5).

| Detector | Real training frames | Product AP50 | Found / false | Hand AP50 | Found / false | GPU time |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| v6 (YOLO11n) | none | 0.659 | 676 / 53 | 0.608 | 95 / 11 | - |
| YOLO26n | none | 0.759 | 850 / 26 | 0.590 | 78 / 6 | - |
| RF-DETR Nano | none | 0.881 | 1,268 / 229 | 0.875 | 218 / 32 | - |
| R1: v6 fine-tuned | 783 | 0.987 | 1,413 / 50 | 0.962 | 258 / 16 | T4, 9.7 min |
| R2: + 2,000 composites | 783 + 2,000 | 0.984 | 1,395 / 56 | 0.972 | 259 / 16 | T4, 34.6 min |
| R4: split pack labels rebuilt | 783 | 0.982 | 1,403 / 45 | 0.969 | 257 / 17 | M4 GPU, 42 min |
| **R5: + missing labels restored** | 783 | **0.988** | **1,423** / 48 | 0.965 | 257 / 24 | M4 GPU, 42 min |

Of 1,463 products and 277 hands, on the final validation labels. AP50 hardly separates R1 to R5
(a box over half the sticky-note pack still counts as a hit); the practice-clip decisions above
do. R3 (a targeted re-label) was lost when the free Colab machine was recycled.

Label repairs that mattered, all found by looking at the system's mistakes:
- the sticky-note pack was labelled in two parts (card and notes), so the detector learned to
  output two packets: `training/merge_split_products.py` rebuilt 400 boxes from its photo;
- the teacher missed the pack next to the biscuit for half a minute, so the detector learned to
  ignore it there: `training/complete_labels.py` restored 137 of those labels, only where the
  catalogue still recognises the same product in the same place.
Copy-paste composites (R2, 2,000 images) did not improve the decisions and were not kept.

## 4. Product recognition at the scan pad (practice clips)

At every scan, the product on the pad is cropped and matched to the nearest product photo.
Leave-one-clip-out over the practice clips, 53 scans, crop found 53/53:

| Embedding | 1 photo per product | + crops from other clips |
| --- | ---: | ---: |
| DINOv2-small | **53/53** | **53/53** |
| HSV colour histogram | 43/53 | 52/53 |

On the locked test (session 2, run once): the product on the pad was found in 30/30 scans and
named correctly in **30/30** from one photo per product (27/30 for the colour histogram).

## 5. Speed

End to end on the M4 MacBook, practice clip `s1-clean-1` (1,230 frames), four runs each with the
two versions taking turns; iCloud sync was running, so the machine was not idle. Medians:

| Per frame | real-v1 | real-v2 |
| --- | ---: | ---: |
| **Frames per second** (range of the runs) | 29.3 (28.2-31.3) | **42.8** (41.0-43.6) |
| Video decoding | 8.4 ms | 2.3 ms |
| Detector (Core ML) | 3.7 ms | 4.1 ms |
| Binding with product recognition, mean / p95 | 20.8 / 68.4 ms | 15.5 / 50.1 ms |
| Latency after decoding, mean / p95 | 25.5 / 73.2 ms | 20.9 / 55.6 ms |

On average that is faster than a 30 fps camera. Single frames are not: when several packets are
recognised in one frame it can take over 50 ms, and those frames queue briefly. The same v1 clip
measured 22.6 fps on a busier machine that morning, so compare only numbers taken together.

- Decoding uses several threads; a test pins the pixels to a single-threaded decode.
- The recogniser is a leaner export of the same network (position embeddings fixed at export, last
  block computed for one token only) and matches PyTorch to 3e-5.
- Tried and rejected: a 168 px recogniser. It was as accurate on 165 single crops and reached
  51.7 fps, but was less sure after a hand hid a packet and missed a wrong placement in `s1-hidden`.

## Limits of these numbers

- One table, one camera position per session, one person, 7 products, 6 test clips: this shows
  the system works on this station, not across stores.
- All labels are by AI agents; two independent passes agreed on all 65 test events, but no
  person has reviewed them (`label_source: provisional`).
- The scan feed is the labelled scan times (what a scanner would log), not scanner hardware.
- The catalogue holds only these 7 products; recognition among hundreds is untested.
