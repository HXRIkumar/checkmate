# Real-footage results (19 Dec 2026)

Every number here is on **REAL** recordings from Hari's station camera (docs/REAL_FOOTAGE.md).
Session 1 (12 clips) is development: training, tuning and every design decision. Session 2 (6
clips, phone taken down and re-mounted) is the locked test: labelled twice independently, the
labels committed first, and run once with the frozen system (`tools/run_locked_test.sh`).

## 1. Locked test: session 2, run once

TBD-TEST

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
| **R5 detector (frozen: `configs/real-v1.toml`)** | TBD-R5 | TBD-R5 | TBD-R5 | TBD-R5 | TBD-R5 | TBD-R5 |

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

## 3. Detector rounds

Validation: 237 frames of three practice clips never trained on (`s1-clean-2`, `s1-two-at-once`,
`s1-hover`). Labels are machine labels (Grounding DINO teacher, v6 cross-check, rule audit,
catalogue completion, visual spot checks), not person-reviewed. Same scorer for every row
(`training/real_ap.py`: AP at IoU 0.5; found / false at the runtime threshold 0.5).

TBD-R5-TABLE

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

On the locked test: TBD-SKU

## 5. Speed

TBD-SPEED

## Limits of these numbers

- One table, one camera position per session, one person, 7 products, 6 test clips: this shows
  the system works on this station, not across stores.
- All labels are by AI agents; two independent passes agreed on all 65 test events, but no
  person has reviewed them (`label_source: provisional`).
- The scan feed is the labelled scan times (what a scanner would log), not scanner hardware.
- The catalogue holds only these 7 products; recognition among hundreds is untested.
