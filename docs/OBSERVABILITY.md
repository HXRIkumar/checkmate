# What one overhead camera can establish

CHECKMATE separates **observed** facts from **inferred** ones. A decision of VERIFIED_CORRECT,
CONFIRMED_WRONG_PLACEMENT or WRONG_THEN_CORRECTED requires an unbroken visible chain:

```
scan ──► isolated packet on the scan pad ──► visible path ──► release inside a bag opening
          (exactly one, no hand on it)        (no gap > 220 ms,   (hand clear, still for
                                               no ambiguous        400 ms, fully inside
                                               overlap)            the bag interior)
```

If any link is missing, the answer is UNCERTAIN (or SCAN_NOT_ASSOCIATED), never a guess.

## Link by link

| Link | What the camera sees | When it fails | What the system does |
| --- | --- | --- | --- |
| Scan → packet | One packet alone on the marked scan pad at the scan time | Two packets on the pad, hand still on the packet, scan before the packet arrives | Waits up to `scan_window_ms`; then **SCAN_NOT_ASSOCIATED** |
| Identity in transit | Detector box + ByteTrack identity, gaps under 220 ms | Hand covers > ~65% of the packet; two packets overlap; packet leaves frame | Short gaps bridged only by the tracker's own matched detections. Overlaps: carried-over-resting is resolved (resting one treated as occluded); identities re-verified by appearance afterwards and swaps repaired. A packet that vanishes inside the hand carrying it is followed through that hand as **inferred** evidence (up to 2.5 s): identity only, never a placement or removal, and the decision is marked. Otherwise **UNCERTAIN (path lost / weak identity)** |
| Release | Packet box fully inside the bag interior, still, no hand box on it | Hand hovering, packet held above the bag (depth is not observable from one top view), opaque bag swallows the packet instantly | No release is recorded while a hand touches the packet. A hover never counts. |
| Destination | Which bag interior contains the released packet | Bag opening hidden, bag walls occlude the interior, bags touching | Interior regions must be disjoint and calibrated; packets on a rim are "rim", not "in" |
| Correction | Removal (packet visibly outside the old bag ≥ 100 ms) then a new verified release | Removal while hidden | A hidden removal cannot clear a warning; the warning stays until a visible correction |
| Unscanned packet | A packet settles in a bag without any scan bound to it | Packet entirely hidden on entry | Persistent **UNSCANNED_ITEM** check (if seen); invisible entries are not claimed |

## Limits that no algorithm in this repository removes

1. **Depth.** A single top view cannot prove that a packet touched the bottom of a bag. Release is
   inferred from hand clearance + stillness inside the opening. A packet held still by a
   gripper that is not hand-shaped would defeat this.
2. **Opaque bags.** If a poly bag closes over the packet the moment it enters, the camera only sees
   the packet crossing the opening. CHECKMATE then reports the *entry*, not the bag contents.
   Contents of a bag are never inferred from what went in earlier.
3. **Hidden handoffs.** Anything that happens under a hand, a sleeve or another packet is not
   observed. The simulated `hidden` scenario labels such a release `observable: false`; the
   correct system answer is UNCERTAIN and the evaluator scores it that way.
4. **Identical packets.** Two units of the same product cannot be told apart visually; identity
   then rests entirely on an unbroken track. The lookalike scenario measures this.

## Recommended physical setup (cheap changes with large effect)

- Camera **directly overhead**, 1.0–1.3 m, whole table plus both bag openings in frame, fixed
  mount (the alignment check stops the run if it moves).
- **Open, rigid containers** (totes or boxes) with a visible interior and a contrasting rim; keep
  openings separated by ≥ 5 cm so interiors are disjoint.
- A **marked scan pad** away from both openings; scan one packet at a time and lift the hand
  before scanning.
- Diffuse lighting to avoid hard hand shadows that look like packets.
- If opaque bags are mandatory: hold bags open in a frame so the opening stays visible for at least
  half a second after release, or add a second camera / a weight sensor per bag (out of scope
  here; listed as a future option).
