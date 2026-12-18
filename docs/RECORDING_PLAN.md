# First real recording session — shot list

About 30–40 minutes of work with ordinary household items. [CAPTURE.md](CAPTURE.md) is the
detailed reference; this page is the checklist. Every take is short, continuous and unedited.

## What you need

- **6 small packaged items** (biscuit or noodle packets, tea or soap boxes, toothpaste, chocolate
  bars, medicine boxes…). Ideally **two look-alikes**: same brand, different flavour or colour.
  Call them P1–P6; **P1 and P4 are the look-alikes**. Plus **one extra item** (P7) used only as
  "unknown".
- **Two open containers** side by side: cardboard boxes, trays or open bags. Left = **A**,
  right = **B**. Orders: A gets P1, P2, P3; B gets P4, P5, P6.
- **A sheet of paper** in front of them, lower centre of the picture: the "scan pad". Showing an
  item there alone, hand away for one second, is a scan.
- **Phone fixed overhead** (tripod, shelf, or taped to a stack of books), **landscape, 1080p,
  30 fps**, steady light. Both containers, their bottoms and the pad must be fully in view.
  Do not touch the phone during a session.

Keep faces, addresses and screens out of frame. Only hands. No audio needed.

![Recording layout: top-down view, side view, simulated reference](assets/recording-layout.jpg)

**iPhone settings** (once, before session 1):
- Settings → Camera → Formats → **Most Compatible** (H.264; avoids HEVC/HDR decoding issues).
- Settings → Camera → Record Video → **1080p at 30 fps**, **HDR Video off**; Action mode and
  Cinematic off.
- In the Camera app: landscape, 1× lens (not 0.5×), then **long-press the table to lock focus
  and exposure (AE/AF LOCK)** so brightness does not pump when hands enter.
- Do not zoom or move the phone during a session. Start recording, wait 2 s, act, wait 2 s, stop.

## Session 1 — development (used for training and tuning)

| # | File name | Length | What to do |
| --- | --- | --- | --- |
| 1 | `s1-empty` | 5 s | Empty table, empty containers, no hands. |
| 2 | `s1-free-1` | 60 s | Free handling for the detector: pick up, turn, move, stack and slide all 7 items around the table and in/out of the containers, one and two hands. |
| 3 | `s1-free-2` | 60 s | Same with different hand positions, sleeves, partly covering items, items touching. |
| 4 | `s1-clean-1` | ~40 s | Pack correctly: scan P1 → put in A, scan P4 → B, P2 → A, P5 → B, P3 → A, P6 → B. Hand clear ~1 s after each release. |
| 5 | `s1-clean-2` | ~40 s | Correct again, different order (P6, P3, P5, P2, P4, P1). |
| 6 | `s1-swap` | ~50 s | Scan P1 → put in **B**, scan P4 → put in **A** (wrong), pack the rest correctly, pause 2 s, then fix: move P1 to A, then P4 to B. |
| 7 | `s1-remove` | ~45 s | Pack P2 into A, take it back out onto the table, return it to A, finish the order correctly. |
| 8 | `s1-extra` | ~45 s | Pack all six correctly, then drop P7 into A **without scanning** it. |
| 9 | `s1-missed-scan` | ~40 s | Pack all six, but skip the scan for P5 (put it straight into B). |
| 10 | `s1-two-at-once` | ~40 s | Scan P2 and P5 separately, carry both together in one hand, then put P2 in A and P5 in B. |
| 11 | `s1-hover` | ~40 s | Hold P3 above B for about a second without letting go, then place it in A. Pack the rest. |
| 12 | `s1-hidden` | ~40 s | Carry P4 fully covered by your hand to a container. Write down where it really went. |

## Session 2 — held-out test (never trained on)

Pick the phone up, set it up again slightly differently (a bit higher or rotated, other light
if you can), and swap the containers' places if convenient (still left = A).

| # | File name | What to do |
| --- | --- | --- |
| 13 | `s2-empty` | 5 s empty scene. |
| 14 | `s2-clean-1` | Correct packing, any order. |
| 15 | `s2-clean-2` | Correct packing, another order. |
| 16 | `s2-swap` | P2 into B and P5 into A (wrong), rest correct, then fix both. |
| 17 | `s2-wrong-left` | P1 into B and **leave it wrong** to the end (the system must block this order). |
| 18 | `s2-extra` | Correct packing, then an unscanned P7 into B. |

## Notes to write down (a text file or chat message is fine)

- What P1–P7 are (one line each), and which container is A.
- Any take where something went differently from the plan, and the real final container of
  every item in `s1-hidden`.

## Hand-over

Copy the originals (AirDrop or cable, **not** WhatsApp, which recompresses) into
`private/inbox/` in this folder. Names can be rough; the notes tell me which is which. From
there: auto-labelling with a text-prompted detector (you review boxes instead of drawing them),
fine-tuning on session 1, and one locked evaluation on session 2.
