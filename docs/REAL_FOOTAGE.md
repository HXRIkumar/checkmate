# Real footage: recordings, labels and the locked test

The real recordings Hari made for CHECKMATE (19 Dec 2026), how they were labelled, and the rules
that keep the test session honest. Recordings stay in `private/` (git-ignored); this page and
the label hashes below are public.

## Recordings

| Session | Split | Clips | Length | Camera |
| --- | --- | --- | --- | --- |
| `s1` | development | 12: empty, free-1, free-2, clean-1, clean-2, swap, remove, extra, missed-scan, two-at-once, hover, hidden | 530 s | iPhone overhead, 1080p30 |
| `s2` | **held-out test** | 6: empty, clean-1, clean-2, swap, wrong-left, extra | 203 s | phone taken down and re-mounted (new pose) |

Ingest (`tools/ingest_footage.py`): an iPhone pointing straight down writes an unreliable
rotation tag (all clips say -90°, the content is landscape), so the tag is ignored and a fixed
180° turn puts the packer's side at the bottom. Each clip is re-encoded once (x264 CRF 16, no
audio) and prepared with `checkmate prepare`. `private/{dev,holdout}/manifest.json` maps every
clip to its original file and both SHA-256 hashes.

Products (reference photos in the footage folder):

| SKU | Product | Order |
| --- | --- | --- |
| P1 | Aqualogica body mist (white roll-on bottle) | A |
| P2 | Sticky notes | A |
| P3 | Milk biscuit packet | A |
| P4 | Fenlong drops (small white dropper bottle) | B |
| P5 | Haldiram's Moong Dal | B |
| P6 | SAS peanut bar | B |
| P7 | Sweet box | none (the extra item) |

Layout (both sessions): box A = dark tray top left, box B = light tray top right, scan pad =
white board bottom right, products start on the table bottom left. The white pad makes P4, a
white bottle, the hardest product to see.

## Labels

- **Regions** are measured once per session on the empty clip (camera calibration, as any
  installation would do) and drawn back on the frames to check them.
- **Events**: `scan` = a product left alone on the pad; `place` = released into a box;
  `remove` = lifted out of a box. Time = the last frame in which the hand still touches the
  product + 100 ms, read from 1 fps contact sheets and then 200 ms zoom strips
  (`tools/contact_sheet.py`). Scoring credits an alert only *after* the labelled time, so
  times are never rounded late.
- **Scan feed**: the labelled scan times stand in for the point-of-sale log (time + SKU only;
  the order a SKU belongs to comes from the order list), written by `tools/write_labels.py`.
- **Who labelled**: Claude (an AI) from the video frames. The test session is labelled twice,
  independently (the second pass by a separate agent with the same protocol and no access to
  the first); differences are resolved by re-inspecting the frames. No person has reviewed
  them yet, so they carry `label_source: provisional`. Spot-check any clip with
  `tools/annotator.html`.

## Pre-registration: session 2 (test)

These labels were written **before any model or tracker ran on a session-2 frame**. Every
training and tuning decision uses session 1 only; session 2 is run once per frozen system and
every such run is reported, good or bad.

SHA-256 of the first-pass labels (`private/holdout/`):

```
67159993b9b123a348cd388e6eae5de6df551903116e8114447fe6bf52a8b823  labels-pass1.json
b16468e1b54b5c36662118988e8b3b4fdae6ec9ebb14aea7124796efc2e1f528  s2-clean-1/truth.json
99a29b0b5856328205e3950ffdea7a92210e48f45da0afd017562fb35d92d395  s2-clean-2/truth.json
571756c58f675ff585706cee49e2bd2a6d4d02db801232cde485e6f3db8e6bb0  s2-empty/truth.json
cfffe676825dfa185820acb8b415cea07c8a56e35f0235ef7b3ffa1fdd94e505  s2-extra/truth.json
8a79bfb676eb9bcadbaa63b13707087cd3dc516ae5091678a5569a1e20d2524c  s2-swap/truth.json
5fce7619c3c3ff4c4d3229e348b68fbb6a1a9ffb77ec3ddd8eeb9e6add6de813  s2-wrong-left/truth.json
65138b937195a80138732e68b0c0c2c311556c43908cea7e496dbdc139c6bc53  s2-clean-1/plan.json
9a873332e1721f8a1e60d3e534cd0d46419fb36f344e08fd2860e52c6b45559c  s2-clean-2/plan.json
9997b9e8aad840b949dcffb93b3dc347a02fc8ef66159a896651b6edff609487  s2-empty/plan.json
bf738b6abdf44c38cf2435dacdc022ee003d1653c6e34a560fc47141abf45839  s2-extra/plan.json
b1f8f2e5ca15724869e0a12638d3fcbca1d1ba333ede0adf073c0a2b5fe95de7  s2-swap/plan.json
8ee7022980aa10e55983edfc378912e25ccb592778ea6283e7d41c6f9f57b56d  s2-wrong-left/plan.json
```

**Agreement of the two independent passes** (`tools/compare_labels.py`): all 65 session-2
events (30 scans, 35 box events) match on action, product and box; times differ by 56 ms on
average (median -33 ms, largest 267 ms). The first pass, hashed above, stays the truth.

Session 1 (development) was labelled by three agents in parallel with the same protocol
(`private/dev/labels-d{1,2,3}.json`, merged by `tools/merge_labels.py`); each reported every
judgement call (e.g. a release under a cupped hand in `s1-hidden`, hand-held shuffles inside a
box) and the deviations from the recording script.

**Label-code correction (19 Dec, 07:45, before any run on session 2).** Found on practice clips:
the label writer coded P7, a product in no order that was never scanned, as `extra`. By this
project's convention (docs/EVALUATE.md) `extra` is a *scanned* surplus unit and an unscanned
unexpected product is `unknown`, whose expected decision is "unscanned item". The same fix made
the evaluator expect that alarm for any product put in a bag without a scan. On session 2 it
changed exactly one word (P7's target in `s2-extra/truth.json`); no event, time, product or box
moved. New SHA-256 of that file: `98a84c300f856965047efa3596c2bdf503da0da285988100620b3eedcbe8073f`.

What session 2 contains: 30 scans and 35 box events (33 places, 2 removes). Three placements
are into the wrong box (P2 into B and P5 into A, both fixed later in the same clip; P1 left in
B), one is an unscanned extra item (P7 into B), and two clips are fully clean. The empty clip
checks for false alarms on an untouched table.
