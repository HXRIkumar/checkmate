# Record CHECKMATE

For the first session, the short checklist is [RECORDING_PLAN.md](RECORDING_PLAN.md).

Start with **one 20–30 second clip**. Save the original phone video as `private/dev/swap-01.mov` or `.mp4`. The boxes and packets are enough. No scanner, scale, printed tags or special app are needed. I can set the regions, mark the simulated scans and run the comparisons from the original.

## The first take

1. Fix the phone overhead, landscape, 1080p at 30 fps. Use steady diffuse light. Frame two empty, shallow, open boxes marked **A** on the left and **B** on the right. Leave about the lower third of the picture clear for showing each item. Keep the outside edges and the bottoms of both boxes visible.
2. Pick two similar, flat, printed packages with distinguishable fronts. The first, **P1**, belongs in A. The second, **P4**, belongs in B. Prefer different flavours of a similar product. Keep the labels face up. A plain contrasting table and box liners help.
3. Start with two seconds of empty table. Show P1 by itself in the lower centre, lay it flat and take your hand away for one second. This is the simulated scan. Pick it up by an edge and place it in **B**. Let go and pull your hand clear for at least a second.
4. Repeat for P4, putting it in **A**. Leave both wrong for two seconds. Both boxes now have one item.
5. Lift P1 from B, move it visibly to A and release it beside P4. After a clear pause move P4 from A to B. Do not rescan them. Keep the packets separate. End on the two correct boxes for two seconds before sealing.
6. Keep the clip continuous and at original speed. Keep faces, addresses, receipts and private screens out. Only record consenting participants. Audio is unnecessary. Transfer locally, without chat compression or public links.

Leave the camera fixed throughout a session. If the boxes do not fit the example coordinates, the regions can be changed from the empty opening frame. Do not use predicted positions to label what happened.

## Then expand to six packages

| Order A | Order B |
| --- | --- |
| P1 • first lookalike | P4 • second lookalike |
| P2 • distinct print | P5 • distinct print |
| P3 • distinct print | P6 • distinct print |

Use the same product assignment in both sessions. For a clean take, present one item at a time in the lower centre and alternate P1, P4, P2, P5, P3, P6. Leave enough space to see and lift each item. Start each clip with the boxes empty. Keep one release per item except when the take calls for a removal. Clear hands for a second between releases.

| Take | What to do |
| --- | --- |
| Clean | All six in the listed orders. Make at least two clean takes, changing the sequence. |
| Swap and correct | Exchange P1 and P4. Pack the other four correctly. Pause, then fix the two errors, one at a time. |
| Remove and return | Pack P2 correctly, remove it to the table, return it to A, then finish the order. |
| Extra unit | Add a second physical P2 to A. Remove only the extra. If there is no second unit, use a seventh known packet and identify it in the notes. |
| Two at once | Show P2 and P5 separately. Carry both together, then separate and release. The critical interval is when the hand hides the identities. |
| Pass without release | Hold P3 above B for about one second, keeping a hand on it, then release only in A. |
| Hidden transfer | Fully obscure P4 for about one second on the way to a box. Write down where it really went, separately. The expected safe response is a check. |
| Unknown or missed scan | Introduce an unfamiliar packet without showing it in the scan area. Separately try a known packet without a scan. |
| Retried scan | Use the clean clip with a second copy of one simulated scan ID. This is a software replay, never a new independent order. |

One physical unit gets one scan ID, even if the same barcode is seen twice. Two identical packages have different IDs. Keep the unit and the printed SKU distinct. After development, put the phone away and set it up again for **a second session**. Change the sequence, hands or lighting slightly. Store that session under `private/holdout/`. Keep all takes from the same session in the same split. Freeze all tracker settings before examining holdout results.

If possible, keep three separate reference photos per product under `private/catalog/<SKU>/` from the development session only. Photograph the front and two small variations of angle. This is optional for the scan-based system.

## Label from the original

Record scan times from the isolated product **before** a destination is visible. A simulated scan may use a known item order and the scan-area timestamps. It must never encode which bag was observed. Keep the scan feed independent of the physical labels.

For each actual release mark the first frame the product is unsupported by the hand and resting in a box. For removal mark the first frame it is fully outside the old rim. Mark actual SKU, actual bag, the intended bag or extra status, and time in milliseconds. Mark the genuinely clean orders separately. A corrected order with an earlier error is not clean. When the view is lost, use a separate witness record if available. Never guess where a hidden object went. Record uncertainty and exclude unadjudicated truth from any claim of independent accuracy.

Label before looking at the overlay. Keep AI-assisted or self-reviewed annotations provisional. Use separate human review for a result described as independently verified. Do not claim equal weight unless measured. The two-packet demonstration establishes equal counts only.

## Folder layout for one-command evaluation

Label with [the annotator](ANNOTATE.md) (`tools/annotator.html`). Then give every clip its own
folder; the evaluator discovers clips by this layout and never pools recorded with simulated data.

```
private/real-v1/
  manifest.json            # optional: {"clips": [{"clip": "c01", "split": "dev"}, ...]}
  c01/clip.mov             # original file, unchanged (its SHA-256 is in plan.json and truth.json)
  c01/plan.json            # orders, zones, pad, scans (split "dev" or "holdout")
  c01/truth.json           # place/remove events; add "observable": false to hidden releases
```

```sh
.venv/bin/python -m checkmate evaluate private/real-v1 --split dev --out private/results/real-dev
```
