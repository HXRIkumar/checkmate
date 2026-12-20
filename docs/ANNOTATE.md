# Annotating a recording

`tools/annotator.html` is a single offline page for labelling a recording by hand. It loads nothing from the network and never uploads the video. **Label what physically happened, before viewing any algorithm output. Do not derive times from the tracker.**

## Open the tool

Open `tools/annotator.html` in Chrome or Safari, for example with `open tools/annotator.html`. Drop the recording on the page or use **Open video**. **Load JSON** prefills the page from `plan.json`, and from `labels.template.json` or an earlier `truth.json`. Safari decodes HEVC `.mov` files that some Chrome builds cannot.

The page hashes the loaded file locally and fills `source_sha256` when it is empty. A mismatch with the field or a loaded plan is an error. Work autosaves in browser storage, keyed by file name and size, and reopening the same file offers to restore it. Browser storage is not a backup. Export regularly.

Times are integer milliseconds of media time from the first frame, the clock used by `timing.csv`. The clock tag reads `frame` when it shows the presented frame and `approx` otherwise. Set the frame **Step** beside the speed buttons to the usual `step_ms` in `timing.csv`. Compare one or two labelled frames with `timing.csv` before export.

## Workflow

1. **Zones.** Press `Z`. Choose `A`, `B` or `S` for the scan pad and drag over the box interior or the isolated scan area. Draw again to replace a rectangle, or type its numbers. Coordinates are `[left, top, right, bottom]`, normalized to the displayed frame from the top left. The three rectangles must be disjoint.
2. **Scans.** Press `Z` to return to Events mode. Pause where the isolated packet is on the pad and the hand is clear, press `S` and pick the SKU. Unit IDs run `u1`, `u2`, and so on. For a retry, select the original row and use **Retry now** to keep its unit ID. A scan before 800 ms is rejected. Do not log a scan that never happened.
3. **Place and remove.** Pause on the frame where an item is released into a bag. Press `P`, the bag `A` or `B`, then the SKU. The target is the order that lists the SKU in the plan. Otherwise choose `A`, `B`, `E` for extra or `U` for unknown. For a lift out press `R` and the bag. `Enter` then accepts the item last placed in that bag. A touch or pass-over is not a release.
4. **Session.** Keep `clip`, `session` and `source_sha256` equal to the template. Keep `label_source` as `provisional` unless independent human review is complete. Tick an order under `clean_orders` only if it was genuinely correct. An order involved in a wrong placement is unticked automatically.
5. **Export.** Resolve the errors in the Validation panel, which mirrors the checks in `score` and `read_plan`. Then download `truth.json` and `plan.patch.json`. Export with errors is allowed after a warning, but the pipeline will reject the file.

## Shortcuts

| Key | Action |
| --- | --- |
| `Space` or `K` | Play or pause |
| `,` `.` or `←` `→` | Back or forward one frame |
| `Shift+←` `Shift+→` or `J` `L` | Back or forward one second |
| `[` `]` | Slower or faster: 0.25, 0.5, 1 or 2× |
| `Home` `End` | Start or end |
| `P` `R` `S` | Log a place, remove or scan at the current ms |
| `A` `B` | Bag, or in Zones mode the rectangle to draw |
| `1`–`9`, `0`, `/`, `Enter` | SKU from the list, `?` for a scan, type a SKU, accept the suggestion |
| `A` `B` `E` `U` | Target A, B, extra or unknown, when the plan cannot decide |
| `Backspace` `Esc` | Previous step, cancel |
| `↑` `↓` | Select the previous or next row and seek to it |
| `T` `M` `Delete` | Cycle the target, move the row to the current ms, delete the row |
| `⌘Z` `⇧⌘Z` | Undo or redo, with Ctrl on Windows and Linux |
| `Z` `?` | Toggle Zones and Events mode, show all shortcuts |

## Outputs

`truth.json` follows the label template. Events are sorted by time:

```json
{"clip": "swap-01", "session": "morning-01", "source_sha256": "…", "label_source": "provisional", "clean_orders": [],
 "events": [{"kind": "place", "ms": 4450, "sku": "P1", "bag": "B", "target": "A"}]}
```

`plan.patch.json` holds only the measured regions and the simulated scan feed:

```json
{"zones": {"A": [0.04, 0.06, 0.46, 0.62], "B": [0.54, 0.06, 0.96, 0.62]}, "pad": [0.33, 0.65, 0.67, 0.98],
 "scans": [{"ms": 3000, "unit": "u1", "sku": "P1", "target": "A"}]}
```

## Where files go

Move both downloads out of `~/Downloads`. Save the labels as `private/dev/<clip>-input/truth.json` beside the untouched `labels.template.json`, or under `private/holdout/` for holdout. Merge the patch into that folder's `plan.json`:

```sh
.venv/bin/python -c 'import json,sys; p=json.load(open(sys.argv[1])); p.update(json.load(open(sys.argv[2]))); open(sys.argv[1],"w").write(json.dumps(p,indent=2,ensure_ascii=False)+"\n")' private/dev/swap-01-input/plan.json ~/Downloads/plan.patch.json
```

Recordings, plans and labels stay under `private/`, which git ignores. Never commit a recording.

## Box labels for the detector (model-assisted)

The annotator above records *events* (scans, placements). Fine-tuning the detector on a new
station needs *boxes* on frames; nobody should draw those from scratch:

1. **Auto-label** (Colab T4 ~0.6 s/frame, or the Mac's `.vision` env on MPS ~2.5 s/frame):

   ```sh
   .vision/bin/python training/autolabel.py private/inbox/s1-*.mov --out private/labels/s1 \
       --teacher gdino --student models/checkmate-yolo11n-v6.onnx --device mps
   ```

   Grounding DINO (zero-shot, AP50 0.98 on real overhead products) proposes boxes; the v6
   student runs on the same frames; frames where they disagree are listed first.
2. **Review** in `tools/box_review.html` (open the file in a browser, then *Open autolabel
   folder*). Solid boxes are the teacher's; dashed ones are student-only suggestions, one click to
   accept. Drag to draw, drag corners to resize, `1`/`2` for package/hand, `⌫` delete, `Enter`
   accept and next. Progress is kept in the browser; *Export review JSON* when done.
3. **Apply**: only accepted frames become training data.

   ```sh
   .venv/bin/python training/apply_review.py private/labels/s1 ~/Downloads/review.json \
       --out private/real-train-s1
   ```

   Then train with `colab_train.py --extra-train private/real-train-s1` (uploaded to Colab).
   Session 2 recordings are never auto-labelled for training: they are the held-out test.
