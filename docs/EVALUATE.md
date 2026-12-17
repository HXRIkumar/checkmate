# Local recording workflow

Run the commands from CHECKMATE. **Keep private material under `private/`.** The only essential input from the owner is the [original recording](CAPTURE.md) and which products belong in each order. The remaining steps can be done locally in this workspace.

## 1. Prepare a session

Use a distinct session ID whenever the camera is set up again. Do not split frames from one recording between development and holdout. Here `swap-01.mov` represents the phone clip to be supplied. Replace it with the actual filename. For the six-product trial omit `--pair`.

```sh
.venv/bin/python -m checkmate prepare private/dev/swap-01.mov --pair --session morning-01 --clip swap-01 --split dev --out private/dev/swap-01-input
```

The command creates a region preview, a timestamp CSV, a plan tied to the source SHA-256 and a blank label form. Inspect `regions.jpg` against the physical rims. In `plan.json` update the two box interiors and the isolated scan area using normalized image coordinates `[left, top, right, bottom]`, measured from the top left. All three rectangles must be disjoint. The overlay uses upright video orientation after applying the file's rotation metadata.

The current intake requires a steady, landscape video with usable presentation timestamps. The first 800 ms provide a blank background. A visibly moving background during calibration stops the run. Leave two empty seconds to allow for camera settling. The code uses integer milliseconds measured from the first presentation timestamp. It rejects duplicate or decreasing times instead of fabricating a constant frame rate.

## 2. Make the scan feed

The generated `plan.json` starts with no scans. Use the original footage and `timing.csv` to find when each isolated packet is visible and the hand is clear on the presentation area, before its destination is visible. Put those rows in the `scans` array. Record the simulated source explicitly. Example times here are illustrative and must be replaced for a recording.

```json
[
  {"ms": 3000, "unit": "u1", "sku": "P1", "target": "A"},
  {"ms": 7000, "unit": "u2", "sku": "P4", "target": "B"}
]
```

- The unit ID identifies a physical unit in the simulated feed. A retry carries the same unit ID and product details. A second item with the same SKU gets a new ID. The declared scan target identifies its assigned order. Where units of a SKU are interchangeable across both orders, individual assignments may be overly strict. Use distinct SKUs for the initial test.
- Use a literal `?` for an unknown identity. Do not create a scan for an actual missed scan. An isolated unexpected item inside a box should trigger review if the foreground detector can see it.
- A scan binds only to the first frame at or after its timestamp. It requires one isolated foreground component in the scan area. A missing binding stays unresolved. Confirm times from the raw scan view before inspecting results.
- Use `order_source` and `scan_source` equal to `simulated` for staged feeds. Only a genuinely recorded input should be marked `recorded`. The plan contains no observed destinations or release labels.

## 3. Annotate the original independently

Keep the untouched template. Copy `labels.template.json` to `truth.json` and mark the actual actions with help from the recording and independent notes. Do this before viewing the output. Use `label_source` equal to `provisional` unless independent human review is complete. A declaration by itself cannot establish independence. Keep `clip`, `session` and the file hash unchanged.

Example rows for a physical mistake and correction are shown below. Do not derive timestamps from the tracker. List both clean and erroneous interactions.

```json
[
  {"kind": "place", "ms": 4450, "sku": "P1", "bag": "B", "target": "A"},
  {"kind": "remove", "ms": 12100, "sku": "P1", "bag": "B", "target": "A"},
  {"kind": "place", "ms": 13800, "sku": "P1", "bag": "A", "target": "A"}
]
```

Use intended bag A or B for a known item, `extra` for an excess unit and `unknown` for an unexpected product without an assigned order. Label touch or pass-over as no release. List genuinely correct orders in `clean_orders`. For an exchange, that list is empty. Never describe a corrected swap as an originally clean order. Unknown physical truth should stay provisional pending adjudication. Keep a clip with missing truth out of a validation summary.

## 4. Compare the trackers

```sh
.venv/bin/python -m checkmate video private/dev/swap-01-input/plan.json private/dev/swap-01.mov --tracker spatial --out private/results/dev-swap-spatial
.venv/bin/python -m checkmate video private/dev/swap-01-input/plan.json private/dev/swap-01.mov --tracker appearance --out private/results/dev-swap-appearance
.venv/bin/python -m checkmate audit private/results/dev-swap-appearance --source private/dev/swap-01.mov
.venv/bin/python -m checkmate score private/results/dev-swap-spatial private/dev/swap-01-input/truth.json
.venv/bin/python -m checkmate score private/results/dev-swap-appearance private/dev/swap-01-input/truth.json
.venv/bin/python -m checkmate render private/results/dev-swap-appearance private/dev/swap-01.mov --out private/results/dev-swap-evidence.mp4
```

- The baseline performs no remote calls. It computes the scan comparison from unique scan IDs and intended counts only. Scan discrepancies cannot identify an observed wrong destination.
- Both trackers use a fixed empty-table reference and foreground components. Spatial matching uses displacement and area gates. Appearance matching adds SIFT descriptor pairs and a RANSAC similarity transform with a displacement check. A stable crop may still be the wrong item. The reported appearance quality is an inlier fraction, not an identity probability. Spatial quality is a placeholder of one for admitted detections.
- A box must be fully inside the rim and the surrounding component must look clear. The item centre must stay within 0.018 in normalized coordinates for 400 ms. Removal requires evidence outside the last box over at least 100 ms. Missing observations, a timestamp gap over 220 ms, weak matching or overlapping objects can break the link. Paths are never extrapolated into a hidden bag. A hidden removal cannot clear the prior warning by itself.
- If the background has enough edges, alignment checks compare empty-box rim edges to each frame. A sustained mismatch requires a new calibration. A featureless rim, an object blocking the camera, glare, shadows, a packet covered by a hand, very small print and a product touching another can defeat these heuristics. The spatial tracker has no reliable independent hand test. Neither method can prove release in depth from a single overhead view.
- Outputs include `report.json`, `plan.json`, `trace.jsonl.gz`, a source snapshot and `checksums.json`. Audit checks files and replays the decisions from stored observations. It does not run the detector again, authenticate a label author's identity or provide tamper-proof signatures. Re-run video inference into a fresh folder to test the detector itself. A partial run without a completed checksum file cannot be audited.
- Rendering requires the original analysed file and preserves presentation timestamps to millisecond resolution. It creates a new silent H.264 MP4. Faces, addresses and other visible information are not redacted. Only render material with consent. The overlaid paths connect observations and stop at missing samples.

## 5. Read the metrics

A placement or removal matches one prediction of the same SKU, bag and action from the labelled instant through 2,000 ms later. The interval ends earlier at the next reversal for that SKU and bag or the end of the recording. Wrong-bag alerts also need the correct intended bag. A missed or obscured wrong release remains in the recall denominator. Late, early and duplicate alerts are unmatched. Repeated visually identical items with overlapping action windows can make SKU-level matching ambiguous.

- **Wrong-bag recall** uses matched alerts divided by all labelled wrong releases. `wrong_while_verified` flags a wrong placement if any frame is marked verified during its unresolved interval.
- **False alerts** count wrong-bag and extra-unit notices against the named clean bag. The score reports both alerts per clean order and the fraction of clean orders with at least one alert. A review request is separate.
- **Abstentions** count missed releases with a relevant SKU, bag or camera review in the matching interval. Review episodes and total review frames show operator burden even if the placement ultimately matches. A silent miss remains visible.
- **Interaction F1** matches place and remove events one to one. Alert latency runs from the actual release to the emitted alert on the source recording clock. It includes the dwell. It excludes rendering and any live transport or display delay. Unmeasured denominators appear as `null`.
- **Performance** includes local decoding, calibration, analysis, ledger and compressed trace writing. It excludes initial hashing, loading dependencies, final reporting, scoring and rendering. The process RSS is a high-water mark, not GPU memory. Never use event replay FPS as a camera measurement.

For holdout, rerun the procedure with a separate physical session and `--split holdout`. Pool only comparable runs. Repeat `--pair RUN TRUTH` for every scored clip and `--dev RUN` for every development recording. A development run is checked for shared source hashes or shared session IDs. The command cannot discover undisclosed development data, renamed sessions or re-encoded duplicates. Score each tracker separately.

```sh
.venv/bin/python -m checkmate batch --pair private/results/held-swap-appearance private/holdout/swap-input/truth.json --dev private/results/dev-swap-appearance
```
