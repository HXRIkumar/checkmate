# Evidence checkpoint

The project has **no independently labelled packing video yet**. Real wrong-bag recall, clean-order false alerts, abstention rate, release delay, camera throughput and memory on actual packing sessions remain unmeasured. The following results answer narrower questions.

## End-to-end generated video

[Watch the 8.13-second simulated video](../private/demo/CHECKMATE-simulated-demo.mp4). It contains 82 generated frames. The two simulated scan events are at 1.2 and 3.1 seconds. From those pixels, the appearance tracker flagged P1 in B at 2.7 seconds and P4 in A at 4.6 seconds. The two corrections cleared at 6.2 and 7.8 seconds. The resulting source hash was checked by the auditor before rendering. This is a software demonstration. It does not measure performance on a person packing real goods.

## Do the inventory rules catch a count-preserving swap?

Yes, when the locations and visibility flags are supplied correctly. [Simulated input](../examples/swap.jsonl) · [Simulated labels](../examples/swap.truth.json) · [Audited run](../private/results/09-swap/report.json) · [Score](../private/results/09-swap/score.json)

- A fixed 53-sample replay with two orders produced 12 events. Both scanned order lists matched. The scan-only baseline produced zero destination alerts. The ledger issued both required corrections, captured both removals and recorded both corrected releases.
- Six labelled interactions matched. The two wrong placements were flagged 400 ms after the scripted releases, exactly the configured dwell. Four releases had zero abstentions. No clean orders were present, so false alerts per clean order are undefined. The small process peak of 25.02 MiB was for supplied observations with no image processing.
- The exhaustive six-product test enumerates all 20 ways to choose the three distinct products for A, assigning the remainder to B. The correct arrangement produced no warning. The other 19 arrangements produced all 60 expected wrong-unit instructions. These are logic checks on the same inventory, not 20 field trials.

## Does camera processing add anything over spatial matching?

These are deterministic generated pixels, with fixed overhead geometry and artificial print patterns. No recorded packing footage, scanner hardware, model embeddings or human labels were used. A check succeeds if the final state and sequence of named wrong-bag alerts match the predeclared expectations in [the diagnostics](../tests/pixel_trials.py). Separate tests verify event order, withdrawal, hidden transfers, camera movement and correction timing.

| Scenario | Spatial | Appearance and motion |
| --- | --- | --- |
| Clean pair | Verified | Verified |
| Swapped pair followed by correction | Both fixes verified | Both fixes verified |
| Packets connected to a hand-shaped region | Unresolved, missed the swaps | Both fixes verified |
| Rotated packet surfaces | Unresolved, missed the swaps | Both fixes verified |
| Hold above B, then release only in A | Unresolved | Verified without wrong-bag alert |
| Hidden transition | Requested check | Requested check |
| Unscanned packet | Requested check | Requested check |
| Touching objects | Requested check | Requested check |
| Six products | Unresolved | Verified |

Both widths gave the same final outcomes, five of nine expectations for spatial matching and nine of nine for appearance. The narrower 640-pixel input had one review frame during the held swap. At 960 pixels the held swap had zero review frames after separating ordinary movement from an unexplained object. Earlier it had 29. The latter change did not move the warning or correction timestamps. The pass-over case still requested a check while the hand stayed in place. That is a review cost even without a false alarm.

| Width | Tracker | Frames | Processing FPS | p95 ms | Process peak MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| 640 | [Spatial](../private/results/07-pixels-640/spatial.json) | 524 | 527.64 | 2.06 | 69.33 |
| 640 | [Appearance](../private/results/07-pixels-640/appearance.json) | 524 | 74.69 | 14.38 | 127.66 |
| 960 | [Spatial](../private/results/08-pixels-960/spatial.json) | 524 | 250.96 | 4.20 | 73.61 |
| 960 | [Appearance](../private/results/08-pixels-960/appearance.json) | 524 | 34.75 | 30.58 | 197.08 |

These CPU diagnostics used seed 7, two OpenCV threads, macOS arm64, OpenCV 4.12.0 and NumPy 2.2.6. Timings include the detector, tracking and inventory steps. They exclude generation, video decoding, serialization, scoring and rendering. Each width used a fresh Python process with the spatial method first. Peak RSS is a process high-water mark including earlier work in the same process. The synthetic clock advances in 100 ms steps. The measured processing rate does not represent a deployed camera or a Colab T4 benchmark. Repeating the same nine inputs at another width does not create nine independent trials.

A separate temporary video test verified the original timestamps of 29 constant-rate and 30 variable-rate samples through analysis and silent H.264 rendering. It also checked mismatched input rejection. The temporary clips are test fixtures and are not a demonstration.

## What about recognition?

The [DINOv2 and colour comparison](RECOGNITION.md) used the public Grocery Store Dataset, with 168 known-product queries and 613 unknown-product queries. The [OCR follow-up](OCR.md) used different images from the training pool. Both are product-photo experiments. The scan feed remains necessary in this baseline.

## Goals carried forward

| Metric | Historical stretch goal | Evidence required |
| --- | ---: | --- |
| Known-product recognition | ≥95% | Unseen camera-session queries with distractors and reject counts |
| Wrong-bag recall | ≥95% | All independently confirmed wrong releases, including missed or obscured events |
| Clean orders with a false alert | ≤2% | Report affected orders and total false alerts separately, with counts |
| Interaction F1 | ≥90% | One-to-one matches for placements and removals |
| Release-to-alert delay | <1 s | Video-clock delays and misses, with compute timing reported separately |
| Throughput | ≥15 FPS | Full decode, processing and logging on actual video |
| GPU memory | <14 GB | Actual peak GPU memory if a GPU path is used |

A few clean orders cannot establish a 2% rate. For perspective, even with zero failures in 100 independent clean orders, the exact one-sided 95% binomial upper limit is about 2.95% (`1 - 0.05**(1/100)`). Orders in the same session can be correlated. Report sessions, counts and failures even if a target appears met.

## Next decision

Start with [the two-packet clip](CAPTURE.md). Inspect whether the packet stays observable from the simulated scan area through hand withdrawal. If the camera loses that link, inspect the raw evidence before changing any model. Freeze the tracker and score a different session. Compare scan-only, spatial and appearance results on the same inputs. Reopen model selection only for a measured failure mode.
