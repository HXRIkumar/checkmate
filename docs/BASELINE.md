# CHECKMATE classical baseline (16 Dec 2026 checkpoint, preserved)

A packer scans six correct products for two orders. One product from A lands in B and one from B lands in A. Both scan lists and both counts still match. Can one overhead camera point to the two misplaced products and verify that the packer fixed them before sealing?

**Current checkpoint · 16 December 2026**  
The local offline baseline is runnable. It has passed controlled software and pixel tests. **Zero real packing sessions have been evaluated.** The next input is [one short phone recording](CAPTURE.md). Keep it in [private/dev](../private/dev/).

[Watch the clearly simulated demonstration](../private/demo/CHECKMATE-simulated-demo.mp4) · [Migration and connections](MIGRATION.md) · [Measured results and limits](RESULTS.md) · [Recording guide](CAPTURE.md) · [Video workflow and evaluation](EVALUATE.md)

## Try the simulated swap

Run from this folder. The lightweight environment is installed here. Each run writes a new directory. Choose a fresh name when repeating commands.

```sh
.venv/bin/python -m checkmate replay examples/swap.json examples/swap.jsonl --out private/results/my-replay
.venv/bin/python -m checkmate audit private/results/my-replay --source examples/swap.jsonl
.venv/bin/python -m checkmate score private/results/my-replay examples/swap.truth.json
```

The [saved trace report](../private/results/09-swap/report.json) and [score](../private/results/09-swap/score.json) show what the packer would see in the scripted example.

| Video clock | Observed event or instruction |
| --- | --- |
| 0.70 s | Move lime from B to A |
| 2.00 s | Move mint from A to B |
| 2.80 s | Lime has left B. Its warning stays open. |
| 3.50 s | Lime has settled in A. One warning remains. |
| 4.10 s | Mint has left A. Its warning stays open. |
| 4.90 s | Mint has settled in B. Both visible inventories match. |

The times above come from **simulated observations**. The scanner and order feed are also simulated. A scan-only comparison sees matching totals because it never observes the destination. No equal-weight claim is made.

## What the baseline does

- Accepts a product identifier, unique unit ID, intended order and scan time. One retried ID counts once. A second unit of the same SKU has its own ID.
- In recorded video, binds a scan to a single visible package in a fixed presentation area. Compares the nearest foreground rectangle with a second method using matched local print features and motion limits.
- Requires a visible path from the table into a fixed box, a clear outline and 400 ms of stability inside the rim. It records removal separately. A wrong-bag warning clears only after a verified move to the correct box.
- Keeps last-known locations separate from visible contents. Missing evidence, an unscanned item, an ambiguous carry or a camera shift can trigger a check. The operator must inspect unresolved cases before sealing.
- Writes the observations, event history, source hashes, settings and code snapshot locally. A separate command renders the original recording with paths, box inventories, outstanding corrections and visible simulation disclosures.

The visual baseline assumes a stable camera, shallow boxes and separated packages with visible print. Its clearance test uses foreground geometry as a proxy for hand withdrawal. It does not see through a bag, measure depth, identify a product from scratch, or operate a live production gate. A person can still hold a packet above a box in a way that fools this proxy. A scan association can be wrong. **Verified** means the observed state matches the provided plan under those assumptions.

## Research decisions

Keep scans as the SKU source. In the [public photo pilot](RECOGNITION.md), DINOv2 made 87 errors in 168 forced choices. In a [separate exploratory comparison](OCR.md), reading the print helped some known variants and accepted more unknown products. Neither model can clear a warning. Both experiments use separate optional tools.

Keep the original goals and market evidence in [the handoff](../../Transfer/Ideas.md). The reference [AETHER](../../README.md) and [Sightline](../../runs/field/iteration-04/) files remain in the parent workspace. The current decision is to collect real packing evidence before trying hand pose, masks, a second view, DINOv3, a vision-language model, fine-tuning or GPU optimization. Compare one change at a time against the same frozen baseline.

## Run the checks

```sh
.venv/bin/python -m unittest discover -s tests -q
.venv/bin/ruff check .
.venv/bin/ruff format --check checkmate tests
.venv/bin/python -m tests.pixel_trials --width 960 --out private/results/my-pixel-tests
```

To rebuild only in a fresh checkout, install Python 3.12 with `uv venv --python 3.12 .venv` and install the pinned packages with `uv pip install --python .venv/bin/python -r requirements-dev.txt`. Run from CHECKMATE, keeping the original project's environment separate. The optional photo experiments have their own [instructions](RECOGNITION.md).

Private recordings, calibration stills, labels, logs, research archives, models and outputs belong under `private/`. No upload, remote service, login, GPU or browser is required to replay, process video or score. Keep the entire parent transfer private.
