# Product matching pilot

This is a separate question from the two-order video task. Can three reference photos per product identify packaged products in other photos and reject unseen variants? A good result would justify trying the features on hard crops from our own camera. It cannot establish placement, removal or wrong-bag performance.

## Protocol fixed before scoring

Use [Klasson et al.'s Grocery Store Dataset](https://github.com/marcusklasson/GroceryStoreDataset/tree/fc80ba90f803d79d0383df52c5a4ac5de99ff6fc) and its published train, validation and test lists. Read only the Packages subset. Register three similar pairs, chosen from the class names.

| IDs | Products |
| --- | --- |
| 28, 29 | Bravo apple and orange juices |
| 40, 41 | Arla medium-fat and standard milks |
| 57, 58 | Yoggi strawberry and vanilla yoghurts |

Use the first, middle and last path in sorted training order per SKU, 18 references total. Treat every other packaged class as unknown. Use all 100 validation images to set gates, then evaluate once on all 781 test images. Check for byte-identical files across splits. The split does not certify independence of stores, backgrounds or camera sessions. Distractor classes may appear in both validation and test.

- Apply an identical RGB resize to a 256-pixel short edge and a 224-pixel centre crop to both methods.
- Compare four spatial HSV histograms (12 × 4 × 4 bins, square-root transform) to the L2-normalized CLS token from [DINOv2 Small](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056). Use the normalized mean of the three normalized reference vectors per class, then cosine similarity.
- Choose a minimum cosine from validation scores and a top-two margin from 0, 0.02, 0.05, 0.10 or 0.15. Maximize the average of correct accepts per known query and rejects per unknown query. Break ties with more unknown rejections and then smaller margins. Keep the gates fixed for the test set.
- Report forced top-1 for known products separately from open-set decisions. Count accepted wrong identities, known reviews and unknown false accepts. Keep individual predictions to inspect which pairs fail. No test-set optimization. The camera is still driven by scans.

## Results on the public photos

The 168 test photos of registered products and 613 of unknown products are a single dataset. All 781 images are test queries. Each method saw the same training references and validation queries. A CPU rerun agreed with the M4 Metal run on all 781 nearest-class choices and accept/reject decisions for each method. The largest absolute difference in DINOv2 top similarity was below 0.000002. Repetition checks reproducibility and adds no new samples.

| Decision | HSV colour | DINOv2 Small |
| --- | ---: | ---: |
| Correct if forced to choose among six | 67/168 (39.9%) | 81/168 (48.2%) |
| Correctly accepted as known | 44/168 | 70/168 |
| Wrong variant or SKU accepted | 60/168 | 73/168 |
| Known item rejected for review | 64/168 | 25/168 |
| Unfamiliar item falsely accepted | 225/613 (36.7%) | 255/613 (41.6%) |
| Unfamiliar item rejected | 388/613 | 358/613 |

With DINOv2, 85 of the 87 forced errors picked the other member of the designated pair. Orange juice image 028 was accepted as apple with cosine 0.921. Strawberry yoghurt image 017 was accepted as vanilla with cosine 0.916. Both correct identities are visible in the source photos. These examples show why a similarity score is a poor substitute for the scanned variant. The photographs include hands, shelves, different poses and packaging. No single cause of the errors is established.

| True class | DINOv2 forced correct | Accepted correctly |
| --- | ---: | ---: |
| Apple juice | 14/23 | 13/23 |
| Orange juice | 17/31 | 13/31 |
| Medium-fat milk | 14/34 | 11/34 |
| Standard milk | 16/30 | 14/30 |
| Strawberry yoghurt | 15/32 | 15/32 |
| Vanilla yoghurt | 5/18 | 4/18 |

The validation gates selected cosine 0.75306 plus a 0.02 margin for HSV, and cosine 0.78328 plus zero margin for DINOv2. Only 28 validation images were registered products, with 72 distractors. Both methods were unreliable on test images. This is a small reference-gallery experiment with unsegmented store photos. It does not measure the accuracy of a product scanner or of the packing system.

**Engineering decision.** Retain the time-stamped scan as the claimed SKU. Track its visible surface and require evidence of release. Do not use these photo predictions to clear a warning. The next product-level comparison should use independently captured camera crops, different sessions, and variant-specific text or barcodes. Keep the original test split closed to tuning.

## Reproduce locally

Run from the CHECKMATE directory. The optional environment uses Python 3.11.15. The video baseline does not import Torch. Current model and archive together take about 213 MiB. Nothing is sent to a model endpoint.

```sh
uv venv --python 3.11 .vision
uv pip install --python .vision/bin/python -r requirements-vision.txt
HF_HUB_OFFLINE=1 .vision/bin/python -m checkmate.recognition --device cpu --out private/results/photo-repeat
```

Use an unused output path for every repetition. Use `--device mps` for Metal on this Mac. The two original [Metal](../private/results/03-photo-mps/test.json) and [CPU](../private/results/04-photo-cpu/test.json) runs include the actual script, per-image predictions, validation gates, model and dataset revisions, checksums, and execution details. The runner checks the hashes before analysis. It reads directly from the ZIP and uses only local safetensors weights. Process peak RSS was 575.42 MiB for the Metal process and 865.00 MiB for CPU. Those measurements exclude any separate GPU allocation accounting. Time on 781 test images including loading crops, both feature methods and prediction output was 7.63 s on Metal and 12.56 s on CPU. This excludes model initialization, gallery construction and validation, and says nothing about video throughput.

If rebuilding an empty research folder, fetch the [pinned archive](https://codeload.github.com/marcusklasson/GroceryStoreDataset/zip/fc80ba90f803d79d0383df52c5a4ac5de99ff6fc) into `private/research/grocery.zip`. Fetch only `config.json`, `preprocessor_config.json` and `model.safetensors` from the [pinned model repository](https://huggingface.co/facebook/dinov2-small/tree/ed25f3a31f01632728cabb09d1542f84ab7b0056) into `private/research/dinov2-small/`. The expected SHA-256 values are in [the runner](../checkmate/recognition.py).

Data credit goes to Marcus Klasson, Cheng Zhang and Hedvig Kjellström, [A Hierarchical Grocery Store Image Dataset with Visual and Semantic Labels](https://arxiv.org/abs/1901.00711). The original [repository](https://github.com/marcusklasson/GroceryStoreDataset) and its license remain in the private archive. DINOv2 is from Meta's [Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193).
