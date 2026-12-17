# Does the print distinguish variants?

The first photo experiment confused matching brands in different variants. A single ablation will test whether the central printed text adds useful information. This is an exploratory comparison in the published **training pool**. The existing public validation and test files will not be used again.

## Protocol before the run

- Keep exactly the 18 gallery images, classes and DINOv2 feature extraction used in [the photo pilot](RECOGNITION.md).
- Remove the gallery from the 864 training photos of packages. Sort each product's remaining paths by SHA-256 of the UTF-8 string `7/` followed by its published relative path. Use every third path starting at index 0 for calibration. Reserve the others for the comparison. This is a deterministic image split, without a guarantee of separate stores or camera sessions. Do not add the sample counts to the original test result.
- Use Apple's [Vision text recognition](https://developer.apple.com/documentation/vision/vnrecognizetextrequest) on the original JPEGs locally. Use accurate recognition without language correction. Prefer Swedish and English when supported. Keep regions centred in the central 60% of both dimensions to reduce background shelf text. No product dictionary or class names may enter feature extraction.
- Represent normalized words with sets of three-character sequences including word boundaries. Weight by inverse document frequency in the 18 reference pictures, ignoring sequences absent from all references. Text evidence for a class is the highest cosine across its three reference photos. No shared sequences means no text support.
- Compare the original image score with a fixed blend of 75% image and 25% text, falling back to image alone where text has no support for any reference. Fit a separate gate for each on the calibration set using the same balanced objective and fixed margin choices as before. Save both gates before scoring the comparison images. Report known, unknown and rejection counts separately. Inspect paired wins and losses.
- This experiment cannot clear a warning or establish packing accuracy. No change goes into the video tracker on the basis of this same-pool comparison.

## Recorded outcome

The gallery used the same 18 paths as the original experiment. Calibration contained 54 known and 239 unknown images. The comparison had 101 known and 452 unknown images. All 864 file hashes were distinct. Apple Vision revision 3 ran with Swedish and US English selected. Of the 553 comparison pictures, 521 had at least one recognized text region after position filtering. Only 431 had any text features in common with the references.

| Comparison decision | Image only | Image and OCR |
| --- | ---: | ---: |
| Correct nearest class when forced | 78/101 | 80/101 |
| Correct known accepts | 56/101 | 65/101 |
| Wrong known accepts | 10/101 | 5/101 |
| Known items sent for review | 35/101 | 31/101 |
| Unfamiliar products accepted | 41/452 | 50/452 |
| Unfamiliar products rejected | 411/452 | 402/452 |

Text gained 15 correct acceptances and lost six on the same known images. It fixed 29 previous unknown false accepts while introducing 38 new ones. Twelve unknowns fooled both variants. The comparison gates were cosine 0.82033 and no margin for image only, versus 0.75942 and a 0.02 margin for the blend. Text recognition took 12.35 s for the 553 comparison JPEGs. The image features took 5.16 s in batches of 16 on Metal. This measures two separate passes over public images. It does not estimate a per-release delay.

**Decision.** Do not deploy the blend in the camera path. It added time and let more unfamiliar products through. Both image-only and mixed results here use the same training pool as their gallery. They cannot be compared directly to the separate public test result as an improvement over time. Evaluate a scan check based on a readable barcode or explicitly discriminating text only after collecting new camera sessions.

## Reproduction

The optional experiment requires the Mac's Swift compiler, Apple Vision and Metal. It reads JPEG bytes directly from the local public archive. It writes no text from private footage. Code, calibration, gates, feature arrays, text records, class predictions and [counts](../private/results/06-text/comparison.json) are preserved in [the original experiment folder](../private/results/06-text/). A different OS version can change Vision's readings.

```sh
swiftc -module-cache-path private/swift-cache -O checkmate/ReadPrint.swift -o private/read-print
HF_HUB_OFFLINE=1 .vision/bin/python -m checkmate.text_trial --out private/results/text-repeat
```
