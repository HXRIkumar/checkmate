# Model card — `checkmate-yolo11n` (package + hand detector)

| | |
| --- | --- |
| Task | Detect `package` (0) and `hand` (1) boxes in overhead packing video |
| Architecture | YOLO11n (Ultralytics 8.4.245), 2.6 M parameters, COCO-pretrained, fine-tuned |
| Input | 3 × 384 × 640 RGB, letterboxed (16:9 video → 640 × 360 + padding), values / 255 |
| Output | Raw head `(batch, 6, 5040)`: cx, cy, w, h (input px), 2 class scores; NMS in `detectors.py` |
| Training data | **SIMULATED only**: 4,000 domain-randomized stills (20,413 boxes) from `checkmate.synth` |
| Validation | 500 SIMULATED stills from different seeds (2,471 boxes) |
| Training | Colab free tier, Tesla T4 15 GB, 40 epochs, batch 32, 640 px, AMP; 29.6 min (+7.2 min data generation) |
| Augmentation | Ultralytics defaults + mosaic, mixup 0.05, rotation ±10°, vertical flip 0.2 |

## Validation (SIMULATED — same generator as training)

| Class | Precision | Recall | mAP50 | mAP50-95 |
| --- | ---: | ---: | ---: | ---: |
| all | 0.993 | 0.998 | 0.9997 | 0.984 |
| package | 0.987 | 0.995 | 0.9994 | 0.971 |
| hand | 0.999 | 1.000 | 1.000 | 0.998 |

These numbers show the detector learned the synthetic domain. **They say nothing about real
footage**: textures, hands, lighting and camera noise in real recordings differ. Expect a domain
gap; measure it with `checkmate evaluate` on labelled real clips before any claim.

## Exports (files are git-ignored; verify by hash)

| File | Format | SHA-256 (first 16) | Notes |
| --- | --- | --- | --- |
| `models/checkmate-yolo11n.onnx` | ONNX opset 17, dynamic batch/size, FP32 | `309b718ffb12062c` | Runtime default (ONNX Runtime CPU / CoreML EP / CUDA EP) |
| `models/checkmate-yolo11n.torchscript` | TorchScript | `68e03e2973df8f92` | PyTorch MPS/CPU benchmarks |
| `models/checkmate-yolo11n.mlpackage` | Core ML ML Program, FP16 | — | Converted on the Mac (`training/export_coreml.py`); confident boxes within 0.41 px of TorchScript |
| `models/checkmate-yolo11n-int8.onnx` | ONNX QDQ INT8 (static, per-channel) | — | `python -m checkmate bench` creates it; see BENCHMARKS.md for the accuracy check |
| `models/checkmate-yolo11n.pt` | Ultralytics checkpoint | `2be6561521c059bf` | For further fine-tuning |

The Core ML export on Linux failed (`coremltools` 9.0 vs NumPy ≥ 2.3 scalar cast); the Mac
conversion uses a narrow, documented shim for that cast.

## Reproduce

```sh
# on a Colab GPU VM (free T4), after uploading checkmate/synth.py and checkmate/schema.py
python colab_train.py --epochs 40 --train 4000 --val 500
# on the Mac
.vision/bin/python training/export_coreml.py models/checkmate-yolo11n.torchscript
```

## Intended use and limits

- Intended: the CHECKMATE research prototype, fixed overhead camera, open containers.
- Not intended: identifying products (SKUs come from the scan), people, or anything outside the
  table. The detector does not know which bag a packet belongs to; the ledger decides that.
- Known weaknesses to expect on real video: unseen packaging textures, real hand shapes and
  sleeves, motion blur, specular highlights on film wrap, packets inside deep bags.
- Licence: Ultralytics YOLO is AGPL-3.0. It is used here for training and export only; the
  CHECKMATE runtime loads the ONNX graph with ONNX Runtime. Review the licence before any
  commercial deployment.

## Next step for real data

Sample ~200 frames from real dev clips, pre-label them with this model, correct the boxes in an
annotation tool (CVAT, Label Studio), fine-tune on the T4 with `colab_train.py --skip-data`
pointed at the real set mixed with synthetic stills, and compare detector P/R on held-out real
frames before and after.
