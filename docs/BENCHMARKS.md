# Hardware benchmarks (18 Dec 2026)

Two machines, one model (`checkmate-yolo11n`, 2.6 M parameters, input 3 × 384 × 640, the
letterboxed size of 16:9 video). Detector numbers exclude NMS; pipeline numbers include
everything from decoding a frame to the ledger decision. Medians and p95 are over timed runs after
warm-up. **The Mac was shared with other workloads I did not start (Blender, a Docker VM, a dev
server, storage indexing); the 1-minute load average is reported with each block.** CPU rows are
the most affected; the Neural Engine is not.

| Machine | Details |
| --- | --- |
| Apple M4 MacBook Air | 10 CPU cores (4P + 6E), 10 GPU cores, Neural Engine, 24 GB; macOS 26.5.1; ONNX Runtime 1.32, PyTorch 2.15, coremltools 9.0 |
| Colab free tier | Tesla T4 15 GB, driver 580.82, CUDA 13.0, PyTorch 2.14, 2 vCPU host; ONNX Runtime GPU |

## Detector only

| Device | Backend | Precision | Batch 1 p50 / p95 ms | Batch 1 img/s | Batch 8 img/s | Batch 32 img/s | Conditions |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| **M4 Neural Engine** | **Core ML (CPU_AND_NE)** | FP16 | **1.79 / 1.85** | **559** | — | — | load ≈ 80 |
| M4 all units | Core ML (ALL) | FP16 | 1.90 / 3.40 | 528 | — | — | load ≈ 80 |
| M4 GPU | Core ML (CPU_AND_GPU) | FP16 | crashed | — | — | — | MPSGraph assertion inside Apple's runtime; reported, not hidden |
| M4 | ONNX Runtime CoreML EP, **static shape** | FP16 internally | 5.13 / 8.95 | 195 | — | — | load ≈ 15 |
| M4 | ONNX Runtime CoreML EP, dynamic shape | FP16 internally | 36.45 / 44.28 | 27 | 21.5 | — | load ≈ 15 |
| M4 GPU | PyTorch MPS | FP16 | 16.34 / 26.81 | 61 | 307 | — | load ≈ 5 rising to 24 (`bench-mac-torch-1018.json`) |
| M4 GPU | PyTorch MPS | FP32 | 16.16 / 29.40 | 62 | 235 | — | same run |
| M4 CPU | ONNX Runtime, static shape | FP32 | 24.41 / 39.03 | 41 | — | — | load ≈ 15 |
| M4 CPU | ONNX Runtime, dynamic shape | FP32 | 27.86 / 44.58 | 36 | 18.4 | — | load ≈ 15 |
| M4 CPU | Core ML (CPU_ONLY) | FP16 | 22.88 / 92.11 | 44 | — | — | load ≈ 80 |
| T4 | ONNX Runtime CUDA | FP32 | 4.02 | 249 | 350 | 348 | idle VM |
| T4 | ONNX Runtime CUDA | FP16 | 7.62 | 131 | 534 | 591 | VM CPUs busy with the classical baseline |
| T4 | PyTorch CUDA | FP32 | 11.45 | 87 | 436 | 441 | peak 132 / 257 / 685 MiB |
| T4 | PyTorch CUDA | FP16 | 13.65 | 73 | 581 | **749** | peak 119 / 181 / 395 MiB |
| T4 host | ONNX Runtime CPU (2 vCPU) | FP32 | 51.2 | 20 | 18.5 | — | — |

A PyTorch MPS run at load ≈ 116 (`bench-mac-torch.json`) measured 37.6 ms (FP32) and 221 ms
(FP16) at batch 1: the GPU is shared with the window server and a 3D application. An earlier
quieter run printed 12.2 ms (FP16) but its file was overwritten, so it is not reported. The Neural Engine's p95 stayed at
1.85 ms at load ≈ 80 — dedicated silicon isolates latency from contention.

### What the numbers say

1. **Static shapes matter more than the backend.** The same ONNX graph through the CoreML EP
   runs 7× faster once its dims are pinned (5.1 vs 36.5 ms): with dynamic dims the provider splits
   the graph between CoreML and CPU. `python -m checkmate bench` writes the static copy;
   `configs/mac-coreml.toml` uses it (314 of 320 nodes run in CoreML).
2. **Batching helps GPUs, not this CPU path.** T4 FP16 goes 73 → 749 img/s from batch 1 to 32,
   but ORT CPU on the M4 gets *slower* per image at batch 8 (memory bound, threads already busy).
   For a live camera, batch 1 is right: a batch of 8 adds ≥ 233 ms of waiting at 30 fps.
3. **FP16 is not free at batch 1.** On the T4, FP16 beats FP32 only from batch 8 up; at batch 1
   both PyTorch paths are launch-bound and ORT's fused graph (4.0 ms) wins.
4. **The T4 is not needed for inference.** The M4 Neural Engine (1.8 ms) is faster than the T4 at
   batch 1, locally, without a network. The T4's value here is training (29.6 min for 40 epochs)
   and offline batch evaluation.

## INT8 post-training quantization (CPU)

| Variant | Accuracy check | Batch 1 median ms | Batch 8 median ms | Conditions |
| --- | --- | ---: | ---: | --- |
| Static QDQ INT8, whole graph | **0 detections** on every clip (dev split) — unusable | — | — | — |
| Static QDQ INT8, decode head in float | 108 boxes ≥ 0.5 on 20 stills, same as FP32 (108); dev split (59 units): 52/58 decisions correct (FP32 52/58), recall 8/9 and precision 8/8 (same),
corrections 3/5 (FP32 4/5), package false-positive boxes 101 (FP32 266), hand boxes 4,673 (FP32 4,704) | 51.4 (FP32 64.1) → **1.25×** | 263.7 (FP32 604.1) → **2.29×** | interleaved A/B, same process, load ≈ 41 |

Root cause of the first failure: YOLO's head concatenates box coordinates (0–640 px) and class
scores (0–1) in one tensor; a single per-tensor activation scale rounds every score to zero. The
fix keeps the decode tail (DFL, anchors, sigmoid, concat) in float and quantizes the 25
convolution stacks. **Lesson: never report a quantized speed-up without its accuracy.**

## End-to-end pipeline (offline replay of SIMULATED 960 × 540 video)

| Machine | Detector backend | Batch | FPS | Latency frame decoded → binder output, mean / worst-clip p95 (ledger step adds < 0.1 ms) | Notes |
| --- | --- | ---: | ---: | --- | --- |
| **M4** | **CoreML EP, static (configs/mac-coreml.toml)** | 1 | **71.4** | **11.3 ms / 18.7 ms** | dev split, 8,656 frames |
| M4 | ORT CPU FP32 (configs/default.toml) | 1 | 18.3 | 51.8 ms / 457 ms | same clips, heavy external load |
| T4 VM | ORT CUDA FP32 | 1 | 24.6 | p50 24 ms | 2 vCPU host-bound: preprocessing 14 ms vs inference 7.3 ms |
| T4 VM | ORT CUDA FP32 | 8 | 28.5 | p50 182 ms | inference 2.4 ms/frame; batching trades latency for little throughput |

### Real-time loop (`python -m checkmate live`)

Frames arrive on the wall clock (a video file paced by its timestamps, or a camera); the loop
always processes the newest frame and counts the rest as dropped.

| Machine | Backend | Clip | Captured | Dropped | Capture → decision p50 / p95 / max | Result |
| --- | --- | --- | ---: | ---: | --- | --- |
| M4 | CoreML EP static | swap_fix-s100 (32 s, 30 fps) | 961 | 4 (0.4%) | 13.0 / 28.5 / 94.4 ms | both swaps raised and verified-cleared live; final VERIFIED |

A physical camera (Continuity Camera) adds capture latency that this file-paced test cannot
measure; the command supports `--source 0` once the terminal has camera permission.

Accuracy is unchanged between the two Mac backends: the CoreML FP16 profile produced the same
decisions on all 59 dev units, the same package true/false positives (29,945 / 266) and the same
MOTA/IDF1 as FP32 CPU, with 2 more hand boxes found.

Stage breakdown on the M4 (CoreML profile, mean ms per frame): decode 2.3 · preprocess 2.3 ·
inference 7.7 · NMS 0.7 · ByteTrack 0.6 · binder 0.1 · ledger + trace < 1. The 15 FPS Stage-1
target is met ~4.7× over in offline replay. **Not yet measured:** a live camera (capture
latency, dropped frames, thermal throttling over hours).

Pre-processing was fused into one OpenCV call (`cv2.dnn.blobFromImages`: channel swap, scaling,
HWC→NCHW): identical tensors within 6×10⁻⁸, 1.7× faster at batch 8; decision regression check on
dev: identical decisions on all 59 units, identical box counts, MOTA and IDF1 (preprocess mean 3.0 vs 4.6 ms under load).

## Reproduce

```sh
.venv/bin/python -m checkmate bench models/checkmate-yolo11n.onnx --out private/results/bench-mac.json
.vision/bin/python training/bench_mac_torch.py models/ --out private/results/bench-mac-torch.json
.venv/bin/python training/ab_int8.py
python training/colab_train.py ...        # T4 rows (on the Colab VM)
python training/bench_t4_extra.py ...     # T4 FP16 + end-to-end rows (on the Colab VM)
```
