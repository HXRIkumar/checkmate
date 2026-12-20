"""Interleaved FP32 vs INT8 latency A/B on CPU (controls for a shared machine's changing load).

    .venv/bin/python training/ab_int8.py
Alternates the two sessions in the same process so both see the same background load.
"""

import os
import statistics
import time

import numpy as np
import onnxruntime as ort


def session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    return ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])


def main():
    for batch, fp32 in (
        (1, "models/checkmate-yolo11n-static.onnx"),
        (8, "models/checkmate-yolo11n.onnx"),
    ):
        sessions = {"FP32": session(fp32), "INT8": session("models/checkmate-yolo11n-int8.onnx")}
        x = np.random.default_rng(0).random((batch, 3, 384, 640), dtype=np.float32)
        times = {k: [] for k in sessions}
        for s in sessions.values():
            for _ in range(3):
                s.run(None, {"images": x})
        for _ in range(12 if batch == 1 else 5):
            for name, s in sessions.items():
                for _ in range(5 if batch == 1 else 1):
                    t = time.perf_counter()
                    s.run(None, {"images": x})
                    times[name].append((time.perf_counter() - t) * 1000)
        med = {k: round(statistics.median(v), 2) for k, v in times.items()}
        print(
            f"batch {batch}: median ms {med}, INT8 speed-up x{med['FP32'] / med['INT8']:.2f}, "
            f"load {[round(v, 1) for v in os.getloadavg()]}"
        )


if __name__ == "__main__":
    main()
