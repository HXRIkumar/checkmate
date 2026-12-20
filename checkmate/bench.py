"""Detector backend benchmarks on this machine, plus INT8 post-training quantization.

    python -m checkmate bench models/checkmate-yolo11n.onnx --out private/results/bench-mac.json

Protocol: fixed 3x384x640 inputs (the pipeline's letterboxed size for 16:9 video), 10 warm-up
runs, then timed runs; latency is per batch call, throughput is images per second. Model load
and first-run compilation (CoreML) are excluded and reported separately.
"""

import json
import os
import platform
import statistics
import time
from pathlib import Path

import numpy as np


def _session(model, provider, threads=4):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if provider == "CoreML":
        providers = [
            ("CoreMLExecutionProvider", {"ModelFormat": "MLProgram", "MLComputeUnits": "ALL"}),
            "CPUExecutionProvider",
        ]
    else:
        providers = ["CPUExecutionProvider"]
    started = time.perf_counter()
    session = ort.InferenceSession(str(model), options, providers=providers)
    return session, time.perf_counter() - started


def bench_onnx(model, provider="CPU", batches=(1, 8), runs=60, threads=4, label=None):
    rows = []
    session, load_s = _session(model, provider, threads)
    name = session.get_inputs()[0].name
    for batch in batches:
        x = np.random.default_rng(0).random((batch, 3, 384, 640), dtype=np.float32)
        t0 = time.perf_counter()
        session.run(None, {name: x})
        first = time.perf_counter() - t0
        for _ in range(9):
            session.run(None, {name: x})
        times = []
        for _ in range(runs if batch == 1 else max(10, runs // batch)):
            t = time.perf_counter()
            session.run(None, {name: x})
            times.append((time.perf_counter() - t) * 1000)
        times.sort()
        rows.append(
            {
                "backend": f"ONNX Runtime {provider}",
                "model": label or Path(model).name,
                "batch": batch,
                "ms_p50": round(statistics.median(times), 2),
                "ms_p95": round(times[min(len(times) - 1, int(0.95 * len(times)))], 2),
                "images_per_s": round(batch * 1000 / statistics.median(times), 1),
                "first_run_s": round(first, 2),
                "load_s": round(load_s, 2),
                "providers": session.get_providers(),
            }
        )
        print(rows[-1], flush=True)
    return rows


class _Calibration:
    """Feeds letterboxed SIMULATED stills to the static quantizer."""

    def __init__(self, name, n=64, seed=123):
        from .detectors import letterbox
        from .synth import random_still

        rng = np.random.default_rng(seed)
        self.items = []
        for _ in range(n):
            frame, _ = random_still(rng)
            image, _, _ = letterbox(frame, (384, 640))
            x = image[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255
            self.items.append({name: np.ascontiguousarray(x)})
        self.it = iter(self.items)

    def get_next(self):
        return next(self.it, None)


def quantize_int8(src, dst, n=64):
    """Static QDQ INT8 (per-channel weights, MinMax activations) for CPU inference."""
    import onnxruntime as ort
    from onnxruntime.quantization import (
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    pre = Path(dst).with_suffix(".pre.onnx")
    quant_pre_process(str(src), str(pre), skip_symbolic_shape=True)
    name = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"]).get_inputs()[0].name
    import onnx

    # The YOLO head concatenates box coordinates (0..640 px) and class scores (0..1) into one
    # tensor; one per-tensor activation scale then rounds every score to zero (measured: 0
    # detections). Keep the head's decode tail (DFL, anchors, sigmoid, concat) in float and
    # quantize only the convolution stacks.
    head = [
        n.name
        for n in onnx.load(str(pre)).graph.node
        if n.name.startswith("/model.23/") and not ("/cv2." in n.name or "/cv3." in n.name)
    ]
    quantize_static(
        str(pre),
        str(dst),
        _Calibration(name, n),
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QUInt8,
        calibrate_method=CalibrationMethod.MinMax,
        nodes_to_exclude=head,
    )
    pre.unlink(missing_ok=True)
    return dst


def machine():
    import onnxruntime as ort

    info = {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "onnxruntime": ort.__version__,
        # Other workloads on a shared machine distort timings; record them with every result.
        "load_average_1m_5m_15m": [round(v, 1) for v in os.getloadavg()],
        "logical_cpus": os.cpu_count(),
    }
    if platform.system() == "Darwin":
        import subprocess

        info["chip"] = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
    return info


def static_copy(src, dst, batch=1):
    """Pin dynamic dims (batch, height, width). CoreML EP cannot compile dynamic shapes."""
    import onnx
    from onnxruntime.tools.onnx_model_utils import fix_output_shapes, make_dim_param_fixed

    model = onnx.load(str(src))
    for name, value in (("batch", batch), ("height", 384), ("width", 640)):
        make_dim_param_fixed(model.graph, name, value)
    fix_output_shapes(model)
    onnx.save(model, str(dst))
    return dst


def run(model, out, int8=True):
    model = Path(model)
    fixed = model.with_name(model.stem + "-static.onnx")
    if not fixed.is_file():
        static_copy(model, fixed)
    rows = bench_onnx(model, "CPU", label="FP32 dynamic shape")
    rows += bench_onnx(fixed, "CPU", batches=(1,), label="FP32 static 1x3x384x640")
    rows += bench_onnx(model, "CoreML", label="FP32 dynamic shape")
    rows += bench_onnx(fixed, "CoreML", batches=(1,), label="FP32 static 1x3x384x640")
    if int8:
        q = model.with_name(model.stem + "-int8.onnx")
        if not q.is_file():
            quantize_int8(model, q)
        rows += bench_onnx(q, "CPU", label="INT8 QDQ")
    result = {"machine": machine(), "input": "3x384x640", "rows": rows}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, indent=2))
    return result
