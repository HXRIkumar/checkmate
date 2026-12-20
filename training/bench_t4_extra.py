"""Extra T4 measurements (run on the Colab VM): ONNX Runtime CUDA FP16 and the full pipeline.

    python bench_t4_extra.py /content/runs/det/weights/best.onnx /content/cm data/sim-v1/swap_fix-s200
Writes /content/out/bench_t4_extra.json.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort


def bench(path, batches=(1, 8, 32), runs=60):
    sess = ort.InferenceSession(str(path), providers=["CUDAExecutionProvider"])
    name = sess.get_inputs()[0].name
    rows = []
    for b in batches:
        dtype = np.float16 if "float16" in sess.get_inputs()[0].type else np.float32
        x = np.random.rand(b, 3, 384, 640).astype(dtype)
        for _ in range(10):
            sess.run(None, {name: x})
        t = time.perf_counter()
        for _ in range(runs):
            sess.run(None, {name: x})
        dt = (time.perf_counter() - t) / runs
        rows.append(
            {
                "backend": "ONNX Runtime CUDA",
                "precision": "FP16",
                "batch": b,
                "ms_per_batch": round(dt * 1000, 3),
                "images_per_s": round(b / dt, 1),
            }
        )
        print(rows[-1], flush=True)
    return rows


def main(model, repo, clip):
    # onnxconverter-common's float16 pass breaks this graph's Resize nodes (type mismatch even
    # with op_block_list), so export FP16 natively from the checkpoint on the GPU instead.
    try:
        from ultralytics import YOLO

        fp16 = YOLO(str(Path(model).with_suffix(".pt"))).export(
            format="onnx", half=True, device=0, imgsz=(384, 640), dynamic=True, simplify=True
        )
        rows = bench(fp16)
    except Exception as exc:  # reported, not hidden
        rows = [{"backend": "ONNX Runtime CUDA", "precision": "FP16", "error": repr(exc)[:300]}]
        print(rows, flush=True)
    cfg = Path("/content/t4.toml")
    cfg.write_text(
        f'[detector]\nmodel = "{model}"\nproviders = ["CUDAExecutionProvider", "CPUExecutionProvider"]\n'
    )
    result = {"ort_cuda_fp16": rows, "pipeline": []}
    for batch in (1, 8):
        cfg.write_text(cfg.read_text().split("batch")[0] + f"batch = {batch}\n")
        out = Path(f"/content/run-t4-b{batch}")
        subprocess.run(["rm", "-rf", str(out)], check=True)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "checkmate",
                "analyse",
                f"{clip}/plan.json",
                f"{clip}/clip.mp4",
                "--config",
                str(cfg),
                "--out",
                str(out),
            ],
            cwd=repo,
            check=True,
            capture_output=True,
        )
        report = json.loads((out / "report.json").read_text())
        result["pipeline"].append(
            {
                "batch": batch,
                "frames": report["frames"],
                "fps": report["processing_fps"],
                "stage_ms": report["stage_ms"],
                "providers": report["perception"]["providers"],
            }
        )
        print(result["pipeline"][-1], flush=True)
    Path("/content/out/bench_t4_extra.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:4])
