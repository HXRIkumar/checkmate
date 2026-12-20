"""Convert the TorchScript detector to a Core ML ML Program (FP16) on macOS and check parity.

    .vision/bin/python training/export_coreml.py models/checkmate-yolo11n.torchscript
The Colab (Linux) Core ML export failed with a coremltools/NumPy error; converting natively on the
Mac avoids it. Parity is checked against the TorchScript output on random input.
"""

import sys
from pathlib import Path

import coremltools as ct
import coremltools.converters.mil.frontend.torch.ops as torch_ops
import numpy as np
import torch

# coremltools 9.0 casts size-1 arrays with int()/float(), which NumPy >= 2.3 rejects. Narrow shim:
# convert through .item() for size-1 values only; everything else is unchanged.
_cast = torch_ops._cast


def _safe_cast(context, node, dtype, dtype_name):
    class Scalar(dtype):  # still a type, as _cast's isinstance() check requires
        def __new__(cls, value):
            value = np.asarray(value)
            return dtype(value.reshape(-1)[0].item() if value.size == 1 else value)

    return _cast(context, node, Scalar, dtype_name)


torch_ops._cast = _safe_cast


def main(src):
    src = Path(src)
    model = torch.jit.load(str(src), map_location="cpu").eval()
    example = torch.rand(1, 3, 384, 640)
    ml = ct.convert(
        model,
        inputs=[ct.TensorType(name="images", shape=example.shape)],
        outputs=[ct.TensorType(name="output0")],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.macOS13,
    )
    ml.short_description = "CHECKMATE package/hand detector (YOLO11n, SIMULATED training data)"
    out = src.with_suffix(".mlpackage")
    ml.save(str(out))
    with torch.inference_mode():
        ref = (
            model(example)[0].numpy()
            if isinstance(model(example), tuple)
            else model(example).numpy()
        )
    got = ml.predict({"images": example.numpy()})["output0"]
    boxes_err = np.abs(got[:, :4] - ref[:, :4]).max()
    score_err = np.abs(got[:, 4:] - ref[:, 4:]).max()
    print(f"saved {out}; max abs diff boxes {boxes_err:.3f} px, scores {score_err:.4f}")


if __name__ == "__main__":
    main(sys.argv[1])
