"""Export DINOv2-small (the local, hash-checked copy) to ONNX for appearance embeddings.

    .vision/bin/python training/export_dinov2.py --out models/dinov2-small.onnx

Input: float32 [batch, 3, 224, 224], ImageNet-normalized RGB. Output: the CLS token [batch, 384].
The runtime then needs only ONNX Runtime (CPU or Core ML), not PyTorch.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel

SRC = Path(__file__).resolve().parent.parent / "private" / "research" / "dinov2-small"


class Cls(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixels):
        return self.model(pixel_values=pixels).last_hidden_state[:, 0, :]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    model = AutoModel.from_pretrained(SRC, local_files_only=True, use_safetensors=True).eval()
    wrapped = Cls(model)
    dummy = torch.randn(2, 3, 224, 224)
    torch.onnx.export(
        wrapped,
        (dummy,),
        str(args.out),
        input_names=["pixels"],
        output_names=["cls"],
        dynamic_axes={"pixels": {0: "batch"}, "cls": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    import onnxruntime as ort

    session = ort.InferenceSession(str(args.out), providers=["CPUExecutionProvider"])
    got = session.run(None, {"pixels": dummy.numpy()})[0]
    with torch.inference_mode():
        want = wrapped(dummy).numpy()
    print("max abs diff vs PyTorch:", float(np.abs(got - want).max()), got.shape)


if __name__ == "__main__":
    main()
