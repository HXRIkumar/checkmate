"""Export DINOv2-small (the local, hash-checked copy) to ONNX for appearance embeddings.

    .vision/bin/python training/export_dinov2.py --out models/dinov2-small.onnx
    .vision/bin/python training/export_dinov2.py --size 168 --out models/dinov2-small-168.onnx

Input: float32 [batch, 3, size, size], ImageNet-normalized RGB. Output: the CLS token [batch, 384].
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


class Lean(torch.nn.Module):
    """The same numbers from less work: position embeddings interpolated once at export, and the
    last block and the final norm computed for the CLS token only."""

    def __init__(self, model, size):
        super().__init__()
        self.model = model
        emb = model.embeddings
        tokens = (size // emb.patch_size) ** 2 + 1
        with torch.no_grad():
            pos = emb.interpolate_pos_encoding(torch.zeros(1, tokens, 384), size, size)
        self.register_buffer("pos", pos.clone())

    def forward(self, pixels):
        emb = self.model.embeddings
        x = emb.patch_embeddings.projection(pixels).flatten(2).transpose(1, 2)
        batch = x.shape[0]
        x = torch.cat((emb.cls_token.expand(batch, -1, -1), x), dim=1) + self.pos
        layers = self.model.encoder.layer
        for layer in layers[:-1]:
            x = layer(x)
        last = layers[-1]
        att = last.attention
        heads, dim = att.num_attention_heads, att.head_dim
        h = last.norm1(x)
        q = att.q_proj(h[:, :1]).reshape(batch, 1, heads, dim).transpose(1, 2)
        k = att.k_proj(h).reshape(batch, -1, heads, dim).transpose(1, 2)
        v = att.v_proj(h).reshape(batch, -1, heads, dim).transpose(1, 2)
        w = torch.softmax(torch.matmul(q, k.transpose(2, 3)) * att.scaling, dim=-1)
        o = torch.matmul(w, v).transpose(1, 2).reshape(batch, 1, heads * dim)
        y = x[:, :1] + last.layer_scale1(att.o_proj(o))
        y = y + last.layer_scale2(last.mlp(last.norm2(y)))
        return self.model.layernorm(y)[:, 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--size", type=int, default=224, help="multiple of the 14 px patch")
    args = ap.parse_args()
    model = AutoModel.from_pretrained(SRC, local_files_only=True, use_safetensors=True).eval()
    wrapped = Lean(model, args.size)
    dummy = torch.randn(2, 3, args.size, args.size)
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
        want = Cls(model)(dummy).numpy()
    print("max abs diff vs PyTorch:", float(np.abs(got - want).max()), got.shape)


if __name__ == "__main__":
    main()
