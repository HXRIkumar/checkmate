"""Learned appearance for re-identifying a packet after the hand hid it: DINOv2-small via ONNX.

The binder compares a packet seen again (in a bag, after a carry) with its scan-time crop. The
default hue-saturation histogram (binding.signature) suits the simulator's coloured packets but
not white bottles on a white pad or a crop that changes background from pad to cardboard; a
self-supervised embedding describes the object itself. Computed only when the binder binds or
checks an identity, not on every frame. Export the model with training/export_dinov2.py.
"""

from pathlib import Path

import cv2
import numpy as np

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class Embedder:
    """(BGR frame, normalized box) -> unit-length CLS embedding; similarity is the dot product."""

    def __init__(self, model, providers=("CPUExecutionProvider",), pad=0.06, threads=4):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        # Between crops the threads sleep instead of spinning: the detector, the decoder and
        # other programs share these cores.
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(model), options, providers=list(providers))
        self.pad = pad
        self.size = self.session.get_inputs()[0].shape[2]  # fixed at export: 224 or 168

    def __call__(self, frame, box):
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = box
        dx, dy = (x1 - x0) * self.pad, (y1 - y0) * self.pad
        x0, y0 = max(0, int((x0 - dx) * w)), max(0, int((y0 - dy) * h))
        x1, y1 = min(w, int(np.ceil((x1 + dx) * w))), min(h, int(np.ceil((y1 + dy) * h)))
        crop = frame[y0:y1, x0:x1]
        if crop.shape[0] < 8 or crop.shape[1] < 8:
            return None
        side = max(crop.shape[:2])
        canvas = np.full((side, side, 3), 127, np.uint8)
        oy, ox = (side - crop.shape[0]) // 2, (side - crop.shape[1]) // 2
        canvas[oy : oy + crop.shape[0], ox : ox + crop.shape[1]] = crop
        rgb = cv2.cvtColor(
            cv2.resize(canvas, (self.size, self.size), interpolation=cv2.INTER_AREA),
            cv2.COLOR_BGR2RGB,
        )
        pixels = ((rgb.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None]
        vector = self.session.run(None, {"pixels": np.ascontiguousarray(pixels)})[0][0]
        return vector / max(float(np.linalg.norm(vector)), 1e-9)


def cosine(a, b):
    if a is None or b is None:
        return 0.0
    return float(np.dot(a, b))


class Catalog:
    """Identity as "which catalogue product is this?": one reference photo per product.

    The signature of a crop is its probability distribution over the catalogue (softmax of the
    DINOv2 cosine to each product's prototype); the similarity of two signatures is the
    probability that both show the same product. Units of one product are interchangeable for
    order checking, so this is the identity the binder needs, and unlike a pairwise appearance
    match it does not depend on the crop's background (white pad vs cardboard tray).
    """

    def __init__(self, embedder, folder, temperature=20.0):
        import cv2
        from PIL import Image

        paths = sorted(Path(folder).glob("*.png"))
        if not paths:
            raise ValueError(f"no product photos (*.png) in {folder}")
        self.names = [p.stem for p in paths]
        whole = (0.0, 0.0, 1.0, 1.0)
        prototypes = [
            embedder(
                cv2.cvtColor(np.asarray(Image.open(p).convert("RGB")), cv2.COLOR_RGB2BGR), whole
            )
            for p in paths
        ]
        self.prototypes = np.stack(prototypes)
        self.embedder, self.temperature = embedder, temperature

    def signature(self, frame, box):
        vector = self.embedder(frame, box)
        if vector is None:
            return None
        logits = self.temperature * (self.prototypes @ vector)
        p = np.exp(logits - logits.max())
        return p / p.sum()

    @staticmethod
    def similarity(a, b):
        if a is None or b is None:
            return 0.0
        return float(np.dot(a, b))
