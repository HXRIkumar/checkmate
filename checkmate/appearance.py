"""Learned appearance for re-identifying a packet after the hand hid it: DINOv2-small via ONNX.

The binder compares a packet seen again (in a bag, after a carry) with its scan-time crop. The
default hue-saturation histogram (binding.signature) suits the simulator's coloured packets but
not white bottles on a white pad or a crop that changes background from pad to cardboard; a
self-supervised embedding describes the object itself. Computed only when the binder binds or
checks an identity, not on every frame. Export the model with training/export_dinov2.py.
"""

import cv2
import numpy as np

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class Embedder:
    """(BGR frame, normalized box) -> unit-length CLS embedding; similarity is the dot product."""

    def __init__(self, model, providers=("CPUExecutionProvider",), pad=0.06):
        import onnxruntime as ort

        self.session = ort.InferenceSession(str(model), providers=list(providers))
        self.pad = pad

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
            cv2.resize(canvas, (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB
        )
        pixels = ((rgb.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None]
        vector = self.session.run(None, {"pixels": np.ascontiguousarray(pixels)})[0][0]
        return vector / max(float(np.linalg.norm(vector)), 1e-9)


def cosine(a, b):
    if a is None or b is None:
        return 0.0
    return float(np.dot(a, b))
