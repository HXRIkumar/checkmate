"""Detector adapters. All return normalized xyxy Detections; none sees labels or future frames
except the explicitly named OracleDetector, which exists only to bound perception error in
ablations and is refused for recorded footage."""

import gzip
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from .schema import PACKAGE, Detection

ABSORB_PRE_NMS = 0.8  # NMS before absorbing: lets the whole-product candidate survive its parts
ABSORB_INSIDE = 0.9  # share of the inner box that must lie inside the outer one


def letterbox(frame, size):
    """Resize keeping aspect ratio and pad to (h, w) like Ultralytics. Returns image, scale, pad."""
    h, w = frame.shape[:2]
    th, tw = size
    scale = min(th / h, tw / w)
    nw, nh = round(w * scale), round(h * scale)
    px, py = (tw - nw) // 2, (th - nh) // 2
    canvas = np.full((th, tw, 3), 114, np.uint8)
    canvas[py : py + nh, px : px + nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return canvas, scale, (px, py)


class OnnxDetector:
    """YOLO (Ultralytics export, raw head without NMS) through ONNX Runtime.

    Output layout (B, 4 + classes, anchors): cx, cy, w, h in input pixels, then class scores.
    """

    name = "yolo-onnx"

    def __init__(
        self,
        model,
        providers=("CPUExecutionProvider",),
        size=(384, 640),
        conf=0.1,
        nms_iou=0.6,
        threads=4,
        absorb=0.0,
    ):
        import onnxruntime as ort

        model = Path(model)
        if not model.is_file():
            raise ValueError(f"detector model not found: {model}. See training/README.md")
        self.absorb = absorb
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        available = ort.get_available_providers()
        chosen = [p for p in providers if p in available] or ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(model), options, providers=chosen)
        self.input = self.session.get_inputs()[0]
        shape = self.input.shape
        self.fixed_batch = shape[0] if isinstance(shape[0], int) else None
        # YOLO26 exports end-to-end (NMS-free): (B, max_det, 6) rows of x0 y0 x1 y1 score class.
        self.end2end = self.session.get_outputs()[0].shape[-1] == 6
        self.size, self.conf, self.nms_iou = tuple(size), conf, nms_iou
        self.providers = self.session.get_providers()
        self.model_sha256 = hashlib.sha256(model.read_bytes()).hexdigest()
        self.fp16 = "float16" in self.input.type
        self.timing = {"preprocess": [], "inference": [], "postprocess": []}

    def _prepare(self, frames):
        images, meta = [], []
        for frame in frames:
            image, scale, pad = letterbox(frame, self.size)
            images.append(image)
            meta.append((scale, pad, frame.shape[1], frame.shape[0]))
        # One C++ pass for BGR->RGB, /255 and HWC->NCHW (1.7x faster than NumPy at batch 8,
        # identical within 6e-8).
        x = cv2.dnn.blobFromImages(images, 1 / 255.0, swapRB=True)
        return (x.astype(np.float16) if self.fp16 else x), meta

    def _decode(self, pred, meta):
        if getattr(self, "end2end", False):
            return self._decode_end2end(pred, meta)
        scale, (px, py), fw, fh = meta
        pred = pred.T  # anchors x (4 + classes)
        scores = pred[:, 4:]
        cls = scores.argmax(axis=1)
        best = scores[np.arange(len(cls)), cls]
        keep = best >= self.conf
        if not keep.any():
            return []
        xywh, best, cls = pred[keep, :4].astype(np.float32), best[keep], cls[keep]
        rects = np.c_[xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, 2:]]
        idx = cv2.dnn.NMSBoxesBatched(
            rects.tolist(),
            best.tolist(),
            cls.tolist(),
            self.conf,
            ABSORB_PRE_NMS if self.absorb else self.nms_iou,
        )
        idx = np.array(idx).reshape(-1)
        if self.absorb:
            idx, best = self._absorb(rects, best, cls, idx)
        out = []
        for i in idx:
            x, y, w, h = rects[i]
            box = (
                float(np.clip((x - px) / scale / fw, 0, 1)),
                float(np.clip((y - py) / scale / fh, 0, 1)),
                float(np.clip((x + w - px) / scale / fw, 0, 1)),
                float(np.clip((y + h - py) / scale / fh, 0, 1)),
            )
            if box[2] - box[0] > 1e-3 and box[3] - box[1] > 1e-3:
                out.append(Detection(box, round(float(best[i]), 4), int(cls[i])))
        return out

    def _absorb(self, rects, best, cls, keep):
        """One product, one box: a package box lying mostly inside another package box is that
        product seen again in part (the sticky-note pack as card and notes). The inner boxes go
        and the outer one gains the best inner score as a second vote, 1 - (1 - p)(1 - q): whole
        0.38 and card 0.44 are one packet at 0.65, enough to start a track. Then the usual NMS. `keep` comes from a
        permissive NMS (ABSORB_PRE_NMS), because the usual one deletes the whole-product
        candidate when one of its parts scores higher (IoU of whole and notes is about 0.65).
        """
        best = best.copy()
        packages = sorted(
            (int(i) for i in keep if cls[i] == PACKAGE), key=lambda i: -rects[i][2] * rects[i][3]
        )
        gone = set()
        for n, a in enumerate(packages):
            if a in gone or best[a] < self.absorb:
                continue
            ax, ay, aw, ah = rects[a]
            inner, parts = [], 0
            for b in packages[n + 1 :]:
                if b in gone:
                    continue
                bx, by, bw, bh = rects[b]
                iw = min(ax + aw, bx + bw) - max(ax, bx)
                ih = min(ay + ah, by + bh) - max(ay, by)
                inter = max(iw, 0.0) * max(ih, 0.0)
                if inter >= ABSORB_INSIDE * bw * bh:
                    inner.append(b)
                    # a near-duplicate of the outer box is not a part: plain NMS settles it
                    parts += inter < 0.75 * (aw * ah + bw * bh - inter)
            if parts:
                top = max(best[b] for b in inner)
                best[a] = 1 - (1 - best[a]) * (1 - top)
                gone.update(inner)
        keep = [int(i) for i in keep if int(i) not in gone]
        idx = cv2.dnn.NMSBoxesBatched(
            [rects[i].tolist() for i in keep],
            [float(best[i]) for i in keep],
            [int(cls[i]) for i in keep],
            self.conf,
            self.nms_iou,
        )
        return [keep[j] for j in np.array(idx).reshape(-1)], best

    def _decode_end2end(self, pred, meta):
        """NMS-free head: each row is already one final box in input pixels."""
        scale, (px, py), fw, fh = meta
        out = []
        for x0, y0, x1, y1, score, cls in pred[pred[:, 4] >= self.conf]:
            box = (
                float(np.clip((x0 - px) / scale / fw, 0, 1)),
                float(np.clip((y0 - py) / scale / fh, 0, 1)),
                float(np.clip((x1 - px) / scale / fw, 0, 1)),
                float(np.clip((y1 - py) / scale / fh, 0, 1)),
            )
            if box[2] - box[0] > 1e-3 and box[3] - box[1] > 1e-3:
                out.append(Detection(box, round(float(score), 4), int(cls)))
        return out

    def __call__(self, frames, times=None):
        import time

        t0 = time.perf_counter()
        x, meta = self._prepare(frames)
        t1 = time.perf_counter()
        if self.fixed_batch and len(frames) != self.fixed_batch:
            preds = np.concatenate(
                [self.session.run(None, {self.input.name: x[i : i + 1]})[0] for i in range(len(x))]
            )
        else:
            preds = self.session.run(None, {self.input.name: x})[0]
        t2 = time.perf_counter()
        results = [self._decode(p.astype(np.float32), m) for p, m in zip(preds, meta, strict=True)]
        t3 = time.perf_counter()
        n = len(frames)
        self.timing["preprocess"].append((t1 - t0) * 1000 / n)
        self.timing["inference"].append((t2 - t1) * 1000 / n)
        self.timing["postprocess"].append((t3 - t2) * 1000 / n)
        return results

    def describe(self):
        return {
            "detector": self.name,
            "providers": self.providers,
            "model_sha256": self.model_sha256,
            "input": list(self.size),
            "precision": "FP16" if self.fp16 else "FP32",
            "absorb": self.absorb,
        }


class DetrDetector:
    """DETR-family detector (RF-DETR export) through ONNX Runtime.

    One input (B, 3, H, W): RGB resized to the square input (no letterbox), ImageNet-normalized.
    Two outputs: boxes (B, queries, 4) as normalized cx, cy, w, h, and class logits
    (B, queries, C). Every query is one candidate object, so there is no NMS. `class_map` maps
    logit columns to our classes (-1 = ignore); it is read from the training labels' order.
    """

    name = "detr-onnx"
    MEAN = np.array([0.485, 0.456, 0.406], np.float32)
    STD = np.array([0.229, 0.224, 0.225], np.float32)

    def __init__(
        self, model, providers=("CPUExecutionProvider",), conf=0.1, class_map=None, threads=4
    ):
        import onnxruntime as ort

        model = Path(model)
        if not model.is_file():
            raise ValueError(f"detector model not found: {model}")
        if class_map is None:  # sidecar written at export: logit column -> our class (-1 none)
            sidecar = model.with_suffix(".classes.json")
            class_map = json.loads(sidecar.read_text()) if sidecar.is_file() else (0, 1)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        available = set(ort.get_available_providers())
        chosen = [p for p in providers if p in available] or ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(model), options, providers=chosen)
        self.input = self.session.get_inputs()[0]
        self.size = tuple(int(v) for v in self.input.shape[2:4])
        outs = self.session.get_outputs()
        self.box_out = next(i for i, o in enumerate(outs) if o.shape[-1] == 4)
        self.logit_out = 1 - self.box_out
        self.conf, self.class_map = conf, tuple(class_map)
        self.providers = self.session.get_providers()
        self.model_sha256 = hashlib.sha256(model.read_bytes()).hexdigest()
        self.timing = {"preprocess": [], "inference": [], "postprocess": []}

    def _decode(self, boxes, logits):
        scores = 1 / (1 + np.exp(-logits.astype(np.float32)))
        out = []
        for col, cls in enumerate(self.class_map):
            if cls < 0 or col >= scores.shape[1]:
                continue
            for q in np.flatnonzero(scores[:, col] >= self.conf):
                # A query counts once, under its best mapped class.
                best = max(
                    (c for c, k in enumerate(self.class_map) if k >= 0 and c < scores.shape[1]),
                    key=lambda c: scores[q, c],
                )
                if best != col:
                    continue
                cx, cy, w, h = boxes[q]
                box = tuple(
                    float(np.clip(v, 0, 1))
                    for v in (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
                )
                if box[2] - box[0] > 1e-3 and box[3] - box[1] > 1e-3:
                    out.append(Detection(box, round(float(scores[q, col]), 4), int(cls)))
        return out

    def __call__(self, frames, times=None):
        import time

        t0 = time.perf_counter()
        h, w = self.size
        x = np.stack(
            [
                (
                    cv2.cvtColor(cv2.resize(f, (w, h)), cv2.COLOR_BGR2RGB).astype(np.float32) / 255
                    - self.MEAN
                )
                / self.STD
                for f in frames
            ]
        ).transpose(0, 3, 1, 2)
        t1 = time.perf_counter()
        outs = self.session.run(None, {self.input.name: np.ascontiguousarray(x)})
        t2 = time.perf_counter()
        results = [
            self._decode(b, lg)
            for b, lg in zip(outs[self.box_out], outs[self.logit_out], strict=True)
        ]
        t3 = time.perf_counter()
        n = len(frames)
        self.timing["preprocess"].append((t1 - t0) * 1000 / n)
        self.timing["inference"].append((t2 - t1) * 1000 / n)
        self.timing["postprocess"].append((t3 - t2) * 1000 / n)
        return results

    def describe(self):
        return {
            "detector": self.name,
            "providers": self.providers,
            "model_sha256": self.model_sha256,
            "input": list(self.size),
            "class_map": list(self.class_map),
        }


def open_detector(model, providers=("CPUExecutionProvider",), size=(384, 640), conf=0.1, **kw):
    """The right adapter for an ONNX detector: two outputs with a box tensor means DETR."""
    import onnxruntime as ort

    outs = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"]).get_outputs()
    if len(outs) == 2 and any(o.shape[-1] == 4 for o in outs):
        return DetrDetector(model, providers, conf, **kw)
    return OnnxDetector(model, providers, size, conf)


class OracleDetector:
    """Ground-truth boxes from a simulated clip, optionally degraded. Ablation only."""

    name = "oracle"

    def __init__(self, boxes_path, min_vis=0.35, jitter=0.0, drop=0.0, seed=0):
        self.frames = {}
        with gzip.open(boxes_path, "rt") as f:
            for row in map(json.loads, f):
                self.frames[row["ms"]] = row["objects"]
        self.min_vis, self.jitter, self.drop = min_vis, jitter, drop
        self.rng = np.random.default_rng(seed)
        self.timing = {"preprocess": [], "inference": [], "postprocess": []}

    def __call__(self, frames, times):
        out = []
        for ms in times:
            dets = []
            for o in self.frames.get(ms, []):
                if o["cls"] < 0:  # "don't care" regions are not objects
                    continue
                if (
                    o["cls"] == PACKAGE and o["vis"] < self.min_vis
                ) or self.rng.random() < self.drop:
                    continue
                box = np.array(o["box"], float)
                if self.jitter:
                    size = np.r_[box[2:] - box[:2], box[2:] - box[:2]]
                    box = box + self.rng.normal(0, self.jitter, 4) * size
                x, y, r, b = np.clip(box, 0, 1)
                if r > x and b > y:
                    dets.append(Detection((x, y, r, b), 0.9, o["cls"]))
            out.append(dets)
        return out

    def describe(self):
        return {
            "detector": self.name,
            "jitter": self.jitter,
            "drop": self.drop,
            "warning": "ground-truth boxes: perception upper bound, not a model",
        }
