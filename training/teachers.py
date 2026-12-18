"""Zero-shot, text-prompted "teacher" detectors (open-vocabulary foundation models).

They need no training on our classes: a text prompt such as "box" or "hand" is enough. They are
far too slow for the packing loop, so they label footage offline and a small student (our YOLO11n)
is fine-tuned on their reviewed boxes. Every teacher returns, per image, a list of
(class, score, (x0, y0, x1, y1) normalized) with class 0 = package, 1 = hand.

    OWLv2           google/owlv2-base-patch16-ensemble   Apache 2.0
    Grounding DINO  IDEA-Research/grounding-dino-base    Apache 2.0
    YOLOE           Ultralytics yoloe-11l-seg.pt         AGPL-3.0

The prompt lists are fixed here, written for grocery-style items, not tuned on any benchmark.
"""

import cv2
import numpy as np

PACKAGE_PROMPTS = ("product", "package", "box", "bottle", "can", "bag")
HAND_PROMPTS = ("hand",)


def _classes():
    return [0] * len(PACKAGE_PROMPTS) + [1] * len(HAND_PROMPTS), [*PACKAGE_PROMPTS, *HAND_PROMPTS]


def _nms(dets, iou=0.6, cross_class_iou=0.8):
    """Class-wise NMS across prompts (several prompts can fire on one object), then one class
    per object: a near-identical box of the other class with a lower score is dropped."""
    import torch
    from torchvision.ops import batched_nms, nms

    if not dets:
        return []
    boxes = torch.tensor([d[2] for d in dets], dtype=torch.float32)
    scores = torch.tensor([d[1] for d in dets], dtype=torch.float32)
    keep = batched_nms(boxes, scores, torch.tensor([d[0] for d in dets]), iou)
    keep = keep[nms(boxes[keep], scores[keep], cross_class_iou)]
    return [dets[i] for i in keep.tolist()]


class Owlv2:
    name = "owlv2-base-ensemble"

    def __init__(self, device="cuda", min_score=0.02):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        repo = "google/owlv2-base-patch16-ensemble"
        self.processor = Owlv2Processor.from_pretrained(repo)
        self.model = Owlv2ForObjectDetection.from_pretrained(repo).to(device).eval()
        self.device, self.min_score, self.torch = device, min_score, torch
        self.cls, self.texts = _classes()
        self.texts = [f"a photo of a {t}" for t in self.texts]

    def __call__(self, images):
        out = []
        for img in images:
            h, w = img.shape[:2]
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            inputs = self.processor(text=[self.texts], images=rgb, return_tensors="pt").to(
                self.device
            )
            with self.torch.no_grad():
                res = self.model(**inputs)
            side = max(h, w)  # OWLv2 pads to a square: boxes are relative to the padded image
            post = getattr(self.processor, "post_process_grounded_object_detection", None)
            post = post or self.processor.post_process_object_detection  # transformers < 4.51
            r = post(res, threshold=self.min_score, target_sizes=self.torch.tensor([[side, side]]))[
                0
            ]
            dets = [
                (self.cls[int(lab)], float(s), [b[0] / w, b[1] / h, b[2] / w, b[3] / h])
                for s, lab, b in zip(r["scores"], r["labels"], r["boxes"].tolist(), strict=True)
            ]
            out.append(_nms(dets))
        return out


class GroundingDino:
    name = "grounding-dino-base"

    def __init__(self, device="cuda", min_score=0.05):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        repo = "IDEA-Research/grounding-dino-base"
        self.processor = AutoProcessor.from_pretrained(repo)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(repo).to(device).eval()
        self.device, self.min_score, self.torch = device, min_score, torch
        self.cls, self.texts = _classes()

        # Class of each query from its token scores: the best package-prompt token against the
        # best hand-prompt token. (Matching the decoded phrase text instead gave one packet two
        # boxes, one per class, when a query's phrase mixed both prompts.)
        self.prompt, spans, start = "", [], 0
        for text in self.texts:
            spans.append((start, start + len(text)))
            self.prompt += text + ". "
            start = len(self.prompt)
        self.prompt = self.prompt.strip()
        offsets = self.processor.tokenizer(self.prompt, return_offsets_mapping=True)[
            "offset_mapping"
        ]
        self.tokens = [[], []]
        for t, (a, b) in enumerate(offsets):
            for (s, e), c in zip(spans, self.cls, strict=True):
                if b > a and a >= s and b <= e:
                    self.tokens[c].append(t)

    def __call__(self, images):
        out = []
        for img in images:
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            inputs = self.processor(images=rgb, text=self.prompt, return_tensors="pt").to(
                self.device
            )
            with self.torch.no_grad():
                res = self.model(**inputs)
            probs = res.logits.sigmoid()[0]  # queries x text tokens
            per_class = self.torch.stack([probs[:, t].max(dim=1).values for t in self.tokens], 1)
            scores, classes = per_class.max(dim=1)
            boxes = res.pred_boxes[0]  # cx, cy, w, h normalized to the image
            keep = (scores >= self.min_score).nonzero().flatten().tolist()
            dets = []
            for i in keep:
                cx, cy, bw, bh = boxes[i].tolist()
                box = [
                    max(0.0, cx - bw / 2),
                    max(0.0, cy - bh / 2),
                    min(1.0, cx + bw / 2),
                    min(1.0, cy + bh / 2),
                ]
                dets.append((int(classes[i]), float(scores[i]), box))
            out.append(_nms(dets))
        return out


class Yoloe:
    name = "yoloe-11l"

    def __init__(self, device="cuda", min_score=0.02, weights="yoloe-11l-seg.pt"):
        from ultralytics import YOLOE

        self.model = YOLOE(weights)
        self.cls, texts = _classes()
        self.model.set_classes(list(texts), self.model.get_text_pe(list(texts)))
        self.device, self.min_score = device, min_score

    def __call__(self, images):
        out = []
        for res in self.model.predict(
            images, conf=self.min_score, device=self.device, verbose=False
        ):
            h, w = res.orig_shape
            dets = [
                (self.cls[int(c)], float(s), [b[0] / w, b[1] / h, b[2] / w, b[3] / h])
                for c, s, b in zip(
                    res.boxes.cls.tolist(),
                    res.boxes.conf.tolist(),
                    res.boxes.xyxy.tolist(),
                    strict=True,
                )
            ]
            out.append(_nms(dets))
        return out


class Student:
    """Our ONNX detector, scored with the same code for a like-for-like comparison."""

    def __init__(self, path, min_score=0.02):
        from pathlib import Path

        from checkmate.detectors import open_detector

        self.name = Path(path).stem
        self.det = open_detector(Path(path), ("CPUExecutionProvider",), (384, 640), min_score)

    def __call__(self, images):
        return [[(d.cls, d.score, list(d.box)) for d in self.det([img])[0]] for img in images]


TEACHERS = {"owlv2": Owlv2, "gdino": GroundingDino, "yoloe": Yoloe}


def average_precision(preds, gts, cls, iou=0.5):
    """AP50 (all-point interpolation) for one class, plus the best-F1 operating point.

    preds: per image [(cls, score, box)]; gts: per image [box] of that class.
    """
    from checkmate.evaluate import _iou

    scored = []  # (score, is_true_positive)
    for p, g in zip(preds, gts, strict=True):
        p = sorted((d for d in p if d[0] == cls), key=lambda d: -d[1])
        used = np.zeros(len(g), bool)
        mat = _iou([d[2] for d in p], g) if p and g else None
        for i, d in enumerate(p):
            j = -1
            if mat is not None:
                cand = np.where(~used & (mat[i] >= iou))[0]
                if len(cand):
                    j = cand[np.argmax(mat[i][cand])]
                    used[j] = True
            scored.append((d[1], j >= 0))
    n_gt = sum(len(g) for g in gts)
    scored.sort(key=lambda t: -t[0])
    tp = np.cumsum([t for _, t in scored]) if scored else np.zeros(0)
    fp = np.cumsum([not t for _, t in scored]) if scored else np.zeros(0)
    recall = tp / max(n_gt, 1)
    precision = tp / np.maximum(tp + fp, 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1] if len(precision) else precision
    ap = float(np.sum(np.diff(np.r_[0, recall]) * envelope)) if len(recall) else 0.0
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    best = int(np.argmax(f1)) if len(f1) else 0
    return {
        "ap50": round(ap, 4),
        "n_gt": n_gt,
        "best_f1": round(float(f1[best]), 4) if len(f1) else 0.0,
        "at_score": round(scored[best][0], 4) if scored else None,
        "precision": round(float(precision[best]), 4) if len(f1) else 0.0,
        "recall": round(float(recall[best]), 4) if len(f1) else 0.0,
    }
