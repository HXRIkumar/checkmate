"""Which product is on the scan pad? Few-shot SKU recognition on the real station camera.

    .vision/bin/python training/sku_probe.py --refs private/sku/refs --dev private/dev \
        --test private/holdout --detector models/checkmate-yolo11n-v6.onnx --out private/results/sku

--refs holds one tight crop per product (P1.png ... P7.png), cut from Hari's reference photos
with Grounding DINO (the v6 detector missed two of them on the white board).

Use: verify at scan time that the product on the pad is the product the point-of-sale scanned
(a swapped barcode or a "scan one, bag another" mistake shows up as a mismatch).
Crops: the product on the pad 400 ms after each labelled scan. The time comes from the labels
and the box from the detector (the package lying most inside the pad), so every crop is
labelled by the scanned SKU without extra annotation.
Gallery: one reference photo per product (1-shot), or the photos plus development-session
crops (few-shot). Encoders: DINOv2-small CLS embedding, and an HSV-histogram baseline.
Prototype = mean normalized embedding per SKU, prediction = nearest prototype (cosine).
Protocol: the gallery never contains crops of the clip being tested; session 2 is only ever a
query set.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from checkmate.detectors import open_detector
from checkmate.ledger import overlap
from checkmate.media import decode
from checkmate.recognition import Encoder, histogram, similarities

SKUS = ("P1", "P2", "P3", "P4", "P5", "P6", "P7")
DINO = Path(__file__).resolve().parent.parent / "private" / "research" / "dinov2-small"


def square(image, size=224):
    """Letterbox a crop to a square (grey padding), then resize."""
    w, h = image.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), (127, 127, 127))
    canvas.paste(image, ((side - w) // 2, (side - h) // 2))
    return canvas.resize((size, size), Image.BICUBIC)


def crop(frame_bgr, box, pad=0.08):
    h, w = frame_bgr.shape[:2]
    x0, y0, x1, y1 = box
    dx, dy = (x1 - x0) * pad, (y1 - y0) * pad
    x0, y0 = max(0, int((x0 - dx) * w)), max(0, int((y0 - dy) * h))
    x1, y1 = min(w, int((x1 + dx) * w)), min(h, int((y1 + dy) * h))
    return Image.fromarray(cv2.cvtColor(frame_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB))


def reference_crops(folder, detector):
    saved = sorted(Path(folder).glob("P*.png"))
    if saved:
        return {p.stem.upper(): Image.open(p).convert("RGB") for p in saved}
    out = {}
    for path in sorted(Path(folder).glob("*.JPG")) + sorted(Path(folder).glob("*.jpg")):
        sku = path.stem.split("-")[0].upper()
        image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        image.thumbnail((1280, 1280))
        bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        packages = [d for d in detector([bgr])[0] if d.cls == 0]
        # The product sits in the middle of the photo: take the best box near the centre.
        packages = [d for d in packages if abs((d.box[0] + d.box[2]) / 2 - 0.5) < 0.2]
        if packages:
            best = max(packages, key=lambda d: d.score)
            out[sku] = crop(bgr, best.box)
        else:  # fallback: central region
            out[sku] = crop(bgr, (0.3, 0.3, 0.7, 0.7), pad=0)
    return out


def scan_crops(root, detector, delay_ms=400):
    """[(clip, ms, sku, PIL crop or None)] for every labelled scan under root/<clip>/."""
    rows = []
    for folder in sorted(p for p in Path(root).iterdir() if (p / "truth.json").is_file()):
        plan = json.loads((folder / "plan.json").read_text())
        wanted = {s["ms"] + delay_ms: s for s in plan["scans"]}
        if not wanted:
            continue
        times = sorted(wanted)
        j = 0
        for ms, frame in decode(folder / "clip.mp4", 1920):
            while j < len(times) and ms >= times[j]:
                scan = wanted[times[j]]
                dets = [d for d in detector([frame])[0] if d.cls == 0]
                inside = [(overlap(d.box, plan["pad"]), d) for d in dets]
                inside = [(o, d) for o, d in inside if o >= 0.6]
                best = max(inside, key=lambda t: t[0] * t[1].score)[1] if inside else None
                rows.append(
                    (folder.name, scan["ms"], scan["sku"], crop(frame, best.box) if best else None)
                )
                j += 1
            if j >= len(times):
                break
    return rows


def evaluate(gallery, gallery_labels, queries, query_labels):
    scores = similarities(np.stack(gallery), gallery_labels, np.stack(queries), SKUS)
    predicted = [SKUS[i] for i in scores.argmax(axis=1)]
    correct = sum(p == y for p, y in zip(predicted, query_labels, strict=True))
    return correct, len(query_labels), predicted, scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", type=Path, required=True)
    ap.add_argument("--dev", type=Path, required=True)
    ap.add_argument("--test", type=Path)
    ap.add_argument("--detector", type=Path, required=True)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    detector = open_detector(args.detector, conf=0.25)
    refs = reference_crops(args.refs, detector)
    if set(refs) != set(SKUS):
        raise ValueError(f"reference photos found for {sorted(refs)}")
    dev = scan_crops(args.dev, detector)
    test = scan_crops(args.test, detector) if args.test else []
    encoder = Encoder(DINO, args.device)

    def embed(images):
        squares = [square(i) for i in images]
        return {
            "dinov2": list(encoder(squares)),
            "hsv": [histogram(i) for i in squares],
        }

    ref_vec = embed([refs[s] for s in SKUS])
    found_dev = [r for r in dev if r[3] is not None]
    found_test = [r for r in test if r[3] is not None]
    dev_vec = embed([r[3] for r in found_dev]) if found_dev else {"dinov2": [], "hsv": []}
    test_vec = embed([r[3] for r in found_test]) if found_test else {"dinov2": [], "hsv": []}
    result = {
        "detector": str(args.detector),
        "crops": {
            "dev": {"scans": len(dev), "found": len(found_dev)},
            "test": {"scans": len(test), "found": len(found_test)},
        },
        "dev_leave_one_clip_out": {},
        "test": {},
    }
    rows = []
    for enc in ("dinov2", "hsv"):
        # Development: each clip is queried with a gallery of the photos + the other clips' crops.
        hits = total = hits_1shot = 0
        for clip in sorted({r[0] for r in found_dev}):
            q = [i for i, r in enumerate(found_dev) if r[0] == clip]
            g = [i for i, r in enumerate(found_dev) if r[0] != clip]
            ql = [found_dev[i][2] for i in q]
            c1, n, _, _ = evaluate(ref_vec[enc], list(SKUS), [dev_vec[enc][i] for i in q], ql)
            gallery = ref_vec[enc] + [dev_vec[enc][i] for i in g]
            labels = list(SKUS) + [found_dev[i][2] for i in g]
            c, n, _, _ = evaluate(gallery, labels, [dev_vec[enc][i] for i in q], ql)
            hits, total, hits_1shot = hits + c, total + n, hits_1shot + c1
        result["dev_leave_one_clip_out"][enc] = {
            "1-shot (photos only)": f"{hits_1shot}/{total}",
            "few-shot (photos + other dev clips)": f"{hits}/{total}",
        }
        if found_test:
            tl = [r[2] for r in found_test]
            c1, n, p1, _ = evaluate(ref_vec[enc], list(SKUS), test_vec[enc], tl)
            gallery = ref_vec[enc] + dev_vec[enc]
            labels = list(SKUS) + [r[2] for r in found_dev]
            c, n, p, _ = evaluate(gallery, labels, test_vec[enc], tl)
            result["test"][enc] = {
                "1-shot (photos only)": f"{c1}/{n}",
                "few-shot (photos + all dev crops)": f"{c}/{n}",
            }
            if enc == "dinov2":
                rows = [
                    {"clip": r[0], "ms": r[1], "scanned": r[2], "1shot": a, "fewshot": b}
                    for r, a, b in zip(found_test, p1, p, strict=True)
                ]
    (args.out / "result.json").write_text(json.dumps(result, indent=2))
    (args.out / "test_predictions.json").write_text(json.dumps(rows, indent=2))
    sheet = [square(refs[s], 160) for s in SKUS] + [square(r[3], 160) for r in found_dev[:41]]
    grid = Image.new("RGB", (160 * 8, 160 * (-(-len(sheet) // 8))), "white")
    for i, im in enumerate(sheet):
        grid.paste(im, ((i % 8) * 160, (i // 8) * 160))
    grid.save(args.out / "crops-dev.jpg", quality=85)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
