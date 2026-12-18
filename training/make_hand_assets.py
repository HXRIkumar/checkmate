"""Real-hand assets from the HaGRID 30k sample (CC BY-SA 4.0), split by person.

    python make_hand_assets.py hagrid-sample-30k-384p.zip --crops hand_assets.npz --eval hagrid_eval.npz

- People are split by a stable hash of `user_id`: ~10% are held out and never used for crops.
- Training people -> tight hand crops (JPEG bytes, max side 160 px) for cut-paste into the
  synthetic packing scenes (checkmate.synth, assets["hands"]).
- Held-out people -> labelled real images (all annotated hand boxes, xyxy normalized) for a
  real-hand detection benchmark (`training/hand_probe.py`).
Photos show people's faces; crops are tight around hands. Keep both outputs private.
Dataset: HaGRID (Kapitanov et al.), 30k/384p sample by cj-mills on Hugging Face.
"""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np


def held_out(user_id, share=10):
    return int(hashlib.sha256(user_id.encode()).hexdigest(), 16) % 100 < share


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("archive", type=Path)
    ap.add_argument("--crops", type=Path, required=True)
    ap.add_argument("--eval", type=Path, required=True)
    ap.add_argument("--max-crops", type=int, default=3000)
    ap.add_argument("--eval-images", type=int, default=400)
    ap.add_argument("--yolo-dir", type=Path, help="also export training people's photos for YOLO")
    ap.add_argument("--yolo-images", type=int, default=3000)
    ap.add_argument(
        "--paste-packages",
        action="store_true",
        help="paste 1-4 labelled procedural packets onto each exported photo (synth.paste_packages)",
    )
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    z = zipfile.ZipFile(args.archive)
    names = z.namelist()
    ann = {}
    for n in names:
        if n.endswith(".json") and "/ann_" in n:
            ann.update(json.loads(z.read(n)))
    images = [n for n in names if n.lower().endswith(".jpg") and Path(n).stem in ann]
    rng.shuffle(images)
    crops, evals, users = [], [], {"train": set(), "eval": set()}
    for n in images:
        a = ann[Path(n).stem]
        split = "eval" if held_out(a["user_id"]) else "train"
        if split == "eval" and len(evals) >= args.eval_images:
            continue
        if split == "train" and len(crops) >= args.max_crops:
            continue
        img = cv2.imdecode(np.frombuffer(z.read(n), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        boxes = [(x, y, x + bw, y + bh) for x, y, bw, bh in a["bboxes"]]
        users[split].add(a["user_id"])
        if split == "eval":
            _, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            evals.append({"jpg": jpg.ravel(), "boxes": boxes, "labels": a["labels"]})
            continue
        for x, y, r, b in boxes:
            if min((r - x) * w, (b - y) * h) < 28:
                continue
            mx, my = 0.08 * (r - x) * w, 0.08 * (b - y) * h
            x0, y0 = max(0, int(x * w - mx)), max(0, int(y * h - my))
            x1, y1 = min(w, int(r * w + mx)), min(h, int(b * h + my))
            crop = img[y0:y1, x0:x1]
            scale = 160 / max(crop.shape[:2])
            if scale < 1:
                crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            _, jpg = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
            crops.append(jpg.ravel())
    assert not users["train"] & users["eval"], "a person appears in both splits"
    exported = 0
    if args.yolo_dir:
        # Whole real photos of training people, every annotated hand labelled class 1 (hand).
        (args.yolo_dir / "images").mkdir(parents=True, exist_ok=True)
        (args.yolo_dir / "labels").mkdir(parents=True, exist_ok=True)
        for n in images:
            a = ann[Path(n).stem]
            if held_out(a["user_id"]):
                continue
            if exported >= args.yolo_images:
                break
            lines = [
                f"1 {x + w / 2:.6f} {y + h / 2:.6f} {w:.6f} {h:.6f}\n" for x, y, w, h in a["bboxes"]
            ]
            raw = z.read(n)
            if args.paste_packages:
                # Labelled packets on real photos, so "real-looking" stops meaning "no packet".
                from checkmate.synth import paste_packages

                img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
                hands_xyxy = [(x, y, x + w, y + h) for x, y, w, h in a["bboxes"]]
                img, packets = paste_packages(img, rng, avoid=hands_xyxy)
                lines += [
                    f"{c} {cx:.6f} {cy:.6f} {pw:.6f} {ph:.6f}\n" for c, cx, cy, pw, ph in packets
                ]
                raw = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
            (args.yolo_dir / "images" / f"real_{exported:05d}.jpg").write_bytes(raw)
            (args.yolo_dir / "labels" / f"real_{exported:05d}.txt").write_text("".join(lines))
            exported += 1
    hands = np.empty(len(crops), dtype=object)
    hands[:] = crops
    np.savez_compressed(args.crops, hands=hands)
    imgs = np.empty(len(evals), dtype=object)
    imgs[:] = [e["jpg"] for e in evals]
    np.savez_compressed(
        args.eval,
        images=imgs,
        meta=np.array(json.dumps([{k: e[k] for k in ("boxes", "labels")} for e in evals])),
    )
    print(
        json.dumps(
            {
                "crops": len(crops),
                "train_people": len(users["train"]),
                "eval_images": len(evals),
                "eval_people": len(users["eval"]),
                "eval_boxes": sum(len(e["boxes"]) for e in evals),
                "yolo_images": exported,
            }
        )
    )


if __name__ == "__main__":
    main()
