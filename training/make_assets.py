"""Build the cut-paste asset pack for detector v2 from the Grocery Store Dataset TRAIN split.

    .venv/bin/python training/make_assets.py private/research/grocery.zip --out private/assets/grocery-train.npz

Real package photos become package textures (labelled); fruit and vegetable photos become
unlabelled distractors (hard negatives). Only the TRAIN split is used, so the domain probe on the
TEST split stays disjoint. Crops are downscaled (max side 160 px) and kept out of version control.
Dataset: Klasson et al. 2019, MIT licence.
"""

import argparse
import zipfile
from pathlib import Path

import cv2
import numpy as np


def crop(image, rng, keep=0.7):
    h, w = image.shape[:2]
    ch, cw = int(h * keep), int(w * keep)
    y, x = int(rng.integers(0, h - ch + 1)), int(rng.integers(0, w - cw + 1))
    out = image[y : y + ch, x : x + cw]
    scale = 160 / max(out.shape[:2])
    return cv2.resize(out, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("archive", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-group", type=int, default=400)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    groups = {"Packages": [], "Fruit": [], "Vegetables": []}
    with zipfile.ZipFile(args.archive) as z:
        names = [n for n in z.namelist() if "/dataset/train/" in n and n.lower().endswith(".jpg")]
        for group in groups:
            pool = [n for n in names if f"/dataset/train/{group}/" in n]
            for name in rng.choice(pool, size=min(args.per_group, len(pool)), replace=False):
                image = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_COLOR)
                if image is not None:
                    _, jpg = cv2.imencode(".jpg", crop(image, rng), [cv2.IMWRITE_JPEG_QUALITY, 90])
                    groups[group].append(jpg.ravel())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    packages = np.empty(len(groups["Packages"]), dtype=object)
    packages[:] = groups["Packages"]
    distractors = np.empty(len(groups["Fruit"]) + len(groups["Vegetables"]), dtype=object)
    distractors[:] = groups["Fruit"] + groups["Vegetables"]
    np.savez_compressed(args.out, packages=packages, distractors=distractors)
    print(f"{len(packages)} package textures, {len(distractors)} distractors -> {args.out}")


if __name__ == "__main__":
    main()
