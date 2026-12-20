"""Make a folder of review images: evidence frames, training stills, layouts, real-photo probe.

    .venv/bin/python tools/review_samples.py --out private/review
Everything except the real-photo probe is SIMULATED and labelled as such.
"""

import argparse
import shutil
import sys
import zipfile
from pathlib import Path

import av
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from checkmate import synth  # noqa: E402
from checkmate.detectors import OnnxDetector  # noqa: E402


def frames_at(video, times_ms, width=1200):
    out, want = [], list(times_ms)
    with av.open(str(video)) as movie:
        for f in movie.decode(video=0):
            ms = float(f.pts * f.time_base * 1000)
            if want and ms >= want[0]:
                img = f.to_ndarray(format="bgr24")
                out.append(cv2.resize(img, (width, round(img.shape[0] * width / img.shape[1]))))
                want.pop(0)
    return out


def caption(img, text):
    img = img.copy()
    cv2.rectangle(img, (0, 0), (img.shape[1], 34), (20, 20, 20), -1)
    cv2.putText(img, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def grid(images, cols):
    rows = [images[i : i + cols] for i in range(0, len(images), cols)]
    rows[-1] += [np.zeros_like(images[0])] * (cols - len(rows[-1]))
    return np.vstack([np.hstack(r) for r in rows])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "private/review")
    ap.add_argument("--demo", type=Path, default=ROOT / "private/demo-v13/evidence.mp4")
    args = ap.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    # 1. Evidence video key frames (the packer's view).
    if args.demo.is_file():
        shots = frames_at(args.demo, [3000, 5200, 8800, 10800, 13600])
        names = [
            "scan: packet bound to unit",
            "P1 in wrong bag flagged",
            "both wrong: fixes needed",
            "P1 fix verified",
            "both fixed: VERIFIED, seal allowed",
        ]
        for i, (img, name) in enumerate(zip(shots, names, strict=False), start=1):
            cv2.imwrite(str(out / f"1-evidence-{i}.jpg"), caption(img, f"SIMULATED clip | {name}"))

    # 2. Training stills: v1 procedural vs v2 cut-paste (real textures + real distractors).
    assets_path = ROOT / "private/assets/grocery-train.npz"
    rng1, rng2 = np.random.default_rng(11), np.random.default_rng(11)
    assets = synth.load_assets(assets_path) if assets_path.is_file() else None
    tiles = []
    for _ in range(3):
        frame, labels = synth.random_still(rng1)
        tiles.append(caption(cv2.resize(draw(frame, labels), (640, 360)), "v1 still (procedural)"))
    for _ in range(3):
        frame, labels = synth.random_still(rng2, assets=assets)
        tiles.append(
            caption(
                cv2.resize(draw(frame, labels), (640, 360)),
                "v2 still (real textures + unlabelled real distractors)",
            )
        )
    cv2.imwrite(str(out / "2-training-stills-v1-vs-v2.jpg"), grid(tiles, 3))

    # 3. Session layouts of the locked test splits.
    tiles = []
    for split, clips in (
        ("sim-v1", ["swap_fix-s200", "swap_fix-s201"]),
        ("sim-v4", ["swap_fix-s500", "swap_fix-s501"]),
    ):
        for clip in clips:
            video = ROOT / "data" / split / clip / "clip.mp4"
            if video.is_file():
                tiles.append(caption(frames_at(video, [20000], 640)[0], f"{split} {clip}"))
    if tiles:
        cv2.imwrite(str(out / "3-session-layouts.jpg"), grid(tiles, 2))

    # 4. Confusion matrix of the final locked split.
    cm = ROOT / "private/results/eval-v4split-v13-modelv1/confusion-learned.png"
    if cm.is_file():
        shutil.copyfile(cm, out / "4-confusion-v1.3-sim-v4.png")

    # 5. Real-photo domain-gap probe (Grocery Store Dataset test split, MIT licence).
    archive = ROOT / "private/research/grocery.zip"
    if archive.is_file():
        tiles = []
        for tag, model in (
            ("v1", ROOT / "models/checkmate-yolo11n.onnx"),
            ("v3", ROOT / "models/checkmate-yolo11n-v3.onnx"),
            ("v5", ROOT / "models/checkmate-yolo11n-v5.onnx"),
        ):
            if not model.is_file():
                continue
            det = OnnxDetector(model, ("CPUExecutionProvider",), (384, 640), 0.1)
            with zipfile.ZipFile(archive) as z:
                names = [n for n in z.namelist() if "/dataset/test/" in n and n.endswith(".jpg")]
                picks = [
                    next(n for n in names if f"/test/{g}/" in n and k in n)
                    for g, k in (
                        ("Packages", "Milk"),
                        ("Fruit", "Apple"),
                        ("Vegetables", "Carrots"),
                    )
                ]
                for name in picks:
                    img = cv2.imdecode(np.frombuffer(z.read(name), np.uint8), cv2.IMREAD_COLOR)
                    img = detections(det, cv2.resize(img, (480, 480)))
                    group = name.split("/test/")[1].split("/")[0]
                    tiles.append(caption(img, f"REAL photo | {group} | detector {tag}"))
        if tiles:
            cv2.imwrite(str(out / "5-real-photo-probe.jpg"), grid(tiles, 3))

    # 7. Real overhead packaging: RPC validation checkout images (CC BY-NC-SA 4.0), never trained on.
    shard = ROOT / "private/research/rpc/validation-00000-of-00003.parquet"
    if shard.is_file():
        sys.path.insert(0, str(ROOT / "training"))
        from rpc_probe import load_rpc

        scenes = load_rpc(shard, 40)[::13]
        tiles = []
        for tag in ("v2", "v5", "v6"):
            model = ROOT / f"models/checkmate-yolo11n-{tag}.onnx"
            if not model.is_file():
                continue
            det = OnnxDetector(model, ("CPUExecutionProvider",), (384, 640), 0.1)
            for img, boxes in scenes:
                tiles.append(
                    caption(
                        detections(det, cv2.resize(img, (480, 480))),
                        f"REAL overhead | {len(boxes)} products | detector {tag}",
                    )
                )
        if tiles:
            cv2.imwrite(str(out / "7-real-overhead-rpc.jpg"), grid(tiles, len(scenes)))
    print("wrote", sorted(p.name for p in out.iterdir()))


def detections(det, img):
    """Draw confident (>= 0.5) detections on a square image: packages green, hands red."""
    size = img.shape[0]
    for d in det([img])[0]:
        if d.score < 0.5:
            continue
        x, y, r, b = (int(v * size) for v in d.box)
        color = (0, 220, 0) if d.cls == 0 else (0, 0, 255)
        cv2.rectangle(img, (x, y), (r, b), color, 2)
        label = f"{'package' if d.cls == 0 else 'hand'} {d.score:.2f}"
        cv2.putText(img, label, (x + 3, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return img


def draw(frame, labels):
    img = frame.copy()
    h, w = img.shape[:2]
    for c, x, y, bw, bh in labels:
        p0 = (int((x - bw / 2) * w), int((y - bh / 2) * h))
        p1 = (int((x + bw / 2) * w), int((y + bh / 2) * h))
        cv2.rectangle(img, p0, p1, (0, 220, 0) if c == 0 else (0, 0, 255), 2)
    return img


if __name__ == "__main__":
    main()
