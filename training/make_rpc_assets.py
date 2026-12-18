"""Export RPC checkout images (real packaging, overhead) as YOLO training data, with real hands.

    python training/make_rpc_assets.py test-00000-of-00011.parquet [more test shards] \
        --crops hagrid-hands-train.npz --yolo-dir /content/real_hands --images 3000

RPC (Wei et al. 2019, CC BY-NC-SA 4.0: non-commercial use only; detectors trained with it inherit
that restriction). Only *test*-split shards are accepted: the validation split is the held-out
benchmark in training/rpc_probe.py. Every product box becomes class 0 (package). In most images
1-2 real hand crops of HaGRID *training* people are pasted (synth.paste_hands), so real overhead
scenes are not learned as "never a hand"; a product left mostly hidden by a hand loses its label.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from checkmate.synth import paste_hands


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shards", type=Path, nargs="+")
    ap.add_argument("--crops", type=Path, required=True, help="npz of real hand crops (key: hands)")
    ap.add_argument("--yolo-dir", type=Path, required=True)
    ap.add_argument("--images", type=int, default=3000)
    ap.add_argument("--hand-rate", type=float, default=0.7)
    ap.add_argument("--max-side", type=int, default=960)
    args = ap.parse_args()
    import pyarrow.parquet as pq

    for shard in args.shards:
        if "test-" not in shard.name:
            raise SystemExit(f"{shard}: only RPC test-split shards may be used for training")
    crops = list(np.load(args.crops, allow_pickle=True)["hands"])
    rng = np.random.default_rng(1)
    (args.yolo_dir / "images").mkdir(parents=True, exist_ok=True)
    (args.yolo_dir / "labels").mkdir(parents=True, exist_ok=True)
    n = with_hands = 0
    for shard in args.shards:
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=100):
            for row in batch.to_pylist():
                if n >= args.images:
                    break
                img = cv2.imdecode(np.frombuffer(row["image"]["bytes"], np.uint8), cv2.IMREAD_COLOR)
                h, w = img.shape[:2]
                boxes = [
                    (x / w, y / h, (x + bw) / w, (y + bh) / h)
                    for x, y, bw, bh in row["objects"]["bbox"]
                ]
                scale = args.max_side / max(h, w)
                if scale < 1:
                    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                if rng.random() < args.hand_rate:
                    img, labels = paste_hands(img, rng, crops, boxes)
                    with_hands += 1
                else:
                    labels = [(0, (x + r) / 2, (y + b) / 2, r - x, b - y) for x, y, r, b in boxes]
                cv2.imwrite(str(args.yolo_dir / "images" / f"rpc_{n:05d}.jpg"), img)
                (args.yolo_dir / "labels" / f"rpc_{n:05d}.txt").write_text(
                    "".join(
                        f"{c} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n" for c, cx, cy, bw, bh in labels
                    )
                )
                n += 1
    print(f"exported {n} RPC images ({with_hands} with pasted real hands)")


if __name__ == "__main__":
    main()
