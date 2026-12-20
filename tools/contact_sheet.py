"""Timestamped contact sheets of a recording, for labelling events by eye.

    .venv/bin/python tools/contact_sheet.py private/holdout/s2-swap/clip.mp4 --every-ms 1000 \
        --out private/sheets/s2-swap

Times are the media clock used by `timing.csv` and every run (ms from the first frame).
`--crop` zooms into a normalized region, e.g. `--crop 0.5,0.4,1,1` for the scan pad.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from checkmate.media import decode


def sheets(video, every_ms, start_ms, end_ms, crop, tile, cols, rows):
    tiles, next_ms = [], start_ms
    for ms, frame in decode(video, 1920):
        if ms < next_ms:
            continue
        if end_ms is not None and ms > end_ms:
            break
        next_ms = ms + every_ms
        h, w = frame.shape[:2]
        if crop:
            x0, y0, x1, y1 = crop
            frame = frame[round(y0 * h) : round(y1 * h), round(x0 * w) : round(x1 * w)]
        scale = tile / frame.shape[1]
        small = cv2.resize(frame, (tile, round(frame.shape[0] * scale)), cv2.INTER_AREA)
        cv2.rectangle(small, (0, 0), (118, 26), (0, 0, 0), -1)
        cv2.putText(small, f"{ms / 1000:.2f}s", (4, 20), 0, 0.65, (255, 255, 255), 2)
        tiles.append(small)
        if len(tiles) == cols * rows:
            yield _grid(tiles, cols)
            tiles = []
    if tiles:
        yield _grid(tiles, cols)


def _grid(tiles, cols):
    th, tw = tiles[0].shape[:2]
    rows = -(-len(tiles) // cols)
    sheet = np.full((rows * (th + 4), cols * (tw + 4), 3), 40, np.uint8)
    for i, t in enumerate(tiles):
        y, x = (i // cols) * (th + 4), (i % cols) * (tw + 4)
        sheet[y : y + th, x : x + tw] = t
    return sheet


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--every-ms", type=int, default=1000)
    parser.add_argument("--start-ms", type=int, default=0)
    parser.add_argument("--end-ms", type=int)
    parser.add_argument("--crop", type=lambda s: [float(v) for v in s.split(",")])
    parser.add_argument("--tile", type=int, default=480)
    parser.add_argument("--cols", type=int, default=4)
    parser.add_argument("--rows", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    count = 0
    for i, sheet in enumerate(
        sheets(
            args.video,
            args.every_ms,
            args.start_ms,
            args.end_ms,
            args.crop,
            args.tile,
            args.cols,
            args.rows,
        )
    ):
        cv2.imwrite(str(args.out / f"sheet-{i:03d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
        count += 1
    print(f"{count} sheets in {args.out}")


if __name__ == "__main__":
    main()
