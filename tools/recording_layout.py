"""Draw the recording setup reference (docs/assets/recording-layout.jpg).

    .venv/bin/python tools/recording_layout.py

Left: what the phone should see (top-down, landscape). Middle: side view of the mount.
Right: a frame of a SIMULATED clip with the same layout, for comparison.
"""

from pathlib import Path

import av
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FONT = cv2.FONT_HERSHEY_SIMPLEX


def text(img, s, xy, scale=0.6, color=(30, 30, 30), thick=1):
    cv2.putText(img, s, xy, FONT, scale, color, thick, cv2.LINE_AA)


def camera_view(w=960, h=540):
    img = np.full((h, w, 3), (214, 222, 226), np.uint8)  # table
    cv2.rectangle(img, (2, 2), (w - 3, h - 3), (60, 60, 60), 3)
    for x0, name, items, col in (
        (40, "A", "P1  P2  P3", (90, 140, 200)),
        (520, "B", "P4  P5  P6", (90, 170, 120)),
    ):
        cv2.rectangle(img, (x0, 40), (x0 + 400, 300), col, -1)
        cv2.rectangle(img, (x0 + 18, 58), (x0 + 382, 282), tuple(int(c * 0.8) for c in col), -1)
        text(img, f"CONTAINER {name}", (x0 + 120, 150), 0.9, (255, 255, 255), 2)
        text(img, f"order {name}: {items}", (x0 + 110, 190), 0.65, (255, 255, 255), 1)
        text(img, "whole box + its bottom visible", (x0 + 70, 270), 0.5, (240, 240, 240), 1)
    cv2.rectangle(img, (340, 345), (620, 520), (252, 252, 252), -1)
    cv2.rectangle(img, (340, 345), (620, 520), (120, 120, 120), 1)
    text(img, "SCAN PAD", (420, 400), 0.8, (40, 40, 40), 2)
    text(img, "(sheet of A4 paper)", (398, 428), 0.55)
    text(img, "show ONE item here,", (390, 465), 0.55)
    text(img, "hand away for 1 s", (400, 490), 0.55)
    for i, x in enumerate(range(40, 40 + 7 * 37, 37)):
        cv2.rectangle(img, (x, 400), (x + 30, 440), (70, 90, 160), -1)
        text(img, f"P{i + 1}", (x + 3, 427), 0.45, (255, 255, 255), 1)
    text(img, "items wait here", (60, 470), 0.55)
    text(img, "(P7 = extra item)", (60, 495), 0.5)
    cv2.circle(img, (800, 450), 34, (120, 150, 200), -1)
    text(img, "your", (782, 445), 0.5, (255, 255, 255))
    text(img, "hands", (778, 465), 0.5, (255, 255, 255))
    text(img, "come in from your side (bottom)", (650, 510), 0.5)
    return img


def side_view(w=480, h=540):
    img = np.full((h, w, 3), 250, np.uint8)
    cv2.rectangle(img, (40, 430), (440, 450), (120, 100, 80), -1)  # table top
    cv2.line(img, (70, 450), (70, 530), (120, 100, 80), 6)
    cv2.line(img, (410, 450), (410, 530), (120, 100, 80), 6)
    cv2.rectangle(img, (90, 395), (190, 430), (90, 140, 200), -1)
    cv2.rectangle(img, (290, 395), (390, 430), (90, 170, 120), -1)
    text(img, "A", (132, 420), 0.6, (255, 255, 255), 2)
    text(img, "B", (332, 420), 0.6, (255, 255, 255), 2)
    cv2.line(img, (450, 450), (450, 70), (90, 90, 90), 4)  # stand
    cv2.line(img, (450, 70), (250, 70), (90, 90, 90), 4)  # arm
    cv2.rectangle(img, (205, 62), (295, 78), (20, 20, 20), -1)  # phone, face down
    cv2.line(img, (250, 78), (90, 395), (180, 180, 180), 1)
    cv2.line(img, (250, 78), (390, 395), (180, 180, 180), 1)
    cv2.arrowedLine(img, (30, 78), (30, 425), (200, 60, 60), 2, tipLength=0.04)
    text(img, "70-100 cm", (36, 250), 0.6, (200, 60, 60), 2)
    text(img, "iPhone, camera pointing", (150, 40), 0.55)
    text(img, "straight down, landscape", (150, 58), 0.55)
    text(img, "SIDE VIEW", (170, 500), 0.7, (40, 40, 40), 2)
    text(img, "tripod arm / shelf / board", (230, 105), 0.45, (90, 90, 90))
    return img


def sim_frame(w=960, h=540):
    video = ROOT / "data/sim-v5/clean-s600/clip.mp4"
    with av.open(str(video)) as movie:
        for f in movie.decode(video=0):
            if f.pts * f.time_base > 9:
                img = cv2.resize(f.to_ndarray(format="bgr24"), (w, h))
                break
    text(img, "REFERENCE: same layout in our SIMULATION", (20, 30), 0.7, (255, 255, 255), 2)
    return img


def main():
    left, mid, right = camera_view(), side_view(), sim_frame()
    top = np.full((60, left.shape[1] + mid.shape[1] + right.shape[1], 3), 255, np.uint8)
    text(top, "WHAT THE PHONE SEES (top-down, landscape)", (20, 40), 0.8, (20, 20, 20), 2)
    text(top, "HOW TO MOUNT IT", (left.shape[1] + 20, 40), 0.8, (20, 20, 20), 2)
    text(
        top,
        "WHAT IT LOOKS LIKE IN OUR SIMULATION",
        (left.shape[1] + mid.shape[1] + 20, 40),
        0.8,
        (20, 20, 20),
        2,
    )
    out = np.vstack([top, np.hstack([left, mid, right])])
    path = ROOT / "docs/assets/recording-layout.jpg"
    cv2.imwrite(str(path), out, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(path)


if __name__ == "__main__":
    main()
