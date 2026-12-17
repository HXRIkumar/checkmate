"""Create a private calibration still and presentation-time index before any inference."""

import csv

import cv2
from PIL import Image, ImageDraw

from .ledger import label
from .media import CALIBRATION_MS, decode
from .run import digest, save_json


def _guide(frame, plan, path):
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    w, h = image.size
    drawing = ImageDraw.Draw(image)
    for i in range(1, 10):
        x, y = round(i * w / 10), round(i * h / 10)
        drawing.line((x, 0, x, 8), "white", 2)
        drawing.line((0, y, 8, y), "white", 2)
        drawing.text((x, 10), str(i / 10), "white", stroke_width=1, stroke_fill="black")
        drawing.text((10, y), str(i / 10), "white", stroke_width=1, stroke_fill="black")
    for name, rect in {**plan["zones"], "scan": plan["pad"]}.items():
        x, y, right, bottom = rect
        color = {"A": "#66D8F1", "B": "#FFC678", "scan": "#90EDB8"}[name]
        drawing.rectangle((x * w, y * h, right * w, bottom * h), outline=color, width=3)
        drawing.text(
            (x * w + 6, y * h + 6), name, color, font_size=24, stroke_width=2, stroke_fill="black"
        )
    image.save(path, quality=95)


def prepare(source, out, session, clip, split, pair=False):
    if split not in ("dev", "holdout"):
        raise ValueError("recorded sessions require dev or holdout")
    label(session)
    label(clip)
    source_hash = digest(source)
    plan = {
        "version": 1,
        "clip": clip,
        "session": session,
        "split": split,
        "order_source": "simulated",
        "scan_source": "simulated",
        "source_sha256": source_hash,
        "orders": {"A": ["P1"], "B": ["P4"]}
        if pair
        else {"A": ["P1", "P2", "P3"], "B": ["P4", "P5", "P6"]},
        "zones": {"A": [0.04, 0.06, 0.46, 0.62], "B": [0.54, 0.06, 0.96, 0.62]},
        "pad": [0.33, 0.65, 0.67, 0.98],
        "scans": [],
    }
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    previous = None
    count = 0
    with (out / "timing.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", "ms", "step_ms"])
        for ms, frame in decode(source, 960):
            if previous is None:
                _guide(frame, plan, out / "regions.jpg")
            writer.writerow([count, ms, ms - previous if previous is not None else ""])
            previous = ms
            count += 1
    if previous is None or previous < CALIBRATION_MS:
        raise ValueError("no usable recording after calibration")
    save_json(out / "plan.json", plan)
    save_json(
        out / "labels.template.json",
        {
            "clip": clip,
            "session": session,
            "source_sha256": source_hash,
            "label_source": "unlabelled",
            "clean_orders": [],
            "events": [],
        },
    )
    return count
