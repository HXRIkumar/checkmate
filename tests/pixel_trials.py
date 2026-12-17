"""In-memory detector diagnostics. No footage or accuracy claims. No rendered output."""

import argparse
import platform
import time
from pathlib import Path

import cv2
import numpy as np

from checkmate.camera import Camera
from checkmate.ledger import Ledger, Scan
from checkmate.run import SEED, code_digest, digest, peak_mib, save_json
from tests.test_camera import BASE, PAD, ZONES, packet

# Each expectation is independent of both trackers.
EXPECTED = {
    "clean": ("verified", []),
    "swap": ("verified", ["P1", "P4"]),
    "held": ("verified", ["P1", "P4"]),
    "turned": ("verified", ["P1", "P4"]),
    "pass": ("verified", []),
    "hidden": ("uncertain", []),
    "unscanned": ("uncertain", []),
    "touching": ("uncertain", []),
    "six": ("verified", []),
}
PAD_CENTER = (320, 290)
LEFT = (150, 84)
RIGHT = (490, 160)


def _inputs(name):
    # Pixel coordinates, with a 100 ms sample interval. Labelled scan times only.
    items = {}

    def still(n, scan=None):
        for i in range(n):
            yield dict(items), [scan] if scan and i == 0 else []

    def show(unit):
        items[unit] = (*PAD_CENTER, 0, False)
        yield from still(3, Scan(str(unit), f"P{unit}", "A" if unit <= 3 else "B"))

    def move(unit, end, held=False, angle=0, release=True):
        x, y, old, _ = items[unit]
        for i in range(1, 10):
            a = i / 9
            items[unit] = (
                round((1 - a) * x + a * end[0]),
                round((1 - a) * y + a * end[1]),
                round((1 - a) * old + a * angle),
                held,
            )
            yield from still(1)
        if release:
            items[unit] = (*end, angle, False)
        yield from still(7)

    if name == "six":
        for key, x in zip([1, 4, 2, 5, 3, 6], [70, 390, 160, 480, 250, 570], strict=True):
            yield from show(key)
            yield from move(key, (x, 100))
        return
    yield from show(1)
    if name == "hidden":
        items.clear()
        yield from still(5)
        items[1] = (*RIGHT, 0, False)
        yield from still(8)
        return
    swapped = name in ("swap", "held", "turned")
    held = name == "held"
    angle = 39 if name == "turned" else 0
    if name == "pass":
        yield from move(1, RIGHT, held=True, release=False)
    yield from move(1, RIGHT if swapped else LEFT, held=held, angle=angle)
    yield from show(4)
    yield from move(4, LEFT if swapped else RIGHT, held=held, angle=-angle)
    if swapped:
        yield from move(1, (150, 166), held=held)
        yield from move(4, (490, 80), held=held)
    if name == "unscanned":
        items[7] = (247, 160, 0, False)
        yield from still(8)
    if name == "touching":
        items[1] = (270, 282, 0, False)
        items[4] = (298, 282, 0, False)
        yield from still(8)


def _pixels(items, width):
    frame = BASE.copy()
    for unit, (x, y, angle, held) in items.items():
        printed = packet(unit)
        if angle:
            transform = cv2.getRotationMatrix2D((36, 28), angle, 1.0)
            transform[:, 2] += (x - 36, y - 28)
            cv2.warpAffine(
                printed, transform, (640, 360), dst=frame, borderMode=cv2.BORDER_TRANSPARENT
            )
        else:
            frame[y - 28 : y + 28, x - 36 : x + 36] = printed
        if held:
            cv2.rectangle(frame, (x - 51, y - 9), (x - 30, 359), (110, 148, 218), -1)
    return cv2.resize(frame, (width, width * 9 // 16))


def run_trial(name, mode, width):
    cv2.setNumThreads(2)
    cv2.setRNGSeed(SEED)
    ledger = Ledger(
        {"A": ["P1", "P2", "P3"], "B": ["P4", "P5", "P6"]}
        if name == "six"
        else {"A": ["P1"], "B": ["P4"]},
        ZONES,
    )
    camera = Camera(_pixels({}, width), ZONES, PAD, mode)
    timings = []
    review = 0
    for i, (items, scans) in enumerate(_inputs(name)):
        frame = _pixels(items, width)
        t = time.perf_counter_ns()
        obs, issues = camera.observe(i * 100, frame, scans)
        state = ledger.step(i * 100, obs, scans, issues)
        timings.append((time.perf_counter_ns() - t) / 1e6)
        review += int(bool(state["reviews"]))
    wrong = [e["sku"] for e in ledger.events if e["kind"] == "wrong_bag"]
    outcome = (state["status"], wrong)
    return {
        "source": "simulated pixels",
        "name": name,
        "tracker": mode,
        "frames": len(timings),
        "review_frames": review,
        "wrong": wrong,
        "end": state["status"],
        "passed": outcome == EXPECTED[name],
        "expected": EXPECTED[name],
        "events": ledger.events,
        "last_checks": state["reviews"],
        "processing_ms": timings,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int, choices=[640, 960], default=960)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    save_json(
        args.out / "config.json",
        {
            "platform": platform.platform(),
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "width": args.width,
            "seed": SEED,
            "threads": 2,
            "code_sha256": code_digest(),
            "trial_sha256": digest(Path(__file__)),
            "fixture_sha256": digest(Path(__file__).with_name("test_camera.py")),
            "source": "simulated pixels",
            "timed": "tracker and ledger only. No file decoding, generation or rendering.",
        },
    )
    for mode in ("spatial", "appearance"):
        results = []
        for name in EXPECTED:
            r = run_trial(name, mode, args.width)
            results.append(r)
            print(mode, name, r["passed"], r["end"], r["wrong"], flush=True)
        ms = [v for row in results for v in row["processing_ms"]]
        summary = {
            "frames": len(ms),
            "fps": 1000 / np.mean(ms),
            "p95_ms": float(np.percentile(ms, 95)),
            "peak_process_mib": peak_mib(),
            "failures": [r["name"] for r in results if not r["passed"]],
        }
        print(mode, summary, flush=True)
        save_json(args.out / f"{mode}.json", {"summary": summary, "trials": results})


if __name__ == "__main__":
    main()
