"""Real-time loop: frames arrive on a wall clock, the newest frame is processed, drops are counted.

    python -m checkmate live PLAN --source clip.mp4 --config configs/mac-coreml.toml   # paced file
    python -m checkmate live PLAN --source 0 --seconds 60                              # camera 0
Offline replay (`analyse`) processes every frame as fast as possible; this loop measures what a
live gate would see: capture-to-decision latency and dropped frames. A camera needs the
terminal's macOS camera permission. Scans come from the plan (simulated feed) on the same clock.
"""

import queue
import statistics
import threading
import time
from dataclasses import asdict
from pathlib import Path

from .alerts import AlertLog
from .binding import Binder
from .config import load
from .ledger import Ledger
from .pipeline import make_detector
from .run import read_plan
from .tracking import ByteTracker


def _frames_from_file(path, max_width, stop):
    """Yield (ms, frame) at the pace of their presentation timestamps."""
    from .media import decode

    start = time.perf_counter()
    for ms, frame in decode(path, max_width):
        delay = start + ms / 1000 - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        if stop.is_set():
            return
        yield ms, frame


def _frames_from_camera(index, max_width, stop):
    import cv2

    capture = cv2.VideoCapture(index)
    if not capture.isOpened():
        raise ValueError(f"camera {index} unavailable (check the terminal's camera permission)")
    start = time.perf_counter()
    try:
        while not stop.is_set():
            ok, frame = capture.read()
            if not ok:
                raise ValueError("camera stopped delivering frames")
            if frame.shape[1] > max_width:
                scale = max_width / frame.shape[1]
                frame = cv2.resize(frame, (max_width, round(frame.shape[0] * scale) // 2 * 2))
            yield round((time.perf_counter() - start) * 1000), frame
    finally:
        capture.release()


def live(plan_path, source, cfg=None, seconds=None, quiet=False):
    cfg = cfg or load()
    plan, scans = read_plan(Path(plan_path))
    detector = make_detector(cfg)
    tracker = ByteTracker(**asdict(cfg.tracker))
    appearance, names = cfg.appearance()
    binder = Binder(
        plan["zones"],
        plan["pad"],
        cfg.binding,
        appearance,
        recognise=names is not None,
        names=names,
    )
    ledger = Ledger(
        plan["orders"],
        plan["zones"],
        cfg.ledger.bridge_ms,
        cfg.ledger.ambiguous_overlap,
        cfg.ledger.carry_ms,
    )
    alerts = AlertLog(None, ("console",), quiet=quiet)
    latest = queue.Queue(maxsize=1)
    stop = threading.Event()
    counters = {"captured": 0, "dropped": 0, "error": None}

    def produce():
        try:
            frames = (
                _frames_from_camera(int(source), cfg.video.max_width, stop)
                if str(source).isdigit()
                else _frames_from_file(source, cfg.video.max_width, stop)
            )
            for ms, frame in frames:
                counters["captured"] += 1
                item = (ms, frame, time.perf_counter())
                try:
                    latest.put_nowait(item)
                except queue.Full:
                    try:
                        latest.get_nowait()  # discard the stale frame, keep the newest
                        counters["dropped"] += 1
                    except queue.Empty:
                        pass
                    latest.put_nowait(item)
                if seconds and ms > seconds * 1000:
                    break
        except Exception as exc:  # surfaced to the caller, never swallowed
            counters["error"] = repr(exc)
        finally:
            latest.put(None)

    thread = threading.Thread(target=produce, daemon=True)
    thread.start()
    latencies, processed, next_scan, seen_events = [], 0, 0, 0
    state = None
    try:
        while (item := latest.get()) is not None:
            ms, frame, captured_at = item
            due = []
            while next_scan < len(scans) and scans[next_scan][0] <= ms:
                due.append(scans[next_scan][1])
                next_scan += 1
            tracks = tracker.update(ms, detector([frame], [ms])[0])
            observations, issues = binder.step(ms, frame, tracks, due)
            state = ledger.step(ms, observations, due, issues)
            for event in ledger.events[seen_events:]:
                alerts.on_event(event)
            seen_events = len(ledger.events)
            latencies.append((time.perf_counter() - captured_at) * 1000)
            processed += 1
    finally:
        stop.set()
        thread.join(timeout=5)
    if counters["error"]:
        raise ValueError(f"capture failed: {counters['error']}")
    ordered = sorted(latencies)
    return {
        "source": str(source),
        "captured": counters["captured"],
        "processed": processed,
        "dropped": counters["captured"] - processed,
        "drop_fraction": round(1 - processed / max(1, counters["captured"]), 4),
        "latency_ms": {
            "p50": round(statistics.median(ordered), 2) if ordered else None,
            "p95": round(ordered[int(0.95 * (len(ordered) - 1))], 2) if ordered else None,
            "max": round(ordered[-1], 2) if ordered else None,
            "basis": "frame captured (or due on the file's clock) to ledger decision",
        },
        "final_status": state["status"] if state else None,
        "events": len(ledger.events),
        "providers": detector.describe().get("providers"),
    }
