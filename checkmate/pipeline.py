"""Learned pipeline: video -> detector (batched) -> ByteTrack -> scan binding -> ledger -> alerts.

The pipeline emits the same per-frame Observation/Issue stream as the classical camera
tracker, so it reuses the audited run format in run.py unchanged: every decision can be
replayed by `checkmate audit`, scored by `checkmate score` and rendered by `checkmate render`.
"""

import gzip
import json
import statistics
import time
from dataclasses import asdict
from pathlib import Path

from .binding import Binder
from .config import load
from .run import SEED, _record, read_plan, save_json
from .tracking import ByteTracker


def _pct(values, q):
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int(q * len(ordered)))], 3)


def _stats(values):
    return {
        "mean": round(statistics.fmean(values), 3) if values else None,
        "p50": _pct(values, 0.5),
        "p95": _pct(values, 0.95),
        "n": len(values),
    }


def make_detector(cfg, boxes=None):
    d = cfg.detector
    if d.kind == "oracle":
        from .detectors import OracleDetector

        if boxes is None:
            raise ValueError("the oracle detector needs simulated ground-truth boxes")
        return OracleDetector(boxes)
    from .detectors import DetrDetector, OnnxDetector

    if d.kind == "detr":
        return DetrDetector(cfg.model_path(), d.providers, d.conf, threads=d.threads)
    return OnnxDetector(
        cfg.model_path(), d.providers, d.input, d.conf, d.nms_iou, d.threads, d.absorb
    )


def _frames(source, detector, tracker, binder, cfg, settings, out):
    from .media import decode

    batch_size = cfg.detector.batch
    timing = {k: [] for k in ("decode", "track", "bind", "latency")}
    tracks_file = gzip.open(out / "tracks.jsonl.gz", "wt", compresslevel=3)  # noqa: SIM115 (generator-scoped)
    decoder = iter(decode(source, cfg.video.max_width))
    previous_ms = None
    intervals = []
    try:
        while True:
            batch = []
            while len(batch) < batch_size:
                t0 = time.perf_counter()
                item = next(decoder, None)
                if item is None:
                    break
                timing["decode"].append((time.perf_counter() - t0) * 1000)
                batch.append((*item, time.perf_counter()))
            if not batch:
                break
            detections = detector([f for _, f, _ in batch], [ms for ms, _, _ in batch])
            for (ms, frame, decoded_at), dets in zip(batch, detections, strict=True):
                if previous_ms is not None:
                    intervals.append(ms - previous_ms)
                previous_ms = ms

                def observe(due, ms=ms, frame=frame, dets=dets, decoded_at=decoded_at):
                    t0 = time.perf_counter()
                    tracks = tracker.update(ms, dets)
                    t1 = time.perf_counter()
                    observations, issues = binder.step(ms, frame, tracks, due)
                    t2 = time.perf_counter()
                    timing["track"].append((t1 - t0) * 1000)
                    timing["bind"].append((t2 - t1) * 1000)
                    timing["latency"].append((t2 - decoded_at) * 1000)
                    row = {
                        "ms": ms,
                        "dets": [[*(round(v, 5) for v in d.box), d.score, d.cls] for d in dets],
                        "tracks": [
                            [t.track_id, *(round(v, 5) for v in t.box), t.cls, int(t.matched)]
                            for t in tracks
                        ],
                    }
                    tracks_file.write(json.dumps(row, separators=(",", ":")) + "\n")
                    return observations, issues

                yield ms, observe
    finally:
        tracks_file.close()
    frame_ms = statistics.median(intervals) if intervals else 0
    stages = {k: _stats(v) for k, v in detector.timing.items()}
    stages.update({k: _stats(v) for k, v in timing.items()})
    # A live camera cannot fill a batch faster than it captures frames.
    stages["live_batch_wait_ms"] = round((batch_size - 1) * frame_ms, 1)
    settings["stage_ms"] = stages
    settings["median_frame_interval_ms"] = frame_ms
    save_json(out / "binding.json", binder.summary())


def analyse(plan_path, source, out, cfg=None, boxes=None):
    """Run the learned pipeline on one recording and write an auditable run folder."""
    import cv2

    cfg = cfg or load()
    plan, _ = read_plan(Path(plan_path))
    if cfg.detector.kind == "oracle" and plan["split"] != "fixture":
        raise ValueError("ground-truth boxes exist only for simulated fixtures")
    cv2.setRNGSeed(SEED)
    detector = make_detector(cfg, boxes)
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
    settings = {
        "input_kind": "simulated video" if plan["split"] == "fixture" else "recorded video",
        "tracker": f"{detector.name}+bytetrack",
        "seed": SEED,
        "max_width": cfg.video.max_width,
        "batch": cfg.detector.batch,
        "bridge_ms": cfg.ledger.bridge_ms,
        "ambiguous_overlap": cfg.ledger.ambiguous_overlap,
        "carry_ms": cfg.ledger.carry_ms,
        "config": cfg.to_dict(),
        "config_digest": cfg.digest,
        "perception": detector.describe(),
        "opencv": cv2.__version__,
    }
    out = Path(out)
    frames = _frames(source, detector, tracker, binder, cfg, settings, out)
    report = _record(Path(plan_path), Path(source), out, frames, settings)
    from .verdict import verdicts

    result = verdicts(report, json.loads((out / "binding.json").read_text()), plan["orders"])
    save_json(out / "verdicts.json", result)
    from .alerts import AlertLog

    AlertLog(out / "alerts.jsonl", cfg.alerts.sinks, quiet=True).replay(report, result)
    return report, result
