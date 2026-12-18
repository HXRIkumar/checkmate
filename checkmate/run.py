"""Reproducible run format for explicit observations and local camera recordings."""

import gzip
import hashlib
import json
import platform
import resource
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path

from .ledger import (
    Issue,
    Ledger,
    Observation,
    Scan,
    check_box,
    label,
    overlap,
    scan_only,
    unique_scans,
)

SEED = 7
FIELDS = {
    "version",
    "clip",
    "session",
    "split",
    "order_source",
    "scan_source",
    "orders",
    "zones",
    "pad",
    "scans",
}


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def code_digest(folder=None):
    files = sorted((folder or Path(__file__).parent).glob("*.py"))
    return hashlib.sha256("".join(p.name + digest(p) for p in files).encode()).hexdigest()


def save_json(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def read_plan(path):
    plan = json.loads(path.read_text())
    if set(plan) - {"source_sha256"} != FIELDS or plan["version"] != 1:
        raise ValueError("invalid session fields or version. Keep labels separate from inputs")
    label(plan["clip"])
    label(plan["session"])
    if plan["split"] not in ("fixture", "dev", "holdout"):
        raise ValueError("unknown recording split")
    if plan["order_source"] not in ("simulated", "recorded") or plan["scan_source"] not in (
        "simulated",
        "recorded",
    ):
        raise ValueError("declare order and scan sources")
    Ledger(plan["orders"], plan["zones"])
    check_box(plan["pad"])
    if any(overlap(plan["pad"], box) for box in plan["zones"].values()):
        raise ValueError("scan area intersects bag")
    scans = []
    for row in plan["scans"]:
        if set(row) != {"ms", "unit", "sku", "target"}:
            raise ValueError("each scan needs ms, unit, sku and target only")
        ms = row["ms"]
        if type(ms) is not int or ms < 0 or (scans and ms < scans[-1][0]):
            raise ValueError("invalid scan time or nonchronological feed")
        scans.append((ms, Scan(row["unit"], row["sku"], row["target"])))
    unique_scans(s for _, s in scans)
    return plan, scans


def peak_mib():
    units = 1024**2 if sys.platform == "darwin" else 1024
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / units, 2)


def trace_records(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        for line in f:
            row = json.loads(line)
            yield (
                row["ms"],
                [Observation(**o) for o in row["observations"]],
                [Issue(**i) for i in row.get("issues", [])],
            )


def _process(plan, scans, frames, emit, bridge_ms=0, ambiguous_overlap=0.30, carry_ms=0):
    ledger = Ledger(plan["orders"], plan["zones"], bridge_ms, ambiguous_overlap, carry_ms)
    next_scan, count = 0, 0
    for ms, observe in frames:
        due = []
        while next_scan < len(scans) and scans[next_scan][0] <= ms:
            due.append(scans[next_scan][1])
            next_scan += 1
        observations, issues = observe(due)
        final = ledger.step(ms, observations, due, issues)
        emit(ms, observations, issues, final)
        count += 1
    if not count or next_scan != len(scans):
        raise ValueError("empty input or scan beyond last frame")
    return {
        "frames": count,
        "final": final,
        "events": ledger.events,
        "scan_only": scan_only(plan["orders"], [s for _, s in scans]),
    }


def _record(plan_path, source, out, frames, settings):
    plan, scans = read_plan(plan_path)
    source_hash = digest(source)
    if plan.get("source_sha256", source_hash) != source_hash:
        raise ValueError("plan belongs to a different recording")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    trace = out / "trace.jsonl.gz"
    save_json(out / "plan.json", {**plan, "source_sha256": source_hash})
    snapshot = out / "code"
    snapshot.mkdir()
    for path in Path(__file__).parent.glob("*.py"):
        shutil.copyfile(path, snapshot / path.name)
    dependencies = Path(__file__).parent.parent / "requirements.txt"
    if dependencies.is_file():
        shutil.copyfile(dependencies, snapshot / "requirements.txt")
    started = time.perf_counter()
    with gzip.open(trace, "xt", compresslevel=3) as writer:

        def emit(ms, observations, issues, state):
            writer.write(
                json.dumps(
                    {
                        "ms": ms,
                        "observations": [asdict(o) for o in observations],
                        "issues": [asdict(i) for i in issues],
                        "state": state,
                    },
                    separators=(",", ":"),
                    allow_nan=False,
                )
                + "\n"
            )

        result = _process(
            plan,
            scans,
            frames,
            emit,
            settings.get("bridge_ms", 0),
            settings.get("ambiguous_overlap", 0.30),
            settings.get("carry_ms", 0),
        )
    elapsed = time.perf_counter() - started
    report = {
        **result,
        **settings,
        "clip": plan["clip"],
        "session": plan["session"],
        "split": plan["split"],
        "order_source": plan["order_source"],
        "scan_source": plan["scan_source"],
        "source_sha256": source_hash,
        "trace_sha256": digest(trace),
        "plan_sha256": digest(out / "plan.json"),
        "code_sha256": code_digest(snapshot),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "peak_process_mib": peak_mib(),
        "processing_seconds": round(elapsed, 6),
        "processing_fps": round(result["frames"] / elapsed, 2),
    }
    save_json(out / "report.json", report)
    save_json(
        out / "checksums.json",
        {str(p.relative_to(out)): digest(p) for p in sorted(out.rglob("*")) if p.is_file()},
    )
    return report


def _observed(path):
    for ms, observations, issues in trace_records(path):
        yield ms, lambda due, obs=observations, flags=issues: (obs, flags)


def replay(plan, source, out):
    if read_plan(plan)[0]["split"] != "fixture":
        raise ValueError("event fixtures require split=fixture")
    return _record(
        plan,
        source,
        out,
        _observed(source),
        {"input_kind": "simulated observations", "tracker": "none"},
    )


def audit(out, source=None):
    """Recompute the decisions from the saved observations, independent of the detector."""
    checks = json.loads((out / "checksums.json").read_text())
    required = {"report.json", "plan.json", "trace.jsonl.gz"}
    if not required.issubset(checks):
        raise ValueError("incomplete run")
    for name, expected in checks.items():
        path = (out / name).resolve()
        if not path.is_relative_to(out.resolve()) or not path.is_file() or digest(path) != expected:
            raise ValueError(f"changed run file: {name}")
    report = json.loads((out / "report.json").read_text())
    if code_digest(out / "code") != report["code_sha256"]:
        raise ValueError("source code snapshot mismatch")
    if source is not None and digest(source) != report["source_sha256"]:
        raise ValueError("original input checksum mismatch")
    trace = out / "trace.jsonl.gz"
    if (
        digest(trace) != report["trace_sha256"]
        or digest(out / "plan.json") != report["plan_sha256"]
    ):
        raise ValueError("plan or observation checksum mismatch")
    plan, scans = read_plan(out / "plan.json")
    for key in ("clip", "session", "source_sha256", "split", "order_source", "scan_source"):
        if plan[key] != report[key]:
            raise ValueError(f"metadata mismatch in {key}")
    if plan["split"] == "fixture":
        expected_kind = (
            "simulated observations" if report["tracker"] == "none" else "simulated video"
        )
    else:
        expected_kind = "recorded video"
    if report["input_kind"] != expected_kind:
        raise ValueError("recording origin mismatch")
    with gzip.open(trace, "rt") as recorded:

        def verify(ms, observations, issues, state):
            if json.loads(next(recorded))["state"] != state:
                raise ValueError(f"state mismatch at {ms} ms")

        recomputed = _process(
            plan,
            scans,
            _observed(trace),
            verify,
            report.get("bridge_ms", 0),
            report.get("ambiguous_overlap", 0.30),
            report.get("carry_ms", 0),
        )
    for key, value in recomputed.items():
        if json.loads(json.dumps(value)) != report[key]:
            raise ValueError(f"replay mismatch in {key}")
    return report


def video(plan, source, out, mode="appearance", max_width=960):
    import av
    import cv2
    import numpy as np

    from .media import CALIBRATION_MS, observe_video

    data, scans = read_plan(plan)
    if scans and scans[0][0] < CALIBRATION_MS:
        raise ValueError("scan during background calibration")
    if not 480 <= max_width <= 1920 or mode not in ("spatial", "appearance"):
        raise ValueError("invalid width or tracker")
    cv2.setRNGSeed(SEED)
    cv2.setNumThreads(2)
    kind = "simulated video" if data["split"] == "fixture" else "recorded video"
    settings = {
        "input_kind": kind,
        "tracker": mode,
        "seed": SEED,
        "max_width": max_width,
        "cv_threads": cv2.getNumThreads(),
        "backend": "CPU",
        "precision": "uint8 BGR, float32 features",
        "model_revision": None,
        "opencv": cv2.__version__,
        "pyav": av.__version__,
        "numpy": np.__version__,
    }
    return _record(plan, source, out, observe_video(source, data, settings), settings)
