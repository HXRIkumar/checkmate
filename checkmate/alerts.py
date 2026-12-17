"""Operator alerts with a lifecycle: RAISED when a fix is needed, CLEARED only by verified evidence.

Sinks are local by design (console, JSON lines). A network sink would be a deployment decision,
so none is enabled here; add one by subclassing AlertLog.emit.
"""

import json
from pathlib import Path

RAISE = {"wrong_bag": "MOVE", "extra": "REMOVE_EXTRA"}
CLEAR = {"corrected": "MOVE", "returned": "REMOVE_EXTRA"}
CHECK_REASONS = ("scan not associated", "possible unscanned item", "check camera")


class AlertLog:
    def __init__(self, path=None, sinks=("console", "jsonl"), quiet=False):
        self.path = Path(path) if path else None
        self.sinks = set(sinks)
        self.quiet = quiet
        self.open = {}
        self.records = []

    def emit(self, record):
        self.records.append(record)
        if "console" in self.sinks and not self.quiet:
            stamp = f"{record['ms'] / 1000:8.3f}s"
            print(f"{stamp}  {record['status']:<7} {record['action']:<13} {record['message']}")
        if "jsonl" in self.sinks and self.path:
            with self.path.open("a") as f:
                f.write(json.dumps(record, separators=(",", ":")) + "\n")

    def on_event(self, event):
        kind = event["kind"]
        key = (event.get("unit"), RAISE.get(kind) or CLEAR.get(kind))
        if kind in RAISE:
            self.open[key] = event["ms"]
            verb = "Move" if kind == "wrong_bag" else "Remove extra"
            dest = f" to {event['target']}" if kind == "wrong_bag" else " to the table"
            self.emit(
                {
                    "ms": event["ms"],
                    "status": "RAISED",
                    "action": RAISE[kind],
                    "unit": event["unit"],
                    "sku": event["sku"],
                    "bag": event["bag"],
                    "target": event["target"],
                    "message": f"{verb} {event['sku']} from {event['bag']}{dest}",
                }
            )
        elif kind in CLEAR and key in self.open:
            raised = self.open.pop(key)
            self.emit(
                {
                    "ms": event["ms"],
                    "status": "CLEARED",
                    "action": CLEAR[kind],
                    "unit": event["unit"],
                    "sku": event["sku"],
                    "bag": event["bag"],
                    "open_ms": event["ms"] - raised,
                    "message": f"Verified: {event['sku']} now in {event['bag']}",
                }
            )
        elif kind == "uncertain" and any(r in event.get("reason", "") for r in CHECK_REASONS):
            self.emit(
                {
                    "ms": event["ms"],
                    "status": "CHECK",
                    "action": "INSPECT",
                    "unit": event["unit"],
                    "message": f"Check {event['unit']}: {event['reason']}",
                }
            )

    def replay(self, report, decisions=None):
        """Offline: rebuild the alert stream from an audited report, then close with a summary."""
        for event in report["events"]:
            self.on_event(event)
        if decisions:
            self.emit(
                {
                    "ms": report["final"]["ms"],
                    "status": "SUMMARY",
                    "action": "SEAL_CHECK",
                    "unit": None,
                    "counts": decisions["counts"],
                    "message": "Do not seal: open alerts"
                    if self.open
                    else (
                        "Seal allowed"
                        if report["final"]["status"] == "verified"
                        else f"Do not seal: status {report['final']['status']}"
                    ),
                }
            )
        return self.records
