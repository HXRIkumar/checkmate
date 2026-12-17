"""One-off label migration: mark the burned-in SIMULATED disclosure as a "don't care" region.

    .venv/bin/python tools/add_ignore_regions.py data/sim-v1

Clips rendered before the generator wrote ignore regions (sim-v1, 18 Dec 2026) get the same
object that `checkmate.synth.make_clip` now writes. Only ground-truth boxes change; videos,
plans, truth timelines and every system output stay untouched. Idempotent.
"""

import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from checkmate.synth import IGNORE, WATERMARK


def migrate(path):
    with gzip.open(path, "rt") as f:
        rows = [json.loads(line) for line in f]
    changed = 0
    for row in rows:
        if not any(o["cls"] == IGNORE for o in row["objects"]):
            row["objects"].append(
                {"cls": IGNORE, "box": list(WATERMARK), "note": "disclosure overlay"}
            )
            changed += 1
    if changed:
        with gzip.open(path, "wt") as f:
            for row in rows:
                f.write(json.dumps(row, separators=(",", ":")) + "\n")
    return changed


if __name__ == "__main__":
    total = sum(migrate(p) for p in sorted(Path(sys.argv[1]).glob("*/boxes.jsonl.gz")))
    print(f"added ignore regions to {total} frames")
