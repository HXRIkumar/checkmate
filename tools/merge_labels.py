"""Merge per-annotator label files into one session labels file for tools/write_labels.py.

    .venv/bin/python tools/merge_labels.py --regions private/dev/regions.json \
        --empty s1-empty --out private/dev/labels.json annot-dev/d1/labels.json annot-dev/d2/...

Each input is {"clips": {clip: {"scans", "events", "clean", "notes"}}} (lists or dicts). Clips
named with --empty get no scans and no events. Notes are kept next to the clip they describe.
"""

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", type=Path, nargs="+")
    ap.add_argument("--regions", type=Path, required=True)
    ap.add_argument("--empty", nargs="*", default=[])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    merged = {
        "annotator": "labelling agents (same protocol as docs/REAL_FOOTAGE.md), merged",
        "session_regions": json.loads(args.regions.read_text()),
        "clips": {c: {"scans": [], "events": [], "clean": []} for c in args.empty},
    }
    for path in args.inputs:
        data = json.loads(path.read_text())
        for clip, item in data.get("clips", data).items():
            scans = [s if isinstance(s, list) else [s["ms"], s["sku"]] for s in item["scans"]]
            events = [
                e if isinstance(e, list) else [e["kind"], e["ms"], e["sku"], e["bag"]]
                for e in item["events"]
            ]
            merged["clips"][clip] = {
                "scans": [[int(ms), sku] for ms, sku in scans],
                "events": [[k, int(ms), sku, bag] for k, ms, sku, bag in events],
                "clean": item.get("clean", []),
                "notes": item.get("notes", ""),
                "source": path.parent.name,
            }
    args.out.write_text(json.dumps(merged, indent=1) + "\n")
    print(f"{len(merged['clips'])} clips -> {args.out}")


if __name__ == "__main__":
    main()
