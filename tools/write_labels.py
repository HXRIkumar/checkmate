"""Write truth.json and the plan's measured regions + simulated scan feed from one labels file.

    .venv/bin/python tools/write_labels.py LABELS.json --root private/holdout

LABELS.json holds, per session, the regions measured on the empty frame and, per clip, the
scans ([ms, sku]), the physical events ([kind, ms, sku, bag]) and the orders that were packed
correctly. This is the same information `tools/annotator.html` exports, in a form that can be
reviewed as text. The scan feed stands in for a point-of-sale log: it holds only what a scanner
would report (time and SKU) plus the order the SKU belongs to.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from checkmate.run import read_plan


def target(sku, orders, scanned):
    """The order a SKU belongs to; otherwise docs/EVALUATE.md's codes: a scanned surplus unit is
    "extra", an unexpected product that was never scanned is "unknown" (an unscanned item)."""
    code = "extra" if sku in scanned else "unknown"
    return next((bag for bag, skus in orders.items() if sku in skus), code)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("labels", type=Path)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--label-source", default="provisional")
    args = parser.parse_args()
    labels = json.loads(args.labels.read_text())
    regions = labels["session_regions"]
    for clip, item in labels["clips"].items():
        folder = args.root / clip
        plan_path = folder / "plan.json"
        plan = json.loads(plan_path.read_text())
        plan["zones"], plan["pad"] = regions["zones"], regions["pad"]
        scanned = {sku for _, sku in item["scans"]}
        plan["scans"] = [
            {
                "ms": ms,
                "unit": f"u{i + 1}",
                "sku": sku,
                "target": target(sku, plan["orders"], scanned),
            }
            for i, (ms, sku) in enumerate(sorted(item["scans"]))
        ]
        plan_path.write_text(json.dumps(plan, indent=2) + "\n")
        read_plan(plan_path)  # validates regions and the scan feed
        template = json.loads((folder / "labels.template.json").read_text())
        truth = {
            **template,
            "label_source": args.label_source,
            "clean_orders": item["clean"],
            "events": [
                {
                    "kind": kind,
                    "ms": ms,
                    "sku": sku,
                    "bag": bag,
                    "target": target(sku, plan["orders"], scanned),
                }
                for kind, ms, sku, bag in sorted(item["events"], key=lambda e: e[1])
            ],
        }
        (folder / "truth.json").write_text(json.dumps(truth, indent=2) + "\n")
        print(f"{clip}: {len(plan['scans'])} scans, {len(truth['events'])} events")


if __name__ == "__main__":
    main()
