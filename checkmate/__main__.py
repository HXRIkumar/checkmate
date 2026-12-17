"""Local CHECKMATE command line."""

import argparse
import json
from pathlib import Path

from .metrics import aggregate, score
from .run import audit, replay, video


def describe(event):
    kind = event["kind"]
    if kind == "uncertain":
        return f"Check {event['unit']} — {event['reason']}"
    sku, bag, target = event["sku"], event["bag"], event["target"]
    return {
        "scan": f"Scan {sku} for {target}",
        "place": f"Observed {sku} in {bag}",
        "remove": f"Removed {sku} from {bag}",
        "wrong_bag": f"Move {sku} from {bag} to {target}",
        "corrected": f"Verified correction — {sku} in {bag}",
        "extra": f"Remove extra {sku} from {bag}",
        "returned": f"Return confirmed — {sku} outside bags",
    }[kind]


def show(report):
    print(f"CHECKMATE  /  {report['input_kind'].upper()}  /  {report['tracker']}")
    print(
        f"Orders {report['order_source']}   Scans {report['scan_source']}   Split {report['split']}"
    )
    print("Scan-only totals", "match" if report["scan_only"]["matches"] else "differ")
    if "alignment_anchors" in report:
        for bag in sorted({"A", "B"} - set(report["alignment_anchors"])):
            print(f"Check {bag} manually. Too few visible edges to verify alignment.")
    for event in report["events"]:
        print(f"{event['ms'] / 1000:7.3f}s  {describe(event)}")
    state = report["final"]
    print(f"{state['status'].upper()}   {state['contents']}")
    for review in state["reviews"]:
        print(f"Check {review['unit']} — {review['reason']}")


def main():
    parser = argparse.ArgumentParser(prog="python -m checkmate")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser(
        "prepare", help="Make a private region preview, timestamp index and empty input forms"
    )
    p.add_argument("source", type=Path)
    p.add_argument("--session", required=True)
    p.add_argument("--clip", required=True)
    p.add_argument("--split", choices=("dev", "holdout"), required=True)
    p.add_argument("--pair", action="store_true", help="Use the two-packet pilot orders")
    p.add_argument("--out", type=Path, required=True)
    for name, desc in (
        ("replay", "Replay a simulated observation file"),
        ("video", "Analyse a local recording"),
    ):
        p = sub.add_parser(name, help=desc)
        p.add_argument("plan", type=Path)
        p.add_argument("source", type=Path)
        p.add_argument("--out", type=Path, required=True, help="New private run folder")
        if name == "video":
            p.add_argument("--tracker", choices=("spatial", "appearance"), default="appearance")
            p.add_argument("--width", type=int, default=960)
    p = sub.add_parser("audit", help="Verify the saved trace and rebuild the decisions")
    p.add_argument("run", type=Path)
    p.add_argument("--source", type=Path, help="Also verify the original file hash")
    p = sub.add_parser("render", help="Overlay an audited trace on its original recording")
    p.add_argument("run", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("score", help="Compare a run to separate labels")
    p.add_argument("run", type=Path)
    p.add_argument("truth", type=Path)
    p = sub.add_parser(
        "batch", help="Pool comparable clips and check for repeated sessions across splits"
    )
    p.add_argument(
        "--pair", type=Path, nargs=2, action="append", metavar=("RUN", "TRUTH"), required=True
    )
    p.add_argument(
        "--dev",
        type=Path,
        action="append",
        default=[],
        help="Development run to check against holdout",
    )
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            from .prepare import prepare

            count = prepare(args.source, args.out, args.session, args.clip, args.split, args.pair)
            print(
                f"Indexed {count} frames. Check regions.jpg and enter scan times in plan.json before analysis."
            )
        elif args.command == "replay":
            show(replay(args.plan, args.source, args.out))
        elif args.command == "video":
            show(video(args.plan, args.source, args.out, args.tracker, args.width))
        elif args.command == "audit":
            data = audit(args.run, args.source)
            print(
                f"Verified {data['frames']} frames and {len(data['events'])} events from saved observations."
            )
        elif args.command == "render":
            from .render import render

            render(args.run, args.source, args.out)
            print(f"Rendered {args.out}")
        elif args.command == "batch":
            print(
                json.dumps(
                    aggregate(
                        [score(run, truth) for run, truth in args.pair],
                        [audit(path) for path in args.dev],
                    ),
                    indent=2,
                )
            )
        elif args.command == "score":
            print(json.dumps(score(args.run, args.truth), indent=2))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
