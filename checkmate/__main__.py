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
    if kind == "carry":
        return f"Carried out of view — {event['sku']} (path inferred from the hand)"
    if kind == "identified":
        return f"Recognised {event['sku']} — {event['reason']}"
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
    p.add_argument("--products", type=Path, help='JSON of display names, {"P1": "Body mist"}')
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
    p = sub.add_parser(
        "analyse", help="Learned pipeline: detector, ByteTrack, scan binding, ledger"
    )
    p.add_argument("plan", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("--out", type=Path, required=True, help="New private run folder")
    p.add_argument("--config", type=Path, help="TOML settings (default: built-in defaults)")
    p.add_argument("--boxes", type=Path, help="Simulated ground-truth boxes (oracle only)")
    p = sub.add_parser("evaluate", help="Score every method on a folder of labelled clips")
    p.add_argument("dataset", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", help="Only clips of this split (from manifest.json or plan.json)")
    p.add_argument("--config", type=Path)
    p.add_argument(
        "--methods",
        default="scan-only,spatial,appearance,learned",
        help="Comma list from scan-only, spatial, appearance, learned, oracle",
    )
    p = sub.add_parser("synth", help="Render SIMULATED scripted clips with ground truth")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dev-seeds", type=int, nargs="*", default=[100])
    p.add_argument("--test-seeds", type=int, nargs="*", default=[200, 201])
    p.add_argument("--scenarios", nargs="*")
    p.add_argument(
        "--layout",
        choices=("fixed", "session"),
        default="session",
        help="session: bag/pad geometry drawn per seed (one seed = one session)",
    )
    p = sub.add_parser("demo", help="SIMULATED end-to-end demo: clip, analysis, audit, video")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scenario", default="swap_fix")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--config", type=Path)
    p.add_argument("--gif", type=Path, help="Also write a small GIF preview")
    p = sub.add_parser("bench", help="Benchmark detector backends on this machine")
    p.add_argument("model", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--no-int8", action="store_true")
    p = sub.add_parser("live", help="Real-time loop on a camera index or a paced video file")
    p.add_argument("plan", type=Path)
    p.add_argument("--source", required=True, help="Camera index (e.g. 0) or a video file")
    p.add_argument("--config", type=Path)
    p.add_argument("--seconds", type=float, help="Stop after this much capture time")
    args = parser.parse_args()
    try:
        if args.command == "live":
            from .config import load
            from .live import live

            print(
                json.dumps(live(args.plan, args.source, load(args.config), args.seconds), indent=2)
            )
            return
        if args.command == "demo":
            from .demo import demo

            demo(args.out, args.scenario, args.seed, args.config, args.gif)
            return
        if args.command == "bench":
            from .bench import run as bench

            bench(args.model, args.out, not args.no_int8)
            return
        if args.command == "analyse":
            from .config import load
            from .pipeline import analyse

            report, decided = analyse(
                args.plan, args.source, args.out, load(args.config), args.boxes
            )
            show(report)
            for d in decided["decisions"]:
                print(f"{d['state']:<26} {d['unit']:<8} {d['sku']:<6} {d['reason']}")
            return
        if args.command == "evaluate":
            from .evaluate import evaluate

            result = evaluate(
                args.dataset, args.out, tuple(args.methods.split(",")), args.split, args.config
            )
            print((args.out / "REPORT.md").read_text())
            print(f"Wrote {args.out}/summary.json ({result['provenance']})")
            return
        if args.command == "synth":
            from .synth import build_dataset

            manifest = build_dataset(
                args.out,
                {"dev": args.dev_seeds, "test": args.test_seeds},
                args.scenarios,
                layout=args.layout,
            )
            print(f"Rendered {len(manifest['clips'])} SIMULATED clips into {args.out}")
            return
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

            products = json.loads(args.products.read_text()) if args.products else None
            render(args.run, args.source, args.out, products)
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
