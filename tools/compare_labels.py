"""Agreement between two independent label passes of the same clips.

    .venv/bin/python tools/compare_labels.py private/holdout/labels-pass1.json pass2.json

Accepts either layout: {"clips": {clip: {"scans": [[ms, sku]], "events": [[kind, ms, sku, bag]]}}}
or {clip: {"scans": [{"ms", "sku"}], "events": [{"kind", "ms", "sku", "bag"}]}}. Events match
when kind, SKU and box agree and the times are within 3 s; the report lists every unmatched
event and the timing differences of matched ones (pass B minus pass A).
"""

import argparse
import json
import statistics
from pathlib import Path


def load(path):
    data = json.loads(Path(path).read_text())
    clips = data.get("clips", data)
    out = {}
    for clip, item in clips.items():
        if not isinstance(item, dict) or "events" not in item:
            continue
        scans = [s if isinstance(s, list) else [s["ms"], s["sku"]] for s in item["scans"]]
        events = [
            e if isinstance(e, list) else [e["kind"], e["ms"], e["sku"], e["bag"]]
            for e in item["events"]
        ]
        out[clip] = {
            "scans": [("scan", int(ms), sku, "pad") for ms, sku in scans],
            "events": [(k, int(ms), sku, bag) for k, ms, sku, bag in events],
        }
    return out


def match(a, b, window=3000):
    left = list(b)
    pairs, only_a = [], []
    for e in sorted(a, key=lambda e: e[1]):
        same = [o for o in left if o[0] == e[0] and o[2:] == e[2:] and abs(o[1] - e[1]) <= window]
        if same:
            best = min(same, key=lambda o: abs(o[1] - e[1]))
            left.remove(best)
            pairs.append((e, best))
        else:
            only_a.append(e)
    return pairs, only_a, left


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    args = ap.parse_args()
    a, b = load(args.a), load(args.b)
    diffs, total_a, total_b, matched = [], 0, 0, 0
    for clip in sorted(set(a) | set(b)):
        for kind in ("scans", "events"):
            ea, eb = a.get(clip, {}).get(kind, []), b.get(clip, {}).get(kind, [])
            pairs, only_a, only_b = match(ea, eb)
            total_a, total_b, matched = total_a + len(ea), total_b + len(eb), matched + len(pairs)
            diffs += [y[1] - x[1] for x, y in pairs]
            for e in only_a:
                print(f"{clip}: only in A {e}")
            for e in only_b:
                print(f"{clip}: only in B {e}")
            big = [(x, y[1] - x[1]) for x, y in pairs if abs(y[1] - x[1]) > 300]
            for x, d in big:
                print(f"{clip}: {x[0]} {x[2]} {x[3]} at {x[1]} ms differs by {d:+d} ms")
    print(
        f"matched {matched} of A {total_a} / B {total_b}; time difference B-A: "
        f"median {statistics.median(diffs) if diffs else 0:+.0f} ms, "
        f"mean |d| {statistics.fmean(abs(d) for d in diffs) if diffs else 0:.0f} ms, "
        f"max |d| {max((abs(d) for d in diffs), default=0)} ms"
    )


if __name__ == "__main__":
    main()
