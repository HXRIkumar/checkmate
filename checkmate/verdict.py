"""Per-unit packing decisions with evidence. A corrected mistake keeps its original error.

States
  VERIFIED_CORRECT           observed release into the expected bag, still visible there at the end
  CONFIRMED_WRONG_PLACEMENT  observed release into another bag (or an extra unit), not corrected
  WRONG_THEN_CORRECTED       observed wrong release followed by an observed, verified correction
  UNSCANNED_ITEM             a packet settled in a bag with no scan behind it
  SCAN_NOT_ASSOCIATED        a scan that could not be tied to exactly one physical packet
  UNCERTAIN                  evidence insufficient (hidden transfer, lost path, unresolved check)
"""

from collections import defaultdict

STATES = (
    "VERIFIED_CORRECT",
    "CONFIRMED_WRONG_PLACEMENT",
    "WRONG_THEN_CORRECTED",
    "UNSCANNED_ITEM",
    "SCAN_NOT_ASSOCIATED",
    "UNCERTAIN",
)


def verdicts(report, binding):
    """Decisions for every scanned unit plus every unscanned packet the binder reported."""
    events = report["events"]
    final = report["final"]
    reviews = {r["unit"]: r["reason"] for r in final["reviews"]}
    by_unit = defaultdict(list)
    scans = {}
    for e in events:
        if e["kind"] == "scan":
            scans[e["unit"]] = e
        if e.get("unit") in scans or e["kind"] == "scan":
            by_unit[e["unit"]].append(e)
    units = binding["units"]
    log = defaultdict(list)
    for row in binding["log"]:
        if row.get("unit"):
            log[row["unit"]].append(row)
    out = []
    for name, scan in scans.items():
        history = by_unit[name]
        kinds = [e["kind"] for e in history]
        surplus = "extra" in kinds
        wrong = [e for e in history if e["kind"] in ("wrong_bag", "extra")]
        fixed = [e for e in history if e["kind"] in ("corrected", "returned")]
        places = [e for e in history if e["kind"] == "place"]
        observed = final["last_known"].get(name)
        record = {
            "unit": name,
            "sku": scan["sku"],
            "expected": "extra" if surplus else scan["target"],
            "observed": observed,
            "scan_ms": scan["ms"],
            "evidence_ms": [e["ms"] for e in history if e["kind"] != "uncertain"],
            "tracks": sorted({r["track"] for r in log[name] if r.get("track") is not None}),
        }
        if units.get(name, {}).get("bound_ms") is None:
            state = "SCAN_NOT_ASSOCIATED"
            reason = next(
                (r.get("reason") for r in log[name] if r["kind"] == "scan_not_associated"),
                "never bound to a packet",
            )
        elif wrong and fixed and fixed[-1]["ms"] > wrong[-1]["ms"]:
            state = "WRONG_THEN_CORRECTED"
            reason = (
                f"{wrong[0]['kind'].replace('_', ' ')} in {wrong[0]['bag']} at {wrong[0]['ms']} ms, "
                f"verified fix at {fixed[-1]['ms']} ms"
            )
            record["first_error_ms"], record["correction_ms"] = wrong[0]["ms"], fixed[-1]["ms"]
        elif wrong:
            state = "CONFIRMED_WRONG_PLACEMENT"
            reason = f"observed release into {wrong[-1]['bag']} at {wrong[-1]['ms']} ms"
            record["first_error_ms"] = wrong[0]["ms"]
        elif name in reviews:
            state, reason = "UNCERTAIN", reviews[name]
        elif places and observed == scan["target"]:
            state = "VERIFIED_CORRECT"
            reason = f"observed release into {observed} at {places[-1]['ms']} ms"
        else:
            state = "UNCERTAIN"
            reason = "no observed release into a bag"
        record.update(state=state, reason=reason)
        out.append(record)
    for row in binding["log"]:
        if row["kind"] == "unscanned_item":
            out.append(
                {
                    "unit": f"track-{row['track']}",
                    "sku": "?",
                    "expected": "unknown",
                    "observed": row["bag"],
                    "evidence_ms": [row["ms"]],
                    "tracks": [row["track"]],
                    "state": "UNSCANNED_ITEM",
                    "reason": f"packet settled in {row['bag']} without a scan",
                }
            )
    counts = {s: sum(r["state"] == s for r in out) for s in STATES}
    return {"decisions": out, "counts": counts, "final_status": final["status"]}


def truth_states(truth):
    """Expected decision per labelled unit, keyed (sku, target). Hidden events expect UNCERTAIN."""
    seq = defaultdict(list)
    for e in truth["events"]:
        seq[(e["sku"], e["target"])].append(e)
    out = {}
    for (sku, target), history in seq.items():
        places = [e for e in history if e["kind"] == "place"]
        observable = all(e.get("observable", True) for e in history)
        if target == "unknown":
            state = "UNSCANNED_ITEM"
        elif target == "extra":
            last = history[-1]
            state = (
                "WRONG_THEN_CORRECTED" if last["kind"] == "remove" else "CONFIRMED_WRONG_PLACEMENT"
            )
        elif not places:
            state = "UNCERTAIN"
        elif all(p["bag"] == target for p in places):
            state = "VERIFIED_CORRECT"
        else:
            location = None
            for e in history:
                if e["kind"] == "place":
                    location = e["bag"]
                elif e["bag"] == location:
                    location = None
            state = "WRONG_THEN_CORRECTED" if location == target else "CONFIRMED_WRONG_PLACEMENT"
        out[(sku, target)] = {"state": state, "observable": observable}
    return out


def compare(predicted, truth):
    """Pair truth units with decisions by (sku, expected). Returns rows for a confusion matrix."""
    pool = defaultdict(list)
    for d in predicted["decisions"]:
        if d["state"] != "UNSCANNED_ITEM":
            pool[(d["sku"], d["expected"])].append(d)
    unscanned = [d for d in predicted["decisions"] if d["state"] == "UNSCANNED_ITEM"]
    rows = []
    for (sku, target), t in truth_states(truth).items():
        if target == "unknown":
            match = unscanned.pop(0) if unscanned else None
        else:
            match = pool[(sku, target)].pop(0) if pool[(sku, target)] else None
        rows.append(
            {
                "sku": sku,
                "target": target,
                "truth": t["state"],
                "observable": t["observable"],
                "predicted": match["state"] if match else "MISSING",
                "reason": match["reason"] if match else None,
            }
        )
    extras = [d for v in pool.values() for d in v] + unscanned
    for d in extras:
        rows.append(
            {
                "sku": d["sku"],
                "target": d["expected"],
                "truth": "NONE",
                "observable": True,
                "predicted": d["state"],
                "reason": d["reason"],
            }
        )
    return rows
