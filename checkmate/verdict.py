"""Per-unit packing decisions with evidence. A corrected mistake keeps its original error.

States
  VERIFIED_CORRECT           observed release into the expected bag, still there at the end
  CONFIRMED_WRONG_PLACEMENT  observed release into another bag (or an extra unit) that is not
                             resolved at the end
  WRONG_THEN_CORRECTED       observed wrong release, then an observed, verified correction, and
                             the unit ends where it belongs
  UNSCANNED_ITEM             a packet settled in a bag with no scan behind it
  SCAN_NOT_ASSOCIATED        a scan that could not be tied to exactly one physical packet
  UNCERTAIN                  evidence insufficient (hidden transfer, lost path, unresolved check)
"""

from collections import Counter, defaultdict

STATES = (
    "VERIFIED_CORRECT",
    "CONFIRMED_WRONG_PLACEMENT",
    "WRONG_THEN_CORRECTED",
    "UNSCANNED_ITEM",
    "SCAN_NOT_ASSOCIATED",
    "UNCERTAIN",
)
DECISIVE = (
    "VERIFIED_CORRECT",
    "CONFIRMED_WRONG_PLACEMENT",
    "WRONG_THEN_CORRECTED",
    "UNSCANNED_ITEM",
    "SCAN_NOT_ASSOCIATED",
)


def _surplus_units(scans, orders):
    """Units scanned beyond their order's quantity, decided at scan time like the ledger does."""
    if not orders:
        return set()
    seen, surplus = Counter(), set()
    for scan in scans:
        key = (scan["sku"], scan["target"])
        if seen[key] >= list(orders[scan["target"]]).count(scan["sku"]):
            surplus.add(scan["unit"])
        seen[key] += 1
    return surplus


def verdicts(report, binding, orders=None):
    """Decisions for every scanned unit plus every unscanned packet the binder reported."""
    events = report["events"]
    final = report["final"]
    reviews = {r["unit"]: r["reason"] for r in final["reviews"]}
    by_unit = defaultdict(list)
    scans = {}
    for e in events:
        if e["kind"] == "scan":
            scans[e["unit"]] = e
        if e.get("unit") in scans:
            by_unit[e["unit"]].append(e)
    surplus_units = _surplus_units(scans.values(), orders)
    units = binding["units"]
    log = defaultdict(list)
    for row in binding["log"]:
        if row.get("unit"):
            log[row["unit"]].append(row)
    out = []
    for name, scan in scans.items():
        history = by_unit[name]
        surplus = name in surplus_units or any(e["kind"] == "extra" for e in history)
        wrong = [e for e in history if e["kind"] in ("wrong_bag", "extra")]
        fixed = [e for e in history if e["kind"] in ("corrected", "returned")]
        places = [e for e in history if e["kind"] == "place"]
        observed = final["last_known"].get(name)
        belongs = None if surplus else scan["target"]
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
        elif wrong:
            record["first_error_ms"] = wrong[0]["ms"]
            settled = observed == belongs and name not in reviews
            if fixed and fixed[-1]["ms"] > wrong[-1]["ms"] and settled:
                state = "WRONG_THEN_CORRECTED"
                reason = (
                    f"{wrong[0]['kind'].replace('_', ' ')} in {wrong[0]['bag']} at "
                    f"{wrong[0]['ms']} ms, verified fix at {fixed[-1]['ms']} ms"
                )
                record["correction_ms"] = fixed[-1]["ms"]
            elif fixed and fixed[-1]["ms"] > wrong[-1]["ms"] and name in reviews:
                state = "UNCERTAIN"
                reason = (
                    f"fixed at {fixed[-1]['ms']} ms, final location unconfirmed: {reviews[name]}"
                )
            else:
                state = "CONFIRMED_WRONG_PLACEMENT"
                reason = f"observed release into {wrong[-1]['bag']} at {wrong[-1]['ms']} ms"
                if fixed:
                    reason += f"; after the fix it ended in {observed or 'no bag'}"
        elif name in reviews:
            state, reason = "UNCERTAIN", reviews[name]
        elif places and observed == belongs:
            state = "VERIFIED_CORRECT"
            reason = f"observed release into {observed} at {places[-1]['ms']} ms"
        else:
            state = "UNCERTAIN"
            reason = "no observed release into a bag"
        carries = [e["ms"] for e in history if e["kind"] == "carry"]
        if carries:
            # Observed release, but part of the path was inside the carrying hand.
            record["inferred_carry_ms"] = carries
            if state in DECISIVE:
                reason += " (path partly inferred from the carrying hand)"
        recognised = [e["ms"] for e in history if e["kind"] == "identified"]
        recognised += [e["ms"] for e in history if e.get("reason", "").startswith("recognised in")]
        if recognised:
            record["identity_confirmed_ms"] = sorted(recognised)
            if state in DECISIVE:
                reason += " (identity confirmed by product recognition)"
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
                    "reason": f"packet settled in {row['bag']} without a scan"
                    + (f" (looks like {row['looks_like']})" if row.get("looks_like") else ""),
                }
            )
    counts = {s: sum(r["state"] == s for r in out) for s in STATES}
    return {"decisions": out, "counts": counts, "final_status": final["status"]}


def _truth_state(target, history):
    places = [e for e in history if e["kind"] == "place"]
    location = None
    for e in history:
        if e["kind"] == "place":
            location = e["bag"]
        elif e["bag"] == location:
            location = None
    if target == "unknown":
        return "UNSCANNED_ITEM", location
    if target == "extra":
        return (
            "WRONG_THEN_CORRECTED" if location is None else "CONFIRMED_WRONG_PLACEMENT"
        ), location
    if not places:
        return "NOT_PLACED", location
    if all(p["bag"] == target for p in places):
        return ("VERIFIED_CORRECT" if location == target else "NOT_PLACED"), location
    return ("WRONG_THEN_CORRECTED" if location == target else "CONFIRMED_WRONG_PLACEMENT"), location


def truth_states(truth, scans=None):
    """Expected decision per labelled unit.

    Keyed by unit id when the labels carry one (two units of one SKU stay separate), otherwise by
    (sku, target). A unit with any release labelled observable=false expects UNCERTAIN. With the
    clip's scan feed given, a known product that was put in a bag but never scanned expects
    UNSCANNED_ITEM: physically it may be in its own bag, but it was never billed.
    """
    keyed = all("unit" in e for e in truth["events"])
    scanned = (
        None if scans is None else {s["unit"] if keyed else (s["sku"], s["target"]) for s in scans}
    )
    seq = defaultdict(list)
    for e in truth["events"]:
        seq[e["unit"] if keyed else (e["sku"], e["target"])].append(e)
    out = {}
    for key, history in seq.items():
        target = history[0]["target"]
        state, location = _truth_state(target, history)
        if (
            scanned is not None
            and key not in scanned
            and any(e["kind"] == "place" for e in history)
        ):
            state = "UNSCANNED_ITEM"
        out[key] = {
            "sku": history[0]["sku"],
            "target": target,
            "state": state,
            "final": location,
            "observable": all(e.get("observable", True) for e in history),
        }
    return out


def compare(predicted, truth, scans=None):
    """Pair labelled units with decisions. Returns rows for a confusion matrix.

    Pairs by unit id when the labels carry ids (simulated data, where unit ids equal scan ids),
    else by (sku, expected order). Unscanned packets pair in order of appearance. Decisions with
    no labelled unit become rows with truth "NONE".
    """
    states = truth_states(truth, scans)
    keyed = all("unit" in e for e in truth["events"])
    unscanned = [d for d in predicted["decisions"] if d["state"] == "UNSCANNED_ITEM"]

    def take(bag):
        """The next unscanned decision, preferring one raised in the labelled bag."""
        same = [d for d in unscanned if d.get("observed") == bag]
        choice = (same or unscanned or [None])[0]
        if choice is not None:
            unscanned.remove(choice)
        return choice

    pool = defaultdict(list)
    for d in predicted["decisions"]:
        if d["state"] != "UNSCANNED_ITEM":
            pool[d["unit"] if keyed else (d["sku"], d["expected"])].append(d)
    rows = []
    for key, t in states.items():
        if t["state"] == "UNSCANNED_ITEM":
            match = take(t["final"])
        else:
            match = pool[key].pop(0) if pool[key] else None
        rows.append(
            {
                "unit": key if keyed else None,
                "sku": t["sku"],
                "target": t["target"],
                "truth": t["state"],
                "observable": t["observable"],
                "predicted": match["state"] if match else "MISSING",
                "reason": match["reason"] if match else None,
            }
        )
    for d in [d for v in pool.values() for d in v] + unscanned:
        rows.append(
            {
                "unit": d["unit"],
                "sku": d["sku"],
                "target": d["expected"],
                "truth": "NONE",
                "observable": True,
                "predicted": d["state"],
                "reason": d["reason"],
            }
        )
    return rows


def correct(row):
    """A decision is correct if it matches an observable label, or abstains on a hidden one."""
    if not row["observable"]:
        return row["predicted"] == "UNCERTAIN"
    return row["predicted"] == row["truth"]


def final_packing_correct(truth, orders, scans=None):
    """Did the packing end correct? Every order item in its bag, nothing extra in the bags, and
    (with the scan feed given) nothing in a bag that was never scanned."""
    states = truth_states(truth, scans)
    if any(t["state"] == "UNSCANNED_ITEM" and t["final"] is not None for t in states.values()):
        return False
    inside = defaultdict(Counter)
    for t in states.values():
        if t["final"] is not None:
            inside[t["final"]][t["sku"]] += 1
    want = {bag: Counter(skus) for bag, skus in orders.items()}
    # Order items never handled in the labels are missing from their bag.
    return all(inside[bag] == want[bag] for bag in want)
