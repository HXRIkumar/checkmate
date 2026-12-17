"""Score saved causal predictions against separate chronological labels."""

import gzip
import json
import math
import statistics
from bisect import bisect_left
from collections import defaultdict

from .ledger import BAGS, label
from .run import audit, digest

WINDOW_MS = 2000


def ratio(hits, total):
    return hits / total if total else None


def _validate(truth, report):
    for key in ("clip", "session", "source_sha256"):
        if truth[key] != report[key]:
            raise ValueError(f"wrong label file: {key} mismatch")
    allowed = ("simulated",) if report["split"] == "fixture" else ("independent", "provisional")
    if truth["label_source"] not in allowed:
        raise ValueError("incompatible label provenance")
    clean = truth["clean_orders"]
    if not set(clean) <= set(BAGS) or len(clean) != len(set(clean)):
        raise ValueError("clean orders must be unique bag names")
    previous = 0
    for e in truth["events"]:
        label(e["sku"])
        if (
            e["kind"] not in ("place", "remove")
            or e["bag"] not in BAGS
            or e["target"] not in (*BAGS, "extra", "unknown")
        ):
            raise ValueError("invalid action or bag")
        if type(e["ms"]) is not int or not previous <= e["ms"] <= report["final"]["ms"]:
            raise ValueError("truth timestamps out of order or outside recording")
        if (
            e["kind"] == "place"
            and e["bag"] != e["target"]
            and (e["bag"] in clean or e["target"] in clean)
        ):
            raise ValueError("an order involved in an error cannot be clean")
        previous = e["ms"]


def _until_reversal(event, later, end):
    for other in later:
        same = (other["sku"], other["bag"]) == (event["sku"], event["bag"])
        if same and other["kind"] != event["kind"]:
            return other["ms"] - 1
    return end


def _deadline(event, later, end):
    # A prediction made after reversal of the action cannot rescue a miss.
    return min(_until_reversal(event, later, end), event["ms"] + WINDOW_MS)


def _inside(times, start, end):
    i = bisect_left(times, start)
    return i < len(times) and times[i] <= end


def _match(truth, predicted, end, wrong_only=False):
    available = set(range(len(predicted)))
    pairs = []
    missed = []
    for i, e in enumerate(truth):
        if wrong_only and not (
            e["kind"] == "place" and e["target"] in BAGS and e["target"] != e["bag"]
        ):
            continue
        until = _deadline(e, truth[i + 1 :], end)
        for j in sorted(available):
            p = predicted[j]
            if not e["ms"] <= p["ms"] <= until:
                continue
            if e["sku"] != p["sku"] or e["bag"] != p["bag"]:
                continue
            key = "target" if wrong_only else "kind"
            if e[key] != p[key]:
                continue
            available.remove(j)
            pairs.append((e, p))
            break
        else:
            missed.append(e)
    return pairs, missed, [predicted[j] for j in sorted(available)]


def summarize(
    delays,
    misses,
    false_warnings,
    matched,
    missing,
    spurious,
    clean_count,
    false_clean,
    affected,
    abstained,
    releases,
):
    total = len(delays) + misses
    f1 = ratio(2 * matched, 2 * matched + missing + spurious)
    return {
        "wrong_bag": {
            "detected": len(delays),
            "actual": total,
            "recall": ratio(len(delays), total),
            "unmatched_alerts": false_warnings,
        },
        "release_to_alert_ms": {
            "values": delays,
            "median": statistics.median(delays) if delays else None,
            "p95": sorted(delays)[math.ceil(0.95 * len(delays)) - 1] if delays else None,
        },
        "interactions": {"matched": matched, "missed": missing, "spurious": spurious, "f1": f1},
        "clean_orders": {
            "count": clean_count,
            "false_alerts": false_clean,
            "false_alerts_per_order": ratio(false_clean, clean_count),
            "orders_with_alert": affected,
            "affected_fraction": ratio(affected, clean_count),
        },
        "abstentions": {
            "count": abstained,
            "releases": releases,
            "fraction": ratio(abstained, releases),
        },
    }


def score(out, truth_path):
    report = audit(out)
    truth = json.loads(truth_path.read_text())
    _validate(truth, report)
    events = report["events"]
    end = report["final"]["ms"]
    labels = truth["events"]
    interactions = [e for e in events if e["kind"] in ("place", "remove")]
    wrong = [e for e in events if e["kind"] == "wrong_bag"]
    alerts, misses, false = _match(labels, wrong, end, wrong_only=True)
    pairs, missed, spurious = _match(labels, interactions, end)
    clean = truth["clean_orders"]
    false_clean = [p for p in events if p["kind"] in ("wrong_bag", "extra") and p["bag"] in clean]
    releases = [e for e in labels if e["kind"] == "place"]
    # A request concerning another SKU must not turn a silent miss into an abstention.
    check_times = defaultdict(list)
    verified = []
    by_unit = {e["unit"]: e["sku"] for e in events if e["kind"] == "scan"}
    reviewing = False
    episodes = 0
    review_frames = 0
    with gzip.open(out / "trace.jsonl.gz", "rt") as f:
        for row in map(json.loads, f):
            ms = row["ms"]
            state = row["state"]
            if state["status"] == "verified":
                verified.append(ms)
            if state["reviews"]:
                review_frames += 1
                episodes += int(not reviewing)
                for review in state["reviews"]:
                    token = review["unit"]
                    key = ("item", by_unit[token]) if token in by_unit else ("scene", token)
                    check_times[key].append(ms)
            reviewing = bool(state["reviews"])
    abstentions = []
    verified_errors = []
    missed_ids = {id(event) for event in missed}
    for i, event in enumerate(labels):
        if event["kind"] != "place":
            continue
        start = event["ms"]
        later = labels[i + 1 :]
        if id(event) in missed_ids:
            deadline = _deadline(event, later, end)
            keys = [("item", event["sku"]), ("scene", "camera"), ("scene", "scene-" + event["bag"])]
            if event["target"] == "unknown":
                keys.append(("item", "?"))
            if any(_inside(check_times[k], start, deadline) for k in keys):
                abstentions.append(event)
        if (
            event["target"] in BAGS
            and event["bag"] != event["target"]
            and _inside(verified, start, _until_reversal(event, later, end))
        ):
            verified_errors.append(event)
    result = summarize(
        [p["ms"] - e["ms"] for e, p in alerts],
        len(misses),
        len(false),
        len(pairs),
        len(missed),
        len(spurious),
        len(clean),
        len(false_clean),
        len({p["bag"] for p in false_clean}),
        len(abstentions),
        len(releases),
    )
    result.update(
        {
            key: report[key]
            for key in (
                "session",
                "clip",
                "split",
                "source_sha256",
                "order_source",
                "scan_source",
                "input_kind",
                "tracker",
                "code_sha256",
                "peak_process_mib",
                "processing_fps",
            )
        }
    )
    result.update(
        {
            "max_width": report.get("max_width"),
            "review_episodes": episodes,
            "truth_sha256": digest(truth_path),
            "label_source": truth["label_source"],
            "window_ms": WINDOW_MS,
            "scan_only": {**report["scan_only"], "specific_wrong_bag_alerts": 0},
            "missed_wrong_bag": misses,
            "unmatched_wrong_bag_alerts": false,
            "missed_interactions": missed,
            "spurious_interactions": spurious,
            "reviewed_misses": abstentions,
            "review_frames": review_frames,
            "wrong_while_verified": {"count": len(verified_errors), "events": verified_errors},
            "frames": report["frames"],
        }
    )
    return result


def aggregate(records, development=()):
    """Pool event counts, never percentages or multiple versions of the same take."""
    if not records:
        raise ValueError("no runs supplied")
    keys = (
        "tracker",
        "code_sha256",
        "input_kind",
        "split",
        "label_source",
        "scan_source",
        "order_source",
        "window_ms",
        "max_width",
    )
    match = {key: records[0][key] for key in keys}
    hashes = set()
    clips = set()
    sessions = set()
    for r in records:
        if any(r[k] != v for k, v in match.items()):
            raise ValueError("separate analyses by tracker, configuration, split and source")
        clip = (r["session"], r["clip"])
        if r["source_sha256"] in hashes or clip in clips:
            raise ValueError("duplicate recording")
        hashes.add(r["source_sha256"])
        clips.add(clip)
        sessions.add(r["session"])
    for dev in development:
        if dev["split"] != "dev" or match["split"] != "holdout":
            raise ValueError("development runs are a reference for holdout scoring only")
        if dev["source_sha256"] in hashes or dev["session"] in sessions:
            raise ValueError("recording or session spans development and holdout")

    def total(section, metric):
        return sum(r[section][metric] for r in records)

    delays = [d for r in records for d in r["release_to_alert_ms"]["values"]]
    metrics = summarize(
        delays,
        total("wrong_bag", "actual") - len(delays),
        total("wrong_bag", "unmatched_alerts"),
        total("interactions", "matched"),
        total("interactions", "missed"),
        total("interactions", "spurious"),
        total("clean_orders", "count"),
        total("clean_orders", "false_alerts"),
        total("clean_orders", "orders_with_alert"),
        total("abstentions", "count"),
        total("abstentions", "releases"),
    )
    return {
        **match,
        **metrics,
        "clips": len(records),
        "wrong_while_verified": total("wrong_while_verified", "count"),
        "sessions": sorted(sessions),
        "development_runs_checked": len(development),
        "peak_process_mib": max(r["peak_process_mib"] for r in records),
        "scan_only_matching_clips": sum(r["scan_only"]["matches"] for r in records),
        "wrong_placements_despite_matching_scans": sum(
            r["wrong_bag"]["actual"] for r in records if r["scan_only"]["matches"]
        ),
        "review_episodes": sum(r["review_episodes"] for r in records),
        "review_frames": sum(r["review_frames"] for r in records),
        "frames": sum(r["frames"] for r in records),
    }
