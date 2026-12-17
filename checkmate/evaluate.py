"""One-command evaluation of every method on identical clips, labels and rules.

    python -m checkmate evaluate data/sim-v1 --split test --out private/results/eval-xyz

Levels, reported separately (a strong detector does not imply correct packing verification):
  A detection    per-frame precision/recall at IoU 0.5        (needs boxes.jsonl.gz)
  B tracking     MOTA, IDF1, identity switches               (needs boxes.jsonl.gz)
  C association  scans bound to the right physical packet    (needs boxes.jsonl.gz)
  D decisions    per-unit state confusion matrix, wrong-placement recall and precision,
                 correction recognition, abstention, clean-order false alerts
  E timing       per-stage latency and throughput of the offline replay
Every proportion carries its count and a Wilson 95% interval. Simulated and recorded clips are
never pooled.
"""

import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from .config import load
from .metrics import score
from .verdict import STATES, compare, verdicts

PRED_STATES = (*STATES, "MISSING")
TRUTH_STATES = (
    "VERIFIED_CORRECT",
    "CONFIRMED_WRONG_PLACEMENT",
    "WRONG_THEN_CORRECTED",
    "UNSCANNED_ITEM",
    "NONE",
)
METHODS = ("scan-only", "spatial", "appearance", "learned", "oracle")


def wilson(k, n, z=1.96):
    if not n:
        return {"k": k, "n": n, "rate": None, "ci95": None}
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return {
        "k": k,
        "n": n,
        "rate": round(p, 4),
        "ci95": [round(max(0, centre - half), 4), round(min(1, centre + half), 4)],
    }


def clips(dataset, split=None):
    root = Path(dataset)
    manifest = (
        json.loads((root / "manifest.json").read_text())
        if (root / "manifest.json").is_file()
        else {}
    )
    splits = {c["clip"]: c.get("split") for c in manifest.get("clips", [])}
    found = []
    for folder in sorted(p for p in root.iterdir() if (p / "plan.json").is_file()):
        source = next(
            (
                p
                for p in sorted(folder.glob("clip.*"))
                if p.suffix.lower() in (".mp4", ".mov", ".m4v", ".avi", ".mkv")
            ),
            None,
        )
        if source is None or not (folder / "truth.json").is_file():
            continue
        plan = json.loads((folder / "plan.json").read_text())
        clip_split = splits.get(plan["clip"], plan["split"])
        if split and clip_split != split:
            continue
        boxes = folder / "boxes.jsonl.gz"
        found.append(
            {
                "name": folder.name,
                "dir": folder,
                "source": source,
                "boxes": boxes if boxes.is_file() else None,
                "split": clip_split,
                "provenance": "SIMULATED" if plan["split"] == "fixture" else "RECORDED",
            }
        )
    if not found:
        raise ValueError(f"no clips with plan.json, truth.json and a video under {root}")
    return found


def _gt(boxes, min_vis=0.35):
    out = {}
    with gzip.open(boxes, "rt") as f:
        for row in map(json.loads, f):
            out[row["ms"]] = row["objects"]
    return out


def _iou(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(axis=2)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])  # noqa: E731
    union = area(a)[:, None] + area(b)[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def _inside(box, region):
    """Fraction of a box's area that lies inside a region."""
    x, y, r, b = box
    u, v, s, t = region
    inter = max(0, min(r, s) - max(x, u)) * max(0, min(b, t) - max(y, v))
    return inter / max(1e-9, (r - x) * (b - y))


def perception_metrics(run, boxes, min_vis=0.35, iou=0.5, det_conf=0.5):
    """Detection P/R per class (boxes >= det_conf) and CLEAR-MOT / IDF1 for packages."""
    gt = _gt(boxes)
    det = Counter()
    mot = Counter()
    pair_hits = Counter()
    gt_count, pred_count = Counter(), Counter()
    last = {}
    with gzip.open(run / "tracks.jsonl.gz", "rt") as f:
        for row in map(json.loads, f):
            objects = gt.get(row["ms"], [])
            for cls in (0, 1):
                g = [o["box"] for o in objects if o["cls"] == cls and (cls or o["vis"] >= min_vis)]
                ignore = [
                    o["box"] for o in objects if o["cls"] == cls and cls == 0 and o["vis"] < min_vis
                ]
                p = [d[:4] for d in row["dets"] if d[5] == cls and d[4] >= det_conf]
                if ignore and p:  # boxes on heavily occluded packets are neither TP nor FP
                    keep = _iou(p, ignore).max(axis=1) < iou
                    p = [b for b, k in zip(p, keep, strict=True) if k]
                regions = [o["box"] for o in objects if o["cls"] < 0]
                if regions and p:  # "don't care" regions (e.g. a burned-in disclosure overlay)
                    p = [b for b in p if max(_inside(b, r) for r in regions) < 0.5]
                tp = 0
                if g and p:
                    m = _iou(g, p)
                    r, c = linear_sum_assignment(-m)
                    tp = int((m[r, c] >= iou).sum())
                det[(cls, "tp")] += tp
                det[(cls, "fp")] += len(p) - tp
                det[(cls, "fn")] += len(g) - tp
            g = [(o["uid"], o["box"]) for o in objects if o["cls"] == 0 and o["vis"] >= min_vis]
            p = [(t[0], t[1:5]) for t in row["tracks"] if t[5] == 0 and t[6]]
            regions = [o["box"] for o in objects if o["cls"] < 0]
            if regions:
                p = [(i, b) for i, b in p if max(_inside(b, r) for r in regions) < 0.5]
            mot["gt"] += len(g)
            matched = {}
            if g and p:
                m = _iou([b for _, b in g], [b for _, b in p])
                r, c = linear_sum_assignment(-m)
                for i, j in zip(r, c, strict=True):
                    if m[i, j] >= iou:
                        matched[g[i][0]] = p[j][0]
                for i, (gid, _) in enumerate(g):
                    for j, (pid, _) in enumerate(p):
                        if m[i, j] >= iou:
                            pair_hits[(gid, pid)] += 1
            for gid, pid in matched.items():
                if gid in last and last[gid] != pid:
                    mot["idsw"] += 1
                last[gid] = pid
            mot["tp"] += len(matched)
            mot["fn"] += len(g) - len(matched)
            mot["fp"] += len(p) - len(matched)
            for gid, _ in g:
                gt_count[gid] += 1
            for pid, _ in p:
                pred_count[pid] += 1
    gids, pids = sorted(gt_count), sorted(pred_count)
    idtp = 0
    if gids and pids:
        hits = np.array([[pair_hits[(a, b)] for b in pids] for a in gids], float)
        r, c = linear_sum_assignment(-hits)
        idtp = int(hits[r, c].sum())
    n_gt, n_pred = sum(gt_count.values()), sum(pred_count.values())
    detection = {}
    for cls, name in ((0, "package"), (1, "hand")):
        tp, fp, fn = det[(cls, "tp")], det[(cls, "fp")], det[(cls, "fn")]
        detection[name] = {"tp": tp, "fp": fp, "fn": fn}
    return {
        "detection": detection,
        "tracking": {
            "gt": mot["gt"],
            "tp": mot["tp"],
            "fp": mot["fp"],
            "fn": mot["fn"],
            "idsw": mot["idsw"],
            "idtp": idtp,
            "gt_dets": n_gt,
            "pred_dets": n_pred,
            "gt_ids": len(gids),
            "pred_ids": len(pids),
        },
    }


def association_metrics(run, boxes, iou=0.5):
    """Did each scan bind to the packet that was actually scanned? (synthetic: uid == unit)."""
    gt = _gt(boxes)
    binding = json.loads((run / "binding.json").read_text())
    out = Counter()
    for name, info in binding["units"].items():
        if info["bound_ms"] is None:
            out["not_associated"] += 1
            continue
        bind = next(r for r in binding["log"] if r["kind"] == "bind" and r["unit"] == name)
        objects = [o for o in gt.get(bind["ms"], []) if o["cls"] == 0]
        best = max(objects, key=lambda o: _iou(o["box"], bind["box"])[0, 0], default=None)
        ok = (
            best is not None and _iou(best["box"], bind["box"])[0, 0] >= iou and best["uid"] == name
        )
        out["correct" if ok else "wrong"] += 1
    repairs = sum(r["kind"] == "identity_repaired" for r in binding["log"])
    return {**out, "scans": len(binding["units"]), "identity_repairs": repairs}


def _scan_only(clip):
    plan = json.loads((clip["dir"] / "plan.json").read_text())
    decisions = [
        {
            "unit": s["unit"],
            "sku": s["sku"],
            "expected": s["target"],
            "state": "VERIFIED_CORRECT",
            "reason": "scan totals only; destination unseen",
        }
        for s in plan["scans"]
    ]
    return {"decisions": decisions}


def run_method(method, clip, out, cfg):
    """Run one method on one clip into a fresh folder. Returns (report_dir or None, decisions)."""
    from . import pipeline, run

    folder = out / "runs" / method / clip["name"]
    if method == "scan-only":
        return None, _scan_only(clip)
    if (folder / "report.json").is_file() and (folder / "verdicts.json").is_file():
        return folder, json.loads((folder / "verdicts.json").read_text())
    if method in ("spatial", "appearance"):
        report = run.video(
            clip["dir"] / "plan.json", clip["source"], folder, method, cfg.video.max_width
        )
        units = {e["unit"]: {"bound_ms": e["ms"]} for e in report["events"] if e["kind"] == "scan"}
        result = verdicts(report, {"units": units, "log": []})
        (folder / "verdicts.json").write_text(json.dumps(result, indent=2))
        return folder, result
    kind = "oracle" if method == "oracle" else "onnx"
    _, result = pipeline.analyse(
        clip["dir"] / "plan.json",
        clip["source"],
        folder,
        cfg.replace(detector={"kind": kind}),
        clip["boxes"],
    )
    return folder, result


def evaluate(
    dataset, out, methods=("scan-only", "spatial", "appearance", "learned"), split=None, config=None
):
    cfg = load(config)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    items = clips(dataset, split)
    provenance = {c["provenance"] for c in items}
    if len(provenance) > 1:
        raise ValueError("simulated and recorded clips must be evaluated separately")
    provenance = provenance.pop()
    per_clip, summary, failures = [], {}, []
    for method in methods:
        if method == "oracle" and provenance != "SIMULATED":
            continue
        pooled = defaultdict(Counter)
        confusion = Counter()
        delays, fps, frames, seconds = [], [], 0, 0.0
        stage = defaultdict(list)
        for clip in items:
            truth = json.loads((clip["dir"] / "truth.json").read_text())
            folder, decided = run_method(method, clip, out, cfg)
            rows = compare(decided, truth)
            for r in rows:
                confusion[(r["truth"], r["predicted"])] += 1
                ok = r["truth"] == r["predicted"] or (
                    not r["observable"] and r["predicted"] == "UNCERTAIN"
                )
                if not ok:
                    failures.append({"method": method, "clip": clip["name"], **r})
            record = {"method": method, "clip": clip["name"], "split": clip["split"]}
            if folder is not None:
                s = score(folder, clip["dir"] / "truth.json")
                report = json.loads((folder / "report.json").read_text())
                for key in ("detected", "actual", "unmatched_alerts"):
                    pooled["wrong"][key] += s["wrong_bag"][key]
                pooled["clean"]["count"] += s["clean_orders"]["count"]
                pooled["clean"]["false_alerts"] += s["clean_orders"]["false_alerts"]
                pooled["clean"]["orders_with_alert"] += s["clean_orders"]["orders_with_alert"]
                pooled["inter"]["matched"] += s["interactions"]["matched"]
                pooled["inter"]["missed"] += s["interactions"]["missed"]
                pooled["inter"]["spurious"] += s["interactions"]["spurious"]
                pooled["verified_err"]["n"] += s["wrong_while_verified"]["count"]
                delays += s["release_to_alert_ms"]["values"]
                frames += report["frames"]
                seconds += report["processing_seconds"]
                fps.append(report["processing_fps"])
                for name, st in report.get("stage_ms", {}).items():
                    if isinstance(st, dict) and st.get("n"):
                        stage[name].append(st)
                record.update(
                    wrong_recall=s["wrong_bag"]["recall"],
                    f1=s["interactions"]["f1"],
                    fps=report["processing_fps"],
                )
                if clip["boxes"] and method in ("learned", "oracle"):
                    pm = perception_metrics(folder, clip["boxes"])
                    for level in ("detection", "tracking"):
                        for k, v in pm[level].items():
                            if isinstance(v, dict):
                                for kk, vv in v.items():
                                    pooled[f"{level}:{k}"][kk] += vv
                            else:
                                pooled[level][k] += v
                    am = association_metrics(folder, clip["boxes"])
                    for k, v in am.items():
                        pooled["assoc"][k] += v
            per_clip.append(record)
        summary[method] = _summarize(method, confusion, pooled, delays, stage, frames, seconds)
    result = {
        "provenance": provenance,
        "dataset": str(dataset),
        "split": split,
        "clips": len(items),
        "config_digest": cfg.digest,
        "methods": summary,
    }
    (out / "summary.json").write_text(json.dumps(result, indent=2))
    (out / "failures.json").write_text(json.dumps(failures, indent=2))
    with (out / "per_clip.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=sorted({k for r in per_clip for k in r}))
        writer.writeheader()
        writer.writerows(per_clip)
    _plots(summary, out, provenance)
    (out / "REPORT.md").write_text(report_markdown(result, failures))
    return result


def _summarize(method, confusion, pooled, delays, stage, frames, seconds):
    truth_rows = [t for t in TRUTH_STATES if any(confusion[(t, p)] for p in PRED_STATES)]
    observable = {t: sum(confusion[(t, p)] for p in PRED_STATES) for t in truth_rows}
    decided_ok = sum(confusion[(t, t)] for t in truth_rows if t != "NONE")
    total = sum(v for t, v in observable.items() if t != "NONE")
    wrong_truth = ("CONFIRMED_WRONG_PLACEMENT", "WRONG_THEN_CORRECTED")
    wrong_decisions = sum(
        confusion[(t, p)]
        for t in TRUTH_STATES
        for p in ("VERIFIED_CORRECT", "CONFIRMED_WRONG_PLACEMENT", "WRONG_THEN_CORRECTED")
        if p != t
    )
    abstain = sum(confusion[(t, "UNCERTAIN")] for t in TRUTH_STATES)
    w = pooled["wrong"]
    alerts = w["detected"] + w["unmatched_alerts"]
    out = {
        "confusion": {
            f"{t}|{p}": confusion[(t, p)]
            for t in TRUTH_STATES
            for p in PRED_STATES
            if confusion[(t, p)]
        },
        "decision_accuracy": wilson(decided_ok, total),
        "decided_wrongly": wilson(wrong_decisions, sum(observable.values())),
        "abstention": wilson(abstain, sum(observable.values())),
        "correction_recognition": wilson(
            confusion[("WRONG_THEN_CORRECTED", "WRONG_THEN_CORRECTED")],
            observable.get("WRONG_THEN_CORRECTED", 0),
        ),
        "wrong_unit_flagged": wilson(
            sum(confusion[(t, p)] for t in wrong_truth for p in wrong_truth),
            sum(observable.get(t, 0) for t in wrong_truth),
        ),
    }
    if method == "scan-only":
        return out
    out["wrong_placement_recall"] = wilson(w["detected"], w["actual"])
    out["wrong_placement_precision"] = wilson(w["detected"], alerts)
    c = pooled["clean"]
    out["clean_orders_with_false_alert"] = wilson(c["orders_with_alert"], c["count"])
    out["false_alerts_per_clean_order"] = (
        round(c["false_alerts"] / c["count"], 4) if c["count"] else None
    )
    i = pooled["inter"]
    out["interaction_f1"] = round(
        2 * i["matched"] / max(1, 2 * i["matched"] + i["missed"] + i["spurious"]), 4
    )
    out["verified_while_wrong"] = pooled["verified_err"]["n"]
    out["alert_latency_ms"] = {
        "n": len(delays),
        "median": float(np.median(delays)) if delays else None,
        "p95": float(np.percentile(delays, 95)) if delays else None,
        "basis": "video clock, labelled release to emitted alert (includes 400 ms dwell)",
    }
    out["throughput"] = {
        "frames": frames,
        "seconds": round(seconds, 2),
        "fps": round(frames / seconds, 2) if seconds else None,
        "basis": "offline replay incl. decode, inference, tracking, ledger, trace",
    }
    out["stage_ms"] = {
        name: {
            "mean": round(sum(s["mean"] * s["n"] for s in v) / sum(s["n"] for s in v), 3),
            "p95_worst_clip": max(s["p95"] for s in v),
        }
        for name, v in stage.items()
    }
    if "tracking" in pooled:
        t = pooled["tracking"]
        out["tracking"] = {
            "MOTA": round(1 - (t["fn"] + t["fp"] + t["idsw"]) / max(1, t["gt"]), 4),
            "IDF1": round(2 * t["idtp"] / max(1, t["gt_dets"] + t["pred_dets"]), 4),
            "id_switches": t["idsw"],
            "gt_boxes": t["gt"],
        }
        out["detection"] = {}
        for name in ("package", "hand"):
            d = pooled[f"detection:{name}"]
            out["detection"][name] = {
                "precision": wilson(d["tp"], d["tp"] + d["fp"]),
                "recall": wilson(d["tp"], d["tp"] + d["fn"]),
            }
        a = pooled["assoc"]
        out["scan_association"] = {
            "correct": wilson(a["correct"], a["scans"]),
            "wrong": a["wrong"],
            "not_associated": a["not_associated"],
            "identity_repairs": a["identity_repairs"],
        }
    return out


def _plots(summary, out, provenance):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    for method, s in summary.items():
        rows = [t for t in TRUTH_STATES if any(k.startswith(t + "|") for k in s["confusion"])]
        cols = [p for p in PRED_STATES if any(k.endswith("|" + p) for k in s["confusion"])]
        if not rows or not cols:
            continue
        m = np.array([[s["confusion"].get(f"{t}|{p}", 0) for p in cols] for t in rows])
        fig, ax = plt.subplots(figsize=(1.3 * len(cols) + 2.5, 0.7 * len(rows) + 2))
        ax.imshow(m, cmap="Blues")
        for i in range(len(rows)):
            for j in range(len(cols)):
                ax.text(
                    j,
                    i,
                    m[i, j],
                    ha="center",
                    va="center",
                    color="white" if m[i, j] > m.max() / 2 else "black",
                )
        ax.set_xticks(range(len(cols)), [c.replace("_", "\n") for c in cols], fontsize=7)
        ax.set_yticks(range(len(rows)), [r.replace("_", " ") for r in rows], fontsize=7)
        ax.set_xlabel("predicted decision")
        ax.set_ylabel("labelled outcome")
        ax.set_title(f"{method} — {provenance} — per-unit decisions", fontsize=9)
        fig.tight_layout()
        fig.savefig(out / f"confusion-{method}.png", dpi=150)
        plt.close(fig)


def _fmt(w):
    if not isinstance(w, dict) or w.get("n") is None:
        return "—"
    if not w["n"]:
        return "0/0"
    lo, hi = w["ci95"]
    return f"{w['k']}/{w['n']} = {w['rate']:.0%} [{lo:.0%}-{hi:.0%}]"


def report_markdown(result, failures):
    p = result["provenance"]
    lines = [
        f"# CHECKMATE evaluation — **{p}** data",
        "",
        f"> **{p}.** "
        + (
            "Procedurally rendered clips with scripted events. These numbers test the "
            "software end to end; they are not evidence of accuracy on real footage."
            if p == "SIMULATED"
            else "Recorded clips with independent labels."
        ),
        "",
        f"Dataset `{result['dataset']}` · split `{result['split']}` · {result['clips']} clips · "
        f"config `{result['config_digest']}`. Brackets are Wilson 95% intervals; clips within a "
        "session are correlated, so intervals are optimistic.",
        "",
        "## Decisions per unit",
        "",
        "| Method | Decision accuracy | Decided wrongly | Abstained | Wrong unit flagged | Correction recognised |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for m, s in result["methods"].items():
        lines.append(
            f"| {m} | {_fmt(s['decision_accuracy'])} | {_fmt(s['decided_wrongly'])} | "
            f"{_fmt(s['abstention'])} | {_fmt(s['wrong_unit_flagged'])} | "
            f"{_fmt(s['correction_recognition'])} |"
        )
    lines += [
        "",
        "## Wrong-placement alerts and clean orders",
        "",
        "| Method | Recall | Precision | Clean orders with a false alert | Interaction F1 | Alert latency median / p95 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for m, s in result["methods"].items():
        if "wrong_placement_recall" not in s:
            lines.append(f"| {m} | 0 (cannot see destinations) | — | — | — | — |")
            continue
        lat = s["alert_latency_ms"]
        lines.append(
            f"| {m} | {_fmt(s['wrong_placement_recall'])} | {_fmt(s['wrong_placement_precision'])} | "
            f"{_fmt(s['clean_orders_with_false_alert'])} | {s['interaction_f1']:.2f} | "
            f"{lat['median'] if lat['median'] is not None else '—'} / "
            f"{lat['p95'] if lat['p95'] is not None else '—'} ms |"
        )
    perception = {m: s for m, s in result["methods"].items() if "tracking" in s}
    if perception:
        lines += [
            "",
            "## Perception (frame level)",
            "",
            "| Method | Package P | Package R | Hand P | Hand R | MOTA | IDF1 | ID switches | Scan association |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for m, s in perception.items():
            d, t = s["detection"], s["tracking"]
            lines.append(
                f"| {m} | {_fmt(d['package']['precision'])} | {_fmt(d['package']['recall'])} | "
                f"{_fmt(d['hand']['precision'])} | {_fmt(d['hand']['recall'])} | {t['MOTA']:.3f} | "
                f"{t['IDF1']:.3f} | {t['id_switches']} | {_fmt(s['scan_association']['correct'])} |"
            )
    timed = {m: s for m, s in result["methods"].items() if "throughput" in s}
    if timed:
        lines += [
            "",
            "## Throughput (offline replay on this machine)",
            "",
            "| Method | Frames | FPS | Per-stage mean ms (worst-clip p95) |",
            "| --- | ---: | ---: | --- |",
        ]
        for m, s in timed.items():
            stages = ", ".join(
                f"{k} {v['mean']} ({v['p95_worst_clip']})" for k, v in s["stage_ms"].items()
            )
            lines.append(
                f"| {m} | {s['throughput']['frames']} | {s['throughput']['fps']} | {stages or '—'} |"
            )
    lines += [
        "",
        "## Failures",
        "",
        f"{len(failures)} unit decisions differ from the labelled outcome "
        "(an unobservable event answered UNCERTAIN counts as correct). See `failures.json`.",
        "",
    ]
    by = Counter((f["method"], f["truth"], f["predicted"]) for f in failures)
    if by:
        lines += ["| Method | Labelled | Predicted | Count |", "| --- | --- | --- | ---: |"]
        lines += [f"| {m} | {t} | {p} | {n} |" for (m, t, p), n in sorted(by.items())]
    lines += [
        "",
        "Confusion matrices: " + " · ".join(f"[{m}](confusion-{m}.png)" for m in result["methods"]),
        "",
    ]
    return "\n".join(lines)
