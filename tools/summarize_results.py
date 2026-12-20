"""Print headline metrics of evaluation folders under private/results.

.venv/bin/python tools/summarize_results.py eval-v4split-v13-modelv1 [more folders]
"""

import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parent.parent / "private" / "results"


def f(w):
    if not isinstance(w, dict) or w.get("n") in (None, 0):
        return "—"
    lo, hi = w["ci95"]
    return f"{w['k']}/{w['n']} [{lo:.0%}-{hi:.0%}]"


for folder in sys.argv[1:]:
    p = root / folder / "summary.json"
    if not p.is_file():
        print(folder, "pending")
        continue
    data = json.loads(p.read_text())
    print(
        f"== {folder}  ({data['provenance']}, {data['clips']} clips, config {data['config_digest']})"
    )
    for m, s in data["methods"].items():
        line = (
            f"  {m:10s} released|correct {f(s['released_when_correct'])}  blocked|wrong "
            f"{f(s['blocked_when_wrong'])}  units {f(s['decision_accuracy'])}  wrongly "
            f"{f(s['decided_wrongly'])}  abst {f(s['abstention'])}  hidden {f(s['hidden_answered_uncertain'])}"
            f"  flagged {f(s['wrong_unit_flagged'])}  corr {f(s['correction_recognition'])}"
            f"  spurious {s['spurious_decisions']}"
        )
        print(line)
        if "wrong_placement_recall" in s:
            extra = (
                f"             recall {f(s['wrong_placement_recall'])}  prec {f(s['wrong_placement_precision'])}"
                f"  cleanFA {f(s['clean_orders_with_false_alert'])}  F1 {s['interaction_f1']}"
                f"  lat {s['alert_latency_ms']['median']}/{s['alert_latency_ms']['p95']}"
                f"  fps {s['throughput']['fps']}"
            )
            if "tracking" in s:
                a = s["scan_association"]
                extra += (
                    f"  pkgP {f(s['detection']['package']['precision'])} pkgR {f(s['detection']['package']['recall'])}"
                    f" handR {f(s['detection']['hand']['recall'])} MOTA {s['tracking']['MOTA']} IDF1 {s['tracking']['IDF1']}"
                    f" idsw {s['tracking']['id_switches']} assoc {f(a['correct'])} relinks {f(a['relinks_correct'])} repairs {a['identity_repairs']}"
                )
            if "stage_ms" in s and "latency" in s["stage_ms"]:
                extra += f"  latency_mean {s['stage_ms']['latency']['mean']} p95w {s['stage_ms']['latency']['p95_worst_clip']}"
            print(extra)
        for sess, v in s.get("per_session", {}).items():
            print(
                f"             {sess}: units {v['units_correct']}/{v['units']} released {v['released_correct']}/{v['correct_clips']} blocked {v['blocked_wrong']}/{v['wrong_clips']}"
            )
