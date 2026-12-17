import json
import tempfile
import unittest
from pathlib import Path

from checkmate.run import audit, replay

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"


class RunTest(unittest.TestCase):
    def test_offline_replay_is_auditable_and_cannot_overwrite_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            report = replay(EXAMPLES / "swap.json", EXAMPLES / "swap.jsonl", out)
            self.assertEqual(report["input_kind"], "simulated observations")
            self.assertEqual(report["final"]["status"], "verified")
            self.assertTrue(report["scan_only"]["matches"])
            wrong = [e["ms"] for e in report["events"] if e["kind"] == "wrong_bag"]
            self.assertEqual(wrong, [700, 2000])
            self.assertEqual(audit(out)["frames"], 53)
            with self.assertRaises(FileExistsError):
                replay(EXAMPLES / "swap.json", EXAMPLES / "swap.jsonl", out)
            path = out / "report.json"
            data = json.loads(path.read_text())
            data["events"].pop()
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                audit(out)

    def test_scoring_requires_independent_timeline_and_reports_empty_denominators(self):
        from checkmate.metrics import score

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            replay(EXAMPLES / "swap.json", EXAMPLES / "swap.jsonl", out)
            result = score(out, EXAMPLES / "swap.truth.json")
            self.assertEqual(result["wrong_bag"]["detected"], 2)
            self.assertEqual(result["wrong_bag"]["actual"], 2)
            self.assertEqual(result["scan_only"]["specific_wrong_bag_alerts"], 0)
            self.assertEqual(result["release_to_alert_ms"]["values"], [400, 400])
            self.assertIsNone(result["clean_orders"]["false_alerts_per_order"])
            self.assertEqual(result["interactions"]["matched"], 6)
            self.assertEqual(result["label_source"], "simulated")
            truth = json.loads((EXAMPLES / "swap.truth.json").read_text())
            truth["source_sha256"] = "0" * 64
            path = Path(tmp) / "other.json"
            path.write_text(json.dumps(truth))
            with self.assertRaises(ValueError):
                score(out, path)

    def test_cli_keeps_the_disclosure_next_to_each_decision_summary(self):
        import subprocess
        import sys

        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "result"
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "checkmate",
                    "replay",
                    "examples/swap.json",
                    "examples/swap.jsonl",
                    "--out",
                    str(run),
                ],
                cwd=ROOT,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("SIMULATED OBSERVATIONS", result.stdout)
            self.assertIn("Move lime from B to A", result.stdout)
            self.assertIn("Verified correction", result.stdout)
            self.assertIn("VERIFIED", result.stdout)

    def test_late_and_wrong_sku_alerts_do_not_count_and_clean_denominator_is_orders(self):
        from checkmate.metrics import score

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            replay(EXAMPLES / "swap.json", EXAMPLES / "swap.jsonl", out)
            truth = json.loads((EXAMPLES / "swap.truth.json").read_text())
            # A deliberately conflicting timeline exercises error reporting.
            truth["events"] = [
                {"kind": "place", "ms": 300, "sku": "lime", "bag": "B", "target": "A"},
                {"kind": "remove", "ms": 600, "sku": "lime", "bag": "B", "target": "A"},
                {"kind": "place", "ms": 1600, "sku": "tea", "bag": "A", "target": "B"},
            ]
            path = Path(tmp) / "labels.json"
            path.write_text(json.dumps(truth))
            result = score(out, path)
            self.assertEqual(result["wrong_bag"]["detected"], 0)
            self.assertEqual(result["wrong_bag"]["unmatched_alerts"], 2)
            self.assertIsNone(result["release_to_alert_ms"]["p95"])
            truth["events"] = []
            truth["clean_orders"] = ["A", "B"]
            path.write_text(json.dumps(truth))
            result = score(out, path)
            self.assertEqual(result["clean_orders"]["false_alerts_per_order"], 1)
            self.assertIsNone(result["wrong_bag"]["recall"])

    def test_simulated_run_cannot_be_relabelled_as_holdout(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            replay(EXAMPLES / "swap.json", EXAMPLES / "swap.jsonl", out)
            path = out / "report.json"
            saved = json.loads(path.read_text())
            for key, value in [
                ("input_kind", "recorded video"),
                ("split", "holdout"),
                ("source_sha256", "f" * 64),
                ("scan_source", "recorded"),
            ]:
                with self.subTest(field=key):
                    changed = {**saved, key: value}
                    path.write_text(json.dumps(changed))
                    with self.assertRaises(ValueError):
                        audit(out)

    def test_aggregation_refuses_duplicate_clips_and_mixed_evidence(self):
        from checkmate.metrics import aggregate, score

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            replay(EXAMPLES / "swap.json", EXAMPLES / "swap.jsonl", out)
            record = score(out, EXAMPLES / "swap.truth.json")
            with self.assertRaises(ValueError):
                aggregate([record, record])
            for field, value in [
                ("split", "holdout"),
                ("tracker", "spatial"),
                ("label_source", "independent"),
                ("code_sha256", "another revision"),
            ]:
                with self.assertRaises(ValueError):
                    aggregate(
                        [
                            record,
                            {**record, "clip": "other", "source_sha256": "c" * 64, field: value},
                        ]
                    )
            summary = aggregate([record])
            self.assertEqual(summary["clips"], 1)
            self.assertEqual(summary["wrong_bag"]["actual"], 2)
            self.assertIsNone(summary["clean_orders"]["false_alerts_per_order"])

    def test_session_leakage_is_checked_even_if_files_have_different_hashes(self):
        from checkmate.metrics import aggregate, score

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            replay(EXAMPLES / "swap.json", EXAMPLES / "swap.jsonl", out)
            row = score(out, EXAMPLES / "swap.truth.json")
            target = {**row, "split": "holdout", "session": "evening"}
            with self.assertRaises(ValueError):
                aggregate(
                    [target], [{"split": "dev", "session": "evening", "source_sha256": "other"}]
                )
            with self.assertRaises(ValueError):
                aggregate(
                    [target],
                    [{"split": "dev", "session": "morning", "source_sha256": row["source_sha256"]}],
                )

    def test_verification_while_a_labelled_error_remains_and_unrelated_review(self):
        from checkmate.metrics import score

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            replay(EXAMPLES / "swap.json", EXAMPLES / "swap.jsonl", out)
            doc = json.loads((EXAMPLES / "swap.truth.json").read_text())
            doc["events"] = [{"kind": "place", "sku": "tea", "bag": "B", "target": "A", "ms": 4800}]
            path = Path(tmp) / "unresolved.json"
            path.write_text(json.dumps(doc))
            result = score(out, path)
            self.assertEqual(result["wrong_while_verified"]["count"], 1)
            self.assertEqual(result["wrong_bag"]["detected"], 0)
            self.assertEqual(result["abstentions"]["count"], 0)

    def test_hidden_release_counts_as_a_miss_and_only_relevant_checks_as_abstention(self):
        from checkmate.metrics import score

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            frames = folder / "input.jsonl"
            lines = (EXAMPLES / "swap.jsonl").read_text().splitlines()
            # Drop only lime at the critical transition. Mint is never observed in B then.
            for index in range(1, 8):
                row = json.loads(lines[index])
                row["observations"] = []
                lines[index] = json.dumps(row)
            frames.write_text("\n".join(lines) + "\n")
            out = folder / "run"
            report = replay(EXAMPLES / "swap.json", frames, out)
            labels = json.loads((EXAMPLES / "swap.truth.json").read_text())
            labels["events"] = [
                *labels["events"][:2],
                {"kind": "place", "ms": 1650, "sku": "tea", "bag": "A", "target": "A"},
            ]
            labels["source_sha256"] = report["source_sha256"]
            truth = folder / "truth.json"
            truth.write_text(json.dumps(labels))
            result = score(out, truth)
            self.assertEqual(result["wrong_bag"]["actual"], 2)
            self.assertEqual(result["wrong_bag"]["detected"], 1)
            self.assertEqual(result["abstentions"]["count"], 1)
            self.assertEqual(result["reviewed_misses"][0]["sku"], "lime")
