import unittest

from tests.pixel_trials import run_trial


class PixelTrialTest(unittest.TestCase):
    def test_pixel_diagnostics_have_explicit_provenance_and_never_substitute_for_video(self):
        result = run_trial("clean", "appearance", width=640)
        self.assertEqual(result["source"], "simulated pixels")
        self.assertEqual(result["end"], "verified")
        self.assertEqual(result["wrong"], [])
        self.assertTrue(result["passed"])
        self.assertGreater(result["frames"], 10)

    def test_moving_grip_can_delay_release_without_requesting_repeated_manual_checks(self):
        result = run_trial("held", "appearance", width=960)
        self.assertEqual(result["review_frames"], 0)
        self.assertEqual(
            [
                (e["ms"], e["kind"])
                for e in result["events"]
                if e["kind"] in ("wrong_bag", "corrected")
            ],
            [(1600, "wrong_bag"), (3500, "wrong_bag"), (5100, "corrected"), (6700, "corrected")],
        )
