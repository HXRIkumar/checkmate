import unittest

import numpy as np

from checkmate.recognition import decide, fit_gate


class MatchingTest(unittest.TestCase):
    def test_wrong_identity_is_a_failure_and_rejection_is_not_a_correct_known_match(self):
        classes = [28, 29]
        scores = np.array([[0.95, 0.2], [0.80, 0.30], [0.2, 0.98], [0.59, 0.62], [0.65, 0.50]])
        labels = np.array([28, 29, 29, 28, 42])
        gate = fit_gate(scores, labels, classes)
        values, predictions = decide(scores, labels, classes, gate)
        self.assertEqual(values["known"], 4)
        self.assertEqual(values["unknown"], 1)
        self.assertEqual(values["correct_accepts"], 2)
        self.assertEqual(values["unknown_accepted"], 0)
        self.assertEqual(values["known_rejected"] + values["wrong_accepts"], 2)
        self.assertIsNone(predictions[4]["accepted"])

    def test_galleries_normalize_each_reference_and_do_not_learn_query_labels(self):
        from checkmate.recognition import similarities

        train = np.array([[2.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
        query = np.array([[4.0, 4.0], [-2.0, -2.0]])
        expected = np.array([[1.0, -1.0], [-1.0, 1.0]])
        actual = similarities(train, [28, 28, 29, 29], query, [28, 29])
        np.testing.assert_allclose(expected, actual)
        with self.assertRaises(ValueError):
            similarities(train, [28, 28, 29, 29], query, [28, 29, 30])

    def test_text_comes_only_from_reference_images_and_unreadable_text_keeps_image_score(self):
        from checkmate.text_trial import blend, text_scores

        refs = [["Acme", "APPLE"], ["ACME", "Örange"], ["ACME orange"]]
        queries = [["acme apple"], [], ["orAnge"], ["unseenword"]]
        base = np.array([[0.1, 0.9]] * 4)
        printed = text_scores(refs, [1, 2, 2], queries, [1, 2])
        self.assertGreater(printed[0, 0], printed[0, 1])
        self.assertGreater(printed[2, 1], printed[2, 0])
        combined = blend(base, printed)
        np.testing.assert_array_equal(combined[[1, 3]], base[[1, 3]])
        self.assertAlmostEqual(combined[0, 0], 0.75 * 0.1 + 0.25, places=5)
