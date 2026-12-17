import unittest

import numpy as np

from checkmate.schema import HAND, PACKAGE, Detection
from checkmate.tracking import ByteTracker, iou_matrix


def det(cx, cy, score=0.9, cls=PACKAGE, size=0.1):
    half = size / 2
    return Detection((cx - half, cy - half, cx + half, cy + half), score, cls)


def by_id(states):
    return {s.track_id: s for s in states}


class Tracking(unittest.TestCase):
    def test_linear_motion_keeps_one_id(self):
        tracker = ByteTracker()
        self.assertEqual(tracker.update(0, [det(0.2, 0.3)]), [])  # tentative until min_hits
        for i in range(1, 30):
            d = det(0.2 + 0.01 * i, 0.3 + 0.005 * i)
            out = tracker.update(i * 33, [d])
            self.assertEqual([s.track_id for s in out], [1])
            self.assertTrue(out[0].matched)
            self.assertEqual(out[0].box, d.box)
        self.assertEqual((out[0].hits, out[0].age_ms, len(out[0].history)), (30, 957, 30))

    def test_brief_crossing_keeps_ids(self):
        tracker = ByteTracker()
        for i in range(41):
            t = i / 40
            a = det(0.1 + 0.8 * t, 0.45 + 0.1 * t)
            b = det(0.9 - 0.8 * t, 0.55 - 0.1 * t)
            out = by_id(tracker.update(i * 33, [b, a] if i % 2 else [a, b]))
            if i:
                self.assertEqual(sorted(out), [1, 2])
                self.assertEqual((out[1].box, out[2].box), (a.box, b.box))

    def occlude(self, hidden_ms):
        tracker = ByteTracker(max_lost_ms=1000)
        x = lambda ms: 0.2 + 0.0003 * ms  # noqa: E731
        for ms in range(0, 330, 33):
            tracker.update(ms, [det(x(ms), 0.5)])
        coasting = []
        for ms in range(330, 330 + hidden_ms, 33):
            coasting += tracker.update(ms, [])
        back = 330 + hidden_ms
        tracker.update(back, [det(x(back), 0.5)])
        return coasting, tracker.update(back + 33, [det(x(back + 33), 0.5)])

    def test_short_occlusion_keeps_id_and_long_one_does_not(self):
        coasting, out = self.occlude(300)
        self.assertTrue(coasting)
        self.assertTrue(all(s.track_id == 1 and not s.matched for s in coasting))
        self.assertEqual([(s.track_id, s.matched) for s in out], [(1, True)])
        coasting, out = self.occlude(1500)
        self.assertTrue(all(s.since_update_ms <= 1000 for s in coasting))
        self.assertLess(len(coasting), 1500 // 33)  # the lost track was dropped mid-gap
        self.assertEqual([s.track_id for s in out], [2])

    def test_low_scores_extend_tracks_but_never_start_them(self):
        tracker = ByteTracker()
        for i in range(5):
            tracker.update(i * 33, [det(0.2 + 0.01 * i, 0.5)])
        for i in range(5, 15):
            out = tracker.update(i * 33, [det(0.2 + 0.01 * i, 0.5, score=0.3)])
            self.assertEqual([(s.track_id, s.matched, s.score) for s in out], [(1, True, 0.3)])
        tracker.update(15 * 33, [])
        out = tracker.update(16 * 33, [det(0.36, 0.5, score=0.3)])
        self.assertFalse(out[0].matched)  # a lost track needs a confident box to resume
        fresh = ByteTracker()
        for i in range(10):
            dets = [det(0.3, 0.5, score=0.3), det(0.7, 0.5, score=0.55)]  # below new_track
            self.assertEqual(fresh.update(i * 33, dets), [])
        self.assertEqual(fresh.tracks, [])

    def test_single_spurious_box_never_confirms(self):
        tracker = ByteTracker()
        tracker.update(0, [det(0.5, 0.5)])
        tracker.update(33, [])
        tracker.update(66, [det(0.5, 0.5)])
        self.assertEqual([s.track_id for s in tracker.update(99, [det(0.5, 0.5)])], [2])

    def test_variable_frame_rate(self):
        tracker = ByteTracker()
        x = lambda ms: 0.1 + 0.0004 * ms  # noqa: E731
        ms = 0
        for gap in [16, 50, 33, 100] * 8:
            out = tracker.update(ms, [det(x(ms), 0.5)])
            self.assertEqual([s.track_id for s in out], [1] if ms else [])
            ms += gap
        # The coasting prediction follows real elapsed time, not a frame count.
        (state,) = tracker.update(ms + 100, [])
        self.assertFalse(state.matched)
        self.assertAlmostEqual(state.center[0], x(ms + 100), delta=0.01)

    def test_hand_does_not_take_package_track(self):
        tracker = ByteTracker()
        for i in range(5):
            tracker.update(i * 33, [det(0.3 + 0.01 * i, 0.5)])
        for i in range(5, 10):
            hand = det(0.31 + 0.01 * i, 0.5, score=0.95, cls=HAND)
            package = [det(0.3 + 0.01 * i, 0.5, score=0.6)] if i < 7 else []
            out = by_id(tracker.update(i * 33, [hand, *package]))
            self.assertEqual(out[1].cls, PACKAGE)
            self.assertEqual(out[1].matched, i < 7)
            self.assertNotEqual(out[1].box, hand.box)
        self.assertEqual([(k, s.cls) for k, s in out.items() if k != 1], [(2, HAND)])

    def test_time_must_increase_and_empty_input_works(self):
        tracker = ByteTracker()
        self.assertEqual(tracker.update(0, []), [])
        tracker.update(33, [det(0.5, 0.5)])
        tracker.update(66, [det(0.5, 0.5)])
        for ms in (66, 10):
            with self.assertRaises(ValueError):
                tracker.update(ms, [])
        self.assertEqual([s.track_id for s in tracker.update(99, [])], [1])
        tracker.reset()
        tracker.update(0, [det(0.2, 0.2)])
        self.assertEqual([s.track_id for s in tracker.update(33, [det(0.2, 0.2)])], [1])

    def test_iou_matrix(self):
        a = [(0, 0, 0.4, 0.4), (0.5, 0.5, 0.6, 0.6)]
        b = [(0.2, 0, 0.6, 0.4), (0.1, 0.1, 0.3, 0.3), (0, 0, 0.4, 0.4)]
        expected = [[1 / 3, 0.25, 1], [0, 0, 0]]
        np.testing.assert_allclose(iou_matrix(np.array(a), np.array(b)), expected)
        self.assertEqual(iou_matrix(np.zeros((0, 4)), np.array(b)).shape, (0, 3))
        self.assertEqual(iou_matrix(np.array(a), np.zeros((0, 4))).shape, (2, 0))


if __name__ == "__main__":
    unittest.main()
