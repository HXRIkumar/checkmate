"""Learned-pipeline components: config, detector geometry, binding rules, decisions, metrics."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from checkmate import config
from checkmate.binding import Binder
from checkmate.detectors import OnnxDetector, letterbox
from checkmate.evaluate import wilson
from checkmate.ledger import Ledger, Scan
from checkmate.schema import HAND, PACKAGE, TrackState
from checkmate.verdict import compare, final_packing_correct, truth_states, verdicts

ZONES = {"A": (0.04, 0.06, 0.46, 0.62), "B": (0.54, 0.06, 0.96, 0.62)}
PAD = (0.33, 0.65, 0.67, 0.98)
CFG = config.load().binding


def track(tid, box, cls=PACKAGE, matched=True, score=0.9):
    return TrackState(tid, box, score, cls, 5, 500, 0, True, matched)


def frame(patches=()):
    image = np.full((540, 960, 3), 120, np.uint8)
    for (x, y, r, b), color in patches:
        image[int(y * 540) : int(b * 540), int(x * 960) : int(r * 960)] = color
    return image


ON_PAD = (0.45, 0.75, 0.55, 0.85)
IN_A = (0.15, 0.25, 0.25, 0.35)
IN_B = (0.65, 0.25, 0.75, 0.35)


class ConfigTest(unittest.TestCase):
    def test_toml_matches_defaults_and_rejects_bad_values(self):
        root = Path(__file__).resolve().parent.parent
        self.assertEqual(config.load(root / "configs/default.toml"), config.load())
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.toml"
            for text in (
                "[tracker]\nbogus = 1\n",
                "[detector]\ninput = [380, 640]\n",
                "[detector]\nconf = 0.3\n",
                "[surprise]\n",
            ):
                bad.write_text(text)
                with self.assertRaises(ValueError, msg=text):
                    config.load(bad)

    def test_digest_tracks_every_setting(self):
        base = config.load()
        self.assertNotEqual(base.digest, base.replace(tracker={"max_lost_ms": 900}).digest)


class DetectorGeometryTest(unittest.TestCase):
    def test_letterbox_and_decode_map_back_to_frame_coordinates(self):
        image = np.zeros((540, 960, 3), np.uint8)
        boxed, scale, pad = letterbox(image, (384, 640))
        self.assertEqual(boxed.shape, (384, 640, 3))
        self.assertAlmostEqual(scale, 2 / 3)
        self.assertEqual(pad, (0, 12))
        det = OnnxDetector.__new__(OnnxDetector)
        det.absorb = 0.0
        det.conf, det.nms_iou = 0.1, 0.6
        # One package at frame pixels (96..288, 54..162) -> input pixels scaled by 2/3 plus pad.
        x0, y0, x1, y1 = 96 * scale, 54 * scale + 12, 288 * scale, 162 * scale + 12
        pred = np.zeros((6, 3), np.float32)
        pred[:, 0] = [(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0, 0.9, 0.05]
        pred[:, 1] = [(x0 + x1) / 2 + 1, (y0 + y1) / 2, x1 - x0, y1 - y0, 0.6, 0.0]  # duplicate
        pred[:, 2] = [300, 200, 40, 40, 0.02, 0.05]  # below threshold
        out = det._decode(pred, (scale, pad, 960, 540))
        self.assertEqual(len(out), 1)
        np.testing.assert_allclose(out[0].box, (0.1, 0.1, 0.3, 0.3), atol=1e-3)
        self.assertEqual(out[0].cls, PACKAGE)
        # DETR (RF-DETR) layout: normalized cx cy w h per query, logits per class column.
        from checkmate.detectors import DetrDetector

        detr = DetrDetector.__new__(DetrDetector)
        detr.conf, detr.class_map = 0.5, (-1, 0, 1)  # column 0 unused, then package, hand
        boxes = np.array([[0.2, 0.2, 0.2, 0.2], [0.5, 0.5, 0.1, 0.1], [0.7, 0.7, 0.1, 0.1]])
        logits = np.array([[9.0, 3.0, -3.0], [-9.0, -3.0, 2.0], [-9.0, -4.0, -4.0]])
        got = detr._decode(boxes, logits)
        self.assertEqual([(d.cls, round(d.score, 2)) for d in got], [(PACKAGE, 0.95), (HAND, 0.88)])
        np.testing.assert_allclose(got[0].box, (0.1, 0.1, 0.3, 0.3), atol=1e-6)
        # NMS-free (YOLO26) layout: rows of x0 y0 x1 y1 score class, already final.
        det.end2end = True
        rows = np.array([[x0, y0, x1, y1, 0.9, 1], [0, 0, 5, 5, 0.05, 0]], np.float32)
        out = det._decode(rows, (scale, pad, 960, 540))
        self.assertEqual(len(out), 1)
        np.testing.assert_allclose(out[0].box, (0.1, 0.1, 0.3, 0.3), atol=1e-3)
        self.assertEqual(out[0].cls, HAND)


class BindingTest(unittest.TestCase):
    def setUp(self):
        self.binder = Binder(ZONES, PAD, CFG)

    def test_scan_binds_only_one_isolated_packet_with_no_hand(self):
        img = frame([(ON_PAD, (0, 0, 255))])
        hand = track(9, (0.47, 0.78, 0.53, 0.9), HAND)
        self.binder.step(0, img, [track(1, ON_PAD), hand], [Scan("u1", "P1", "A")])
        self.assertIsNone(self.binder.units["u1"].bound_ms)
        obs, _ = self.binder.step(33, img, [track(1, ON_PAD)])
        self.assertEqual(self.binder.units["u1"].track, 1)
        self.assertEqual([o.unit for o in obs], ["u1"])

    def test_two_packets_on_the_pad_leave_the_scan_unassociated(self):
        left, right = (0.36, 0.7, 0.46, 0.8), (0.54, 0.7, 0.64, 0.8)
        tracks = [track(1, left), track(2, right)]
        self.binder.step(0, frame(), tracks, [Scan("u1", "P1", "A")])
        _, issues = self.binder.step(CFG.scan_window_ms + 34, frame(), tracks)
        self.assertIsNone(self.binder.units["u1"].bound_ms)
        self.assertIn(
            ("u1", "scan not associated", True), {(i.unit, i.reason, i.persistent) for i in issues}
        )

    def test_hand_on_packet_means_release_not_clear_and_coasting_is_not_evidence(self):
        img = frame([(ON_PAD, (0, 0, 255))])
        self.binder.step(0, img, [track(1, ON_PAD)], [Scan("u1", "P1", "A")])
        obs, _ = self.binder.step(33, img, [track(1, IN_A), track(9, IN_A, HAND)])
        self.assertFalse(obs[0].clear)
        obs, _ = self.binder.step(66, img, [track(1, IN_A, matched=False)])
        self.assertEqual(obs, [])

    def test_unscanned_packet_settling_in_a_bag_raises_a_persistent_check(self):
        issues = []
        for ms in range(0, 1200, 33):
            _, issues = self.binder.step(ms, frame(), [track(5, IN_B)])
        self.assertIn(("scene-B", True), {(i.unit, i.persistent) for i in issues})
        self.assertEqual([r["kind"] for r in self.binder.log], ["unscanned_item"])

    def test_a_unit_lets_go_of_a_track_that_moved_to_another_product(self):
        # Catalogue identity with two products told apart by position: P1 left, P6 right.
        def product(_frame, box):
            return np.array([1.0, 0.0]) if box[0] < 0.5 else np.array([0.0, 1.0])

        names = ["P1", "P6"]
        binder = Binder(ZONES, PAD, CFG, (product, lambda a, b: float(a @ b)), True, names)
        binder.step(0, frame(), [track(1, ON_PAD)], [Scan("u1", "P1", "A")])
        for ms in range(33, 500, 33):
            obs, _ = binder.step(ms, frame(), [track(1, IN_A)])
        self.assertTrue(obs[0].identified)
        # The tracker moves track 1 onto a new packet; the real P1 comes back as track 2.
        for ms in range(500, 1700, 33):
            binder.step(ms, frame(), [track(1, IN_B), track(2, IN_A)])
        kinds = [r["kind"] for r in binder.log]
        self.assertIn("identity_mismatch", kinds)
        self.assertEqual(binder.units["u1"].track, 2)
        self.assertEqual(binder.log[kinds.index("identity_mismatch")]["looks_like"], "P6")

    def test_unscanned_alarm_waits_until_every_scanned_copy_is_accounted_for(self):
        # Two products told apart by position: P4 in the left half, P6 in the right half.
        def product(_frame, box):
            return np.array([1.0, 0.0]) if box[0] < 0.5 else np.array([0.0, 1.0])

        pair = (product, lambda a, b: float(a @ b))
        left, beside = (0.1, 0.25, 0.2, 0.35), (0.3, 0.25, 0.4, 0.35)
        # u1 is scanned, then hidden for good; a P4 settles in A: it is probably u1, no alarm.
        binder = Binder(ZONES, PAD, CFG, pair, True, ["P4", "P6"])
        binder.step(0, frame(), [track(1, ON_PAD)], [Scan("u1", "P4", "A")])
        binder.units["u1"].last = None  # nowhere near: only recognition can claim the packet
        for ms in range(33, 1500, 33):
            binder.step(ms, frame(), [track(2, left)])
        self.assertNotIn("unscanned_item", [r["kind"] for r in binder.log])
        # u1 lies in A for all to see; a second P4 settles beside it: that one was never scanned.
        binder = Binder(ZONES, PAD, CFG, pair, True, ["P4", "P6"])
        binder.step(0, frame(), [track(1, ON_PAD)], [Scan("u1", "P4", "A")])
        for ms in range(33, 600, 33):
            binder.step(ms, frame(), [track(1, left)])
        for ms in range(600, 2200, 33):
            binder.step(ms, frame(), [track(1, left), track(2, beside)])
        alarms = [r for r in binder.log if r["kind"] == "unscanned_item"]
        self.assertEqual([(a["track"], a["looks_like"]) for a in alarms], [(2, "P4")])

    def test_carried_packet_hides_the_resting_one_it_passes_over(self):
        red, blue = (0, 0, 255), (255, 0, 0)
        self.binder.step(0, frame([(ON_PAD, red)]), [track(1, ON_PAD)], [Scan("u1", "P1", "A")])
        self.binder.step(33, frame([(ON_PAD, red)]), [track(1, IN_A)])
        self.binder.step(
            66, frame([(ON_PAD, blue)]), [track(1, IN_A), track(2, ON_PAD)], [Scan("u2", "P2", "A")]
        )
        self.binder.step(99, frame([(ON_PAD, blue)]), [track(1, IN_A), track(2, ON_PAD)])
        moving = (0.16, 0.26, 0.26, 0.36)
        obs = None
        for i, ms in enumerate(range(200, 400, 33)):
            shifted = (moving[0] + 0.005 * i, moving[1], moving[2] + 0.005 * i, moving[3])
            carrying = track(
                9, (shifted[0], shifted[1] + 0.04, shifted[2], shifted[3] + 0.08), HAND
            )
            obs, _ = self.binder.step(ms, frame(), [track(1, IN_A), track(2, shifted), carrying])
        self.assertEqual([o.unit for o in obs], ["u2"])

    def test_identity_swap_after_overlap_is_repaired_by_appearance(self):
        red, blue = (0, 0, 255), (255, 0, 0)
        b = self.binder
        b.step(0, frame([(ON_PAD, red)]), [track(1, ON_PAD)], [Scan("u1", "P1", "A")])
        b.step(33, frame([(IN_A, red)]), [track(1, IN_A)])
        b.step(
            66,
            frame([(IN_A, red), (ON_PAD, blue)]),
            [track(1, IN_A), track(2, ON_PAD)],
            [Scan("u2", "P2", "A")],
        )
        b.step(99, frame([(IN_A, red), (ON_PAD, blue)]), [track(1, IN_A), track(2, ON_PAD)])
        b.units["u1"].crossed = b.units["u2"].crossed = True
        b.units["u1"].partners, b.units["u2"].partners = {"u2"}, {"u1"}  # they overlapped
        # The tracker swapped: track 1 now sits on the blue packet, track 2 on the red one.
        other = (0.3, 0.25, 0.4, 0.35)
        obs, _ = b.step(132, frame([(IN_A, blue), (other, red)]), [track(1, IN_A), track(2, other)])
        located = {o.unit: o.box for o in obs}
        self.assertEqual(located["u1"], other)
        self.assertEqual(located["u2"], IN_A)
        self.assertEqual(sum(r["kind"] == "identity_repaired" for r in b.log), 2)


def _report(events, last_known, reviews=(), status="verified"):
    return {
        "events": events,
        "final": {"ms": 9000, "status": status, "last_known": last_known, "reviews": list(reviews)},
    }


def ev(ms, kind, unit, sku, target, bag=None, **extra):
    return {"ms": ms, "kind": kind, "unit": unit, "sku": sku, "target": target, "bag": bag, **extra}


ABSORB_META = (2 / 3, (0, 12), 960, 540)  # letterbox of a 960x540 frame into 384x640


def head(boxes):
    """[(x0, y0, x1, y1, package score, hand score)] in input pixels -> (6, n) head output."""
    rows = [
        [(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0, p, h] for x0, y0, x1, y1, p, h in boxes
    ]
    return np.array(rows, np.float32).T


def packages(dets):
    return sorted(
        (
            round(d.score, 2),
            tuple(round(v * s) for v, s in zip(d.box, (960, 540, 960, 540), strict=True)),
        )
        for d in dets
        if d.cls == 0
    )


class AbsorbTest(unittest.TestCase):
    @staticmethod
    def adapter(absorb):
        det = OnnxDetector.__new__(OnnxDetector)
        det.conf, det.nms_iou, det.absorb = 0.1, 0.6, absorb
        return det

    def setUp(self):
        self.off, self.on = self.adapter(0.0), self.adapter(0.25)

    # the pack of the false alarm (s1-missed-scan, 12.0 s), in input pixels
    WHOLE = (50, 18, 144, 232, 0.43, 0.0)
    NOTES = (58, 80, 144, 232, 0.61, 0.0)
    CARD = (50, 18, 130, 116, 0.50, 0.0)
    OTHER = (134, 60, 182, 234, 0.95, 0.0)  # the roll-on beside it

    def test_today_the_whole_box_is_lost_to_its_parts(self):
        out = packages(
            self.off._decode(head([self.WHOLE, self.NOTES, self.CARD, self.OTHER]), ABSORB_META)
        )
        self.assertEqual([s for s, _ in out], [0.5, 0.61, 0.95])

    def test_whole_box_absorbs_card_and_notes_which_count_as_a_second_vote(self):
        out = packages(
            self.on._decode(head([self.WHOLE, self.NOTES, self.CARD, self.OTHER]), ABSORB_META)
        )
        self.assertEqual([s for s, _ in out], [0.78, 0.95])
        self.assertEqual(out[0][1], (75, 9, 216, 330))  # the whole pack's box, in 960x540 pixels

    def test_a_pack_seen_weakly_whole_and_in_part_can_start_a_track(self):
        # s1-extra at 9.0 s: the resting pack was found as whole 0.38 and card 0.44
        whole, card = (403, 246, 506, 373, 0.38, 0.0), (422, 246, 506, 304, 0.44, 0.0)
        out = packages(self.on._decode(head([whole, card]), ABSORB_META))
        self.assertEqual(len(out), 1)
        self.assertGreaterEqual(out[0][0], config.load().tracker.new_track)

    def test_two_products_side_by_side_are_left_alone(self):
        a, b = (100, 100, 160, 200, 0.9, 0.0), (158, 100, 220, 200, 0.9, 0.0)
        for det in (self.off, self.on):
            self.assertEqual(len(packages(det._decode(head([a, b]), ABSORB_META))), 2)

    def test_a_weak_box_around_two_products_absorbs_nothing(self):
        a, b = (100, 100, 160, 200, 0.9, 0.0), (162, 100, 220, 200, 0.9, 0.0)
        around = (98, 98, 222, 202, 0.2, 0.0)  # under the 0.25 floor
        self.assertEqual(len(packages(self.on._decode(head([a, b, around]), ABSORB_META))), 3)

    def test_a_near_duplicate_is_left_to_plain_nms(self):
        a, twin = (100, 100, 200, 200, 0.5, 0.0), (102, 102, 198, 198, 0.9, 0.0)
        out = packages(self.on._decode(head([a, twin]), ABSORB_META))
        self.assertEqual([s for s, _ in out], [0.9])
        self.assertEqual(out, packages(self.off._decode(head([a, twin]), ABSORB_META)))

    def test_hands_are_never_absorbed(self):
        hand = (100, 100, 300, 300, 0.0, 0.9)
        product = (150, 150, 200, 200, 0.9, 0.0)
        out = self.on._decode(head([hand, product]), ABSORB_META)
        self.assertEqual(sorted(d.cls for d in out), [0, 1])

    def test_known_cost_a_product_lying_inside_another_box_is_absorbed(self):
        big, small = (100, 100, 300, 300, 0.9, 0.0), (150, 150, 200, 200, 0.8, 0.0)
        self.assertEqual(len(packages(self.off._decode(head([big, small]), ABSORB_META))), 2)
        self.assertEqual(len(packages(self.on._decode(head([big, small]), ABSORB_META))), 1)


ST_ZONES = {"A": (0.04, 0.06, 0.46, 0.62), "B": (0.54, 0.06, 0.96, 0.62)}
ST_PAD = (0.33, 0.65, 0.67, 0.98)
ON_PAD = (0.45, 0.75, 0.55, 0.85)
RED, GREEN, BLUE = (0, 0, 255), (0, 255, 0), (255, 0, 0)


def st_track(tid, box, cls=PACKAGE, matched=True, score=0.9):
    return TrackState(tid, box, score, cls, 5, 500, 0, True, matched)


def st_frame(patches=()):
    image = np.full((540, 960, 3), 120, np.uint8)
    for (x, y, r, b), color in patches:
        image[int(y * 540) : int(b * 540), int(x * 960) : int(r * 960)] = color
    return image


def by_colour(image, box):
    """Catalogue stand-in: red = P4, green = P5, blue = P6, read at the centre of the crop."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    b, g, r = (int(v) for v in image[int(cy * 540), int(cx * 960)])
    return np.array([float(r > 200), float(g > 200), float(b > 200)])


class StolenTrackTest(unittest.TestCase):
    def setUp(self):
        self.binder = Binder(
            ST_ZONES,
            ST_PAD,
            config.load().binding,
            (by_colour, lambda a, b: float(a @ b)),
            True,
            ["P4", "P5", "P6"],
        )
        self.ledger = Ledger({"A": ["P1"], "B": ["P4", "P5", "P6"]}, ST_ZONES, 220, 0.80, 2500)

    def play(self, scene, scans, until):
        state = None
        for ms in range(0, until, 33):
            due = [s for at, s in scans.items() if ms - 33 < at <= ms]
            patches, tracks = scene(ms)
            observations, issues = self.binder.step(ms, st_frame(patches), tracks, due)
            state = self.ledger.step(ms, observations, due, issues)
        return state

    def test_a_stolen_track_is_released_while_it_touches_another_unit(self):
        # Tray B: green packet (u5) left, red dropper (u4) right. The blue bar (u6) is carried
        # out of sight and lands between them, its box 37% inside the green packet's box. The
        # tracker moves the dropper's track 2 onto the bar; the dropper comes back as track 4.
        green, red, blue = (
            (0.60, 0.20, 0.72, 0.40),
            (0.80, 0.20, 0.84, 0.40),
            (0.69, 0.20, 0.77, 0.40),
        )

        def scene(ms):
            patches = [((ON_PAD if ms < 300 else green), GREEN)]
            tracks = [st_track(1, ON_PAD if ms < 300 else green)]
            if 600 <= ms < 900:
                patches.append((ON_PAD, RED))
                tracks.append(st_track(2, ON_PAD))
            elif ms >= 900:
                patches.append((red, RED))
            if 900 <= ms < 1800:
                tracks.append(st_track(2, red))
            if 1200 <= ms < 1500:
                patches.append((ON_PAD, BLUE))
                tracks.append(st_track(3, ON_PAD))
            if ms >= 1800:
                patches.append((blue, BLUE))
                tracks += [st_track(2, blue), st_track(4, red)]
            return patches, tracks

        scans = {0: Scan("u5", "P5", "B"), 600: Scan("u4", "P4", "B"), 1200: Scan("u6", "P6", "B")}
        state = self.play(scene, scans, 4000)
        kinds = [r["kind"] for r in self.binder.log]
        self.assertEqual(self.binder.log[kinds.index("identity_mismatch")]["looks_like"], "P6")
        self.assertEqual(self.binder.units["u4"].track, 4)
        self.assertEqual(self.binder.units["u6"].track, 2)
        self.assertEqual(state["reviews"], [])
        self.assertEqual(state["contents"]["B"], ["P4", "P5", "P6"])
        self.assertNotIn("unscanned_item", kinds)

    def test_a_neighbour_reaching_into_the_box_does_not_release_the_track(self):
        # The green packet is pushed over most of the dropper: the dropper's box now shows green,
        # but the green packet's unit is on its own track, so nothing was stolen.
        green, pushed, red = (
            (0.60, 0.20, 0.72, 0.40),
            (0.60, 0.20, 0.73, 0.40),
            (0.70, 0.20, 0.74, 0.40),
        )

        def scene(ms):
            box = ON_PAD if ms < 300 else (green if ms < 2000 else pushed)
            patches, tracks = [], [st_track(1, box)]
            if ms >= 600:
                patches.append(((ON_PAD if ms < 900 else red), RED))
                tracks.append(st_track(2, ON_PAD if ms < 900 else red))
            patches.append((box, GREEN))  # painted last: it lies on top
            return patches, tracks

        state = self.play(scene, {0: Scan("u5", "P5", "B"), 600: Scan("u4", "P4", "B")}, 4000)
        kinds = [r["kind"] for r in self.binder.log]
        self.assertNotIn("identity_mismatch", kinds)
        self.assertNotIn("unscanned_item", kinds)
        self.assertEqual(self.binder.units["u4"].track, 2)
        self.assertEqual(state["contents"]["B"], ["P4", "P5"])


class VerdictTest(unittest.TestCase):
    def test_states_keep_the_original_error_after_a_fix(self):
        events = [
            ev(0, "scan", "u1", "P1", "A"),
            ev(100, "scan", "u2", "P4", "B"),
            ev(200, "scan", "u3", "P2", "A"),
            ev(300, "scan", "u4", "P5", "B"),
            ev(500, "place", "u1", "P1", "A", "B"),
            ev(500, "wrong_bag", "u1", "P1", "A", "B"),
            ev(900, "remove", "u1", "P1", "A", "B"),
            ev(1500, "place", "u1", "P1", "A", "A"),
            ev(1500, "corrected", "u1", "P1", "A", "A"),
            ev(1800, "place", "u2", "P4", "B", "A"),
            ev(1800, "wrong_bag", "u2", "P4", "B", "A"),
            ev(2000, "place", "u3", "P2", "A", "A"),
        ]
        binding = {
            "units": {u: {"bound_ms": 10} for u in ("u1", "u2", "u3")} | {"u4": {"bound_ms": None}},
            "log": [],
        }
        result = verdicts(
            _report(
                events,
                {"u1": "A", "u2": "A", "u3": "A", "u4": None},
                [{"unit": "u3", "reason": "path lost"}],
            ),
            binding,
        )
        states = {d["unit"]: d["state"] for d in result["decisions"]}
        self.assertEqual(
            states,
            {
                "u1": "WRONG_THEN_CORRECTED",
                "u2": "CONFIRMED_WRONG_PLACEMENT",
                "u3": "UNCERTAIN",
                "u4": "SCAN_NOT_ASSOCIATED",
            },
        )
        u1 = next(d for d in result["decisions"] if d["unit"] == "u1")
        self.assertEqual((u1["first_error_ms"], u1["correction_ms"]), (500, 1500))

    def test_truth_states_and_hidden_events(self):
        truth = {
            "events": [
                {"kind": "place", "ms": 1, "sku": "P1", "bag": "B", "target": "A"},
                {"kind": "remove", "ms": 2, "sku": "P1", "bag": "B", "target": "A"},
                {"kind": "place", "ms": 3, "sku": "P1", "bag": "A", "target": "A"},
                {
                    "kind": "place",
                    "ms": 4,
                    "sku": "P2",
                    "bag": "B",
                    "target": "A",
                    "observable": False,
                },
                {"kind": "place", "ms": 5, "sku": "P1", "bag": "A", "target": "extra"},
                {"kind": "remove", "ms": 6, "sku": "P1", "bag": "A", "target": "extra"},
                {"kind": "place", "ms": 7, "sku": "X", "bag": "B", "target": "unknown"},
            ]
        }
        states = truth_states(truth)
        self.assertEqual(states[("P1", "A")]["state"], "WRONG_THEN_CORRECTED")
        self.assertEqual(
            (states[("P2", "A")]["state"], states[("P2", "A")]["observable"]),
            ("CONFIRMED_WRONG_PLACEMENT", False),
        )
        self.assertEqual(states[("P1", "extra")]["state"], "WRONG_THEN_CORRECTED")
        self.assertEqual(states[("X", "unknown")]["state"], "UNSCANNED_ITEM")
        rows = compare({"decisions": []}, truth)
        self.assertTrue(all(r["predicted"] == "MISSING" for r in rows))

    def test_a_product_never_scanned_expects_the_unscanned_alarm_in_its_bag(self):
        truth = {
            "events": [
                {"kind": "place", "ms": 1, "sku": "P1", "bag": "A", "target": "A"},
                {"kind": "place", "ms": 2, "sku": "P5", "bag": "B", "target": "B"},
            ]
        }
        scans = [{"ms": 0, "unit": "u1", "sku": "P1", "target": "A"}]
        alarm = {"sku": "?", "expected": "unknown", "state": "UNSCANNED_ITEM", "reason": ""}
        decided = {
            "decisions": [
                {
                    "unit": "u1",
                    "sku": "P1",
                    "expected": "A",
                    "state": "VERIFIED_CORRECT",
                    "reason": "",
                },
                {**alarm, "unit": "track-9", "observed": "A"},
                {**alarm, "unit": "track-4", "observed": "B"},
            ]
        }
        rows = compare(decided, truth, scans)
        p5 = next(r for r in rows if r["sku"] == "P5")
        self.assertEqual((p5["truth"], p5["predicted"]), ("UNSCANNED_ITEM", "UNSCANNED_ITEM"))
        self.assertEqual([r["unit"] for r in rows if r["truth"] == "NONE"], ["track-9"])
        orders = {"A": ["P1"], "B": ["P5"]}
        self.assertFalse(final_packing_correct(truth, orders, scans))
        scans.append({"ms": 0, "unit": "u2", "sku": "P5", "target": "B"})
        self.assertTrue(final_packing_correct(truth, orders, scans))


class ReviewFindingsTest(unittest.TestCase):
    """Regression tests for the independent review of the evaluation and decision rules."""

    def test_hidden_unit_is_correct_only_when_answered_uncertain(self):
        from checkmate.verdict import correct

        row = {"truth": "CONFIRMED_WRONG_PLACEMENT", "observable": False}
        self.assertTrue(correct({**row, "predicted": "UNCERTAIN"}))
        self.assertFalse(correct({**row, "predicted": "CONFIRMED_WRONG_PLACEMENT"}))

    def test_correction_counts_only_if_the_unit_ends_where_it_belongs(self):
        events = [
            ev(0, "scan", "u1", "P1", "A"),
            ev(500, "place", "u1", "P1", "A", "B"),
            ev(500, "wrong_bag", "u1", "P1", "A", "B"),
            ev(900, "remove", "u1", "P1", "A", "B"),
            ev(1500, "place", "u1", "P1", "A", "A"),
            ev(1500, "corrected", "u1", "P1", "A", "A"),
            ev(2200, "remove", "u1", "P1", "A", "A"),
        ]
        binding = {"units": {"u1": {"bound_ms": 10}}, "log": []}
        result = verdicts(_report(events, {"u1": None}), binding, {"A": ["P1"], "B": ["P4"]})
        self.assertEqual(result["decisions"][0]["state"], "CONFIRMED_WRONG_PLACEMENT")

    def test_surplus_is_known_at_scan_time_and_units_pair_by_id(self):
        orders = {"A": ["P1"], "B": ["P4"]}
        events = [
            ev(0, "scan", "u1", "P1", "A"),
            ev(100, "scan", "u2", "P1", "A"),
            ev(600, "place", "u1", "P1", "A", "A"),
        ]
        binding = {"units": {"u1": {"bound_ms": 1}, "u2": {"bound_ms": 2}}, "log": []}
        result = verdicts(
            _report(events, {"u1": "A", "u2": None}, [{"unit": "u2", "reason": "path lost"}]),
            binding,
            orders,
        )
        self.assertEqual([d["expected"] for d in result["decisions"]], ["A", "extra"])
        truth = {
            "events": [
                {"kind": "place", "unit": "u1", "ms": 600, "sku": "P1", "bag": "A", "target": "A"},
                {
                    "kind": "place",
                    "unit": "u2",
                    "ms": 900,
                    "sku": "P1",
                    "bag": "A",
                    "target": "extra",
                    "observable": False,
                },
            ]
        }
        rows = compare(result, truth)
        self.assertEqual(
            [(r["unit"], r["truth"], r["predicted"]) for r in rows],
            [
                ("u1", "VERIFIED_CORRECT", "VERIFIED_CORRECT"),
                ("u2", "CONFIRMED_WRONG_PLACEMENT", "UNCERTAIN"),
            ],
        )

    def test_unscanned_alarm_waits_while_a_lost_unit_may_be_relinked(self):
        b = Binder(ZONES, PAD, CFG)
        red = (0, 0, 255)
        b.step(0, frame([(ON_PAD, red)]), [track(1, ON_PAD)], [Scan("u1", "P1", "A")])
        b.step(33, frame([(IN_A, red)]), [track(1, IN_A)])
        issues = []
        for ms in range(66, 1100, 33):  # a new track appears where u1 was last seen
            coasting = track(1, IN_A, matched=False)  # the old track lingers on prediction
            _, issues = b.step(ms, frame([(IN_A, red)]), [coasting, track(7, IN_A)])
        self.assertNotIn("unscanned_item", [r["kind"] for r in b.log])
        self.assertIn("rebind", [r["kind"] for r in b.log])
        self.assertFalse([i for i in issues if i.persistent])


class StatsTest(unittest.TestCase):
    def test_tracking_metrics_on_a_hand_computed_identity_switch(self):
        import gzip
        import json

        from checkmate.evaluate import perception_metrics

        box = [0.1, 0.1, 0.3, 0.3]
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            with (
                gzip.open(run / "boxes.jsonl.gz", "wt") as gt,
                gzip.open(run / "tracks.jsonl.gz", "wt") as tr,
            ):
                for i in range(4):
                    gt.write(
                        json.dumps(
                            {
                                "ms": i * 33,
                                "objects": [{"cls": 0, "uid": "u1", "box": box, "vis": 1.0}],
                            }
                        )
                        + "\n"
                    )
                    tid = 1 if i < 2 else 2  # the tracker switches identity half way
                    tr.write(
                        json.dumps(
                            {
                                "ms": i * 33,
                                "dets": [[*box, 0.9, 0], [0.6, 0.6, 0.7, 0.7, 0.8, 1]],
                                "tracks": [[tid, *box, 0, 1]],
                            }
                        )
                        + "\n"
                    )
            m = perception_metrics(run, run / "boxes.jsonl.gz")
        t = m["tracking"]
        self.assertEqual((t["tp"], t["fp"], t["fn"], t["idsw"]), (4, 0, 0, 1))
        self.assertEqual(t["idtp"], 2)  # best global identity mapping covers 2 of 4 frames
        self.assertEqual(m["detection"]["package"], {"tp": 4, "fp": 0, "fn": 0})
        self.assertEqual(m["detection"]["hand"], {"tp": 0, "fp": 4, "fn": 0})

    def test_wilson_interval(self):
        w = wilson(8, 10)
        self.assertEqual(w["rate"], 0.8)
        self.assertEqual(w["ci95"], [0.4902, 0.9433])
        self.assertIsNone(wilson(0, 0)["rate"])
        self.assertEqual(wilson(0, 30)["ci95"][0], 0.0)


class RealPhotoAugmentationTest(unittest.TestCase):
    """Mixing real photos labelled for one class must add labelled examples of the other."""

    def test_pasted_packets_avoid_hands_and_pasted_hands_hide_covered_packets(self):
        import cv2

        from checkmate.synth import paste_hands, paste_packages

        rng = np.random.default_rng(0)
        photo = np.full((300, 400, 3), 128, np.uint8)
        hand = (0.0, 0.0, 0.5, 1.0)
        _, packets = paste_packages(photo, rng, avoid=[hand], count=(3, 3))
        self.assertTrue(packets)
        for cls, cx, _, w, _ in packets:
            self.assertEqual(cls, PACKAGE)
            self.assertGreaterEqual(cx - w / 2, 0.5 - 1e-6)  # clear of the hand box
        crop = cv2.imencode(".jpg", np.full((120, 120, 3), 200, np.uint8))[1]
        tiny, huge = (0.9, 0.9, 0.92, 0.92), (0.0, 0.0, 1.0, 1.0)
        out, labels = paste_hands(photo, rng, [crop], [tiny, huge], count=(1, 1))
        self.assertEqual(out.shape, photo.shape)
        self.assertEqual(sum(c == HAND for c, *_ in labels), 1)
        # The whole-image packet stays mostly visible; every label is a normalized box.
        self.assertIn((PACKAGE, 0.5, 0.5, 1.0, 1.0), labels)
        for _, cx, cy, w, h in labels:
            self.assertTrue(0 <= cx <= 1 and 0 <= cy <= 1 and 0 < w <= 1 and 0 < h <= 1)


MODEL = Path(__file__).resolve().parent.parent / "models" / "checkmate-yolo11n.onnx"


@unittest.skipUnless(MODEL.is_file(), "trained detector not present (models/ is git-ignored)")
class LiveLoopTest(unittest.TestCase):
    def test_paced_file_reports_drops_latency_and_live_alerts(self):
        from checkmate.live import live
        from checkmate.synth import make_clip

        with tempfile.TemporaryDirectory() as tmp:
            clip = Path(tmp) / "clip"
            make_clip(clip, "pair_swap_fix", seed=12)
            stats = live(clip / "plan.json", clip / "clip.mp4", config.load(), quiet=True)
        # Throughput depends on the machine and its load; assert accounting invariants only.
        self.assertEqual(stats["captured"], stats["processed"] + stats["dropped"])
        self.assertGreater(stats["processed"], 0)
        self.assertIsNotNone(stats["latency_ms"]["p95"])
        self.assertGreaterEqual(stats["events"], 2)  # at least both scans were ingested live


class EndToEndTest(unittest.TestCase):
    """Simulated video -> oracle perception -> tracking -> binding -> ledger -> audit replay."""

    def test_simulated_pair_swap_is_flagged_corrected_and_auditable(self):
        from checkmate.pipeline import analyse
        from checkmate.run import audit
        from checkmate.synth import make_clip

        with tempfile.TemporaryDirectory() as tmp:
            clip = Path(tmp) / "clip"
            make_clip(clip, "pair_swap_fix", seed=3)
            out = Path(tmp) / "run"
            cfg = config.load().replace(detector={"kind": "oracle"})
            report, result = analyse(
                clip / "plan.json", clip / "clip.mp4", out, cfg, clip / "boxes.jsonl.gz"
            )
            states = sorted(d["state"] for d in result["decisions"])
            self.assertEqual(states, ["WRONG_THEN_CORRECTED"] * 2)
            self.assertEqual(report["final"]["status"], "verified")
            self.assertEqual(audit(out, clip / "clip.mp4")["frames"], report["frames"])
            self.assertEqual(report["input_kind"], "simulated video")


if __name__ == "__main__":
    unittest.main()
