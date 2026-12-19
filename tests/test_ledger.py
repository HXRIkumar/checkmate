import unittest

from checkmate.ledger import Ledger, Observation, Scan, scan_only

ORDERS = {"A": ["lime"], "B": ["mint"]}
SCANS = [Scan("u1", "lime", "A"), Scan("u2", "mint", "B")]
ZONES = {"A": (0.05, 0.05, 0.46, 0.60), "B": (0.54, 0.05, 0.95, 0.60)}
TABLE, A, B = (0.5, 0.8), (0.26, 0.32), (0.74, 0.32)


def seen(unit, center, clear=True):
    x, y = center
    return Observation(unit, (x - 0.04, y - 0.06, x + 0.04, y + 0.06), clear)


def pair(one, two, clear=True):
    return [seen("u1", one, clear), seen("u2", two, clear)]


class Packing(unittest.TestCase):
    def setUp(self):
        self.ledger = Ledger(ORDERS, ZONES)

    def test_equal_counts_swap_passes_scans_but_names_both_fixes(self):
        self.assertTrue(scan_only(ORDERS, SCANS)["matches"])
        self.ledger.step(0, pair((0.40, 0.8), (0.60, 0.8)), SCANS)
        for ms in range(100, 601, 100):
            state = self.ledger.step(ms, pair(B, A))
        self.assertEqual(state["contents"], {"A": ["mint"], "B": ["lime"]})
        self.assertEqual(
            [(w["sku"], w["bag"], w["target"]) for w in state["warnings"]],
            [("lime", "B", "A"), ("mint", "A", "B")],
        )
        self.assertEqual(state["status"], "fix")
        self.assertEqual(sum(e["kind"] == "wrong_bag" for e in self.ledger.events), 2)

    def test_remove_then_replace_needs_fresh_evidence_before_clearing(self):
        self.ledger.step(0, pair((0.40, 0.8), (0.60, 0.8)), SCANS)
        for ms in range(100, 701, 100):
            self.ledger.step(ms, pair(B, (0.62, 0.35)))
        for ms in (800, 900, 1000):
            moved = self.ledger.step(ms, pair(TABLE, (0.62, 0.35)))
        self.assertEqual(moved["contents"]["B"], ["mint"])
        self.assertEqual(len(moved["warnings"]), 1)
        self.assertEqual(moved["warnings"][0]["action"], "place")
        for ms in range(1100, 1500, 100):
            self.assertEqual(self.ledger.step(ms, pair(A, (0.62, 0.35)))["status"], "fix")
        fixed = self.ledger.step(1500, pair(A, (0.62, 0.35)))
        self.assertEqual(fixed["warnings"], [])
        self.assertEqual(fixed["status"], "verified")
        self.assertEqual(
            [e["kind"] for e in self.ledger.events if e["unit"] == "u1"],
            ["scan", "place", "wrong_bag", "remove", "place", "corrected"],
        )

    def test_hidden_handoff_or_camera_gap_does_not_invent_a_destination(self):
        for missing in ("explicit", "timeout"):
            with self.subTest(missing):
                ledger = Ledger(ORDERS, ZONES)
                ledger.step(0, pair((0.40, 0.8), (0.60, 0.8)), SCANS)
                if missing == "explicit":
                    for ms in range(100, 801, 100):
                        ledger.step(ms, [])
                for ms in range(900, 1801, 100):
                    state = ledger.step(ms, pair(B, A))
                self.assertEqual(state["warnings"], [])
                self.assertEqual(state["contents"], {"A": [], "B": []})
                self.assertEqual(state["status"], "uncertain")
                self.assertEqual(len(state["reviews"]), 2)
                self.assertTrue(all(e["kind"] != "place" for e in ledger.events))
                # A new visible pickup and uninterrupted motion can resolve the gap.
                ledger.step(1900, pair((0.40, 0.8), (0.60, 0.8)))
                for ms in range(2000, 2501, 100):
                    state = ledger.step(ms, pair(A, B))
                self.assertEqual(state["status"], "verified")
                fresh = ledger.step(2600, [seen("u1", A)])
                self.assertEqual(fresh["status"], "uncertain")
                self.assertEqual(fresh["contents"]["B"], [])
                self.assertEqual(fresh["last_known"]["u2"], "B")

    def test_scan_retry_is_idempotent_and_reused_id_is_rejected(self):
        self.assertTrue(scan_only(ORDERS, [*SCANS, SCANS[0]])["matches"])
        self.ledger.step(0, pair((0.40, 0.8), (0.60, 0.8)), SCANS)
        for ms in range(100, 601, 100):
            state = self.ledger.step(ms, pair(A, B), SCANS if ms == 400 else [])
        self.assertEqual(state["status"], "verified")
        self.assertEqual(len([e for e in self.ledger.events if e["kind"] == "scan"]), 2)
        with self.assertRaises(ValueError):
            self.ledger.step(700, pair(A, B), [Scan("u1", "mint", "B")])
        with self.assertRaises(ValueError):
            self.ledger.step(500, pair(A, B))

    def test_second_unit_is_not_a_scan_retry_and_must_be_returned(self):
        all_scans = [*SCANS, Scan("u3", "lime", "A")]
        self.assertEqual(scan_only(ORDERS, all_scans)["extra"], [("A", "lime")])
        self.ledger.step(0, [*pair((0.3, 0.8), (0.7, 0.8)), seen("u3", TABLE)], all_scans)
        for ms in range(100, 701, 100):
            state = self.ledger.step(ms, [*pair(A, B), seen("u3", (0.39, 0.33))])
        self.assertEqual(state["contents"]["A"], ["lime", "lime"])
        self.assertEqual(state["warnings"][0]["kind"], "extra")
        self.assertEqual(state["warnings"][0]["action"], "return")
        state = self.ledger.step(800, [*pair(A, B), seen("u3", TABLE, False)])
        self.assertEqual(state["status"], "fix")
        for ms in range(900, 1401, 100):
            state = self.ledger.step(ms, [*pair(A, B), seen("u3", TABLE)])
        self.assertEqual(state["status"], "verified")
        self.assertEqual(state["contents"]["A"], ["lime"])
        self.assertEqual(state["warnings"], [])

    def test_two_indistinguishable_tracks_require_a_check(self):
        self.ledger.step(0, pair((0.4, 0.8), (0.6, 0.8)), SCANS)
        for ms in range(100, 701, 100):
            together = self.ledger.step(ms, pair(A, A))
        self.assertEqual(together["status"], "uncertain")
        self.assertEqual(together["contents"]["A"], [])
        self.assertEqual(together["warnings"], [])
        self.assertEqual({r["unit"] for r in together["reviews"]}, {"u1", "u2"})
        self.assertEqual(self.ledger.step(800, pair(A, B))["status"], "uncertain")

    def test_short_detector_dropouts_are_bridged_only_when_enabled(self):
        path = [TABLE, (0.5, 0.55), None, None, (0.6, 0.45), None, *[B] * 15]
        for bridge, expect in ((0, []), (220, ["place", "wrong_bag"])):
            ledger = Ledger(ORDERS, ZONES, bridge_ms=bridge)
            ledger.step(0, [seen("u1", TABLE)], SCANS[:1])
            for i, where in enumerate(path, start=1):
                ledger.step(i * 33, [seen("u1", where)] if where else [])
            kinds = [e["kind"] for e in ledger.events if e["kind"] in ("place", "wrong_bag")]
            self.assertEqual(kinds, expect, f"bridge_ms={bridge}")

    def test_a_gap_longer_than_the_bridge_still_breaks_the_path(self):
        ledger = Ledger(ORDERS, ZONES, bridge_ms=220)
        ledger.step(0, [seen("u1", TABLE)], SCANS[:1])
        ledger.step(100, [seen("u1", (0.5, 0.55))])
        ledger.step(400, [])  # 300 ms without the packet
        for ms in range(433, 1300, 33):
            state = ledger.step(ms, [seen("u1", B)])
        self.assertFalse([e for e in ledger.events if e["kind"] == "place"])
        self.assertEqual(state["reviews"], [{"unit": "u1", "reason": "path lost"}])
        with self.assertRaises(ValueError):
            Ledger(ORDERS, ZONES, bridge_ms=500)

    def test_overlap_limit_is_original_by_default_and_raisable_for_per_packet_detections(self):
        near_b = (B[0] + 0.035, B[1])  # boxes overlap ~56% of the smaller box
        for limit, ambiguous in ((0.30, True), (0.80, False)):
            ledger = Ledger(ORDERS, ZONES, ambiguous_overlap=limit)
            ledger.step(0, pair((0.4, 0.8), (0.6, 0.8)), SCANS)
            for ms in range(100, 701, 100):
                state = ledger.step(ms, pair(near_b, B))
            reasons = {r["reason"] for r in state["reviews"]}
            self.assertEqual("multiple or overlapping items" in reasons, ambiguous, limit)
        self.assertEqual(Ledger(ORDERS, ZONES).ambiguous_overlap, 0.30)
        with self.assertRaises(ValueError):
            Ledger(ORDERS, ZONES, ambiguous_overlap=0.99)

    def test_inferred_carry_links_identity_but_never_places_or_removes(self):
        def carried(where):
            return Observation(
                "u1",
                (where[0] - 0.05, where[1] - 0.06, where[0] + 0.05, where[1] + 0.08),
                False,
                1.0,
                inferred=True,
            )

        path = [("seen", TABLE), ("seen", (0.5, 0.6))] + [("hand", (0.6, 0.5))] * 18
        path += [("seen", B)] * 15
        for carry_ms, expect in ((0, []), (2500, ["carry", "place", "wrong_bag"])):
            ledger = Ledger(ORDERS, ZONES, bridge_ms=220, carry_ms=carry_ms)
            ledger.step(0, [seen("u1", TABLE)], SCANS[:1])
            for i, (kind, where) in enumerate(path, start=1):
                obs = seen("u1", where) if kind == "seen" else carried(where)
                ledger.step(i * 33, [obs])
            kinds = [
                e["kind"] for e in ledger.events if e["kind"] in ("carry", "place", "wrong_bag")
            ]
            self.assertEqual(kinds, expect, carry_ms)
        # A unit already in a bag, carried out of sight and seen in the other bag: no removal
        # was observed, so the move cannot count as a correction.
        ledger = Ledger(ORDERS, ZONES, bridge_ms=220, carry_ms=2500)
        ledger.step(0, [seen("u1", TABLE)], SCANS[:1])
        for ms in range(33, 700, 33):
            ledger.step(ms, [seen("u1", B)])
        ledger.step(733, [carried((0.6, 0.3))])
        for ms in range(766, 1500, 33):
            state = ledger.step(ms, [seen("u1", A)])
        self.assertNotIn("remove", [e["kind"] for e in ledger.events])
        self.assertIn({"unit": "u1", "reason": "removal unconfirmed"}, state["reviews"])

    def test_product_recognition_relinks_a_broken_path_but_placement_needs_dwell(self):
        def known(where):
            box = seen("u1", where).box
            return Observation("u1", box, True, identified=True)

        for identified, expect in ((False, []), (True, ["identified", "place", "wrong_bag"])):
            ledger = Ledger(ORDERS, ZONES, bridge_ms=220, carry_ms=2500)
            ledger.step(0, [seen("u1", TABLE)], SCANS[:1])
            for ms in range(33, 400, 33):
                ledger.step(ms, [seen("u1", TABLE)])
            # 1.2 s without any sight of the packet: far beyond the bridge, the path is broken.
            for ms in range(1600, 1700, 33):
                ledger.step(ms, [known(B) if identified else seen("u1", B)])
            self.assertNotIn("place", [e["kind"] for e in ledger.events])  # no dwell yet
            for ms in range(1733, 2600, 33):
                ledger.step(ms, [known(B) if identified else seen("u1", B)])
            kinds = [
                e["kind"] for e in ledger.events if e["kind"] in ("identified", "place", "wrong_bag")
            ]
            self.assertEqual(kinds, expect, identified)

    def test_product_recognised_in_the_other_bag_has_left_the_first(self):
        ledger = Ledger(ORDERS, ZONES, bridge_ms=220, carry_ms=2500)
        ledger.step(0, [seen("u1", TABLE)], SCANS[:1])
        for ms in range(33, 700, 33):
            ledger.step(ms, [seen("u1", B)])
        for ms in range(1700, 2600, 33):
            x, y = A
            box = (x - 0.04, y - 0.06, x + 0.04, y + 0.06)
            state = ledger.step(ms, [Observation("u1", box, True, identified=True)])
        moves = [(e["kind"], e["bag"]) for e in ledger.events if e["kind"] in ("remove", "place")]
        self.assertEqual(moves, [("place", "B"), ("remove", "B"), ("place", "A")])
        self.assertIn("corrected", [e["kind"] for e in ledger.events])
        self.assertEqual(state["reviews"], [])

    def test_a_zone_on_the_frame_border_has_no_rim_there(self):
        edge = {"A": (0.0, 0.0, 0.47, 0.48), "B": (0.555, 0.0, 1.0, 0.48)}
        self.assertEqual(Observation("u1", (0.0, 0.0, 0.08, 0.2), True).region(edge), "A")
        self.assertEqual(Observation("u1", (0.9, 0.1, 1.0, 0.3), True).region(edge), "B")
        self.assertEqual(Observation("u1", (0.42, 0.1, 0.50, 0.3), True).region(edge), "rim")
        self.assertEqual(Observation("u1", (0.0, 0.5, 0.08, 0.6), True).region(edge), "table")

    def test_no_scan_or_unknown_sku_never_uses_next_expected_sku(self):
        for scans in ([], [Scan("object", "?", "A")]):
            ledger = Ledger(ORDERS, ZONES)
            ledger.step(0, [seen("object", TABLE)], scans)
            for ms in range(100, 701, 100):
                state = ledger.step(ms, [seen("object", A)])
            self.assertEqual(state["status"], "uncertain")
            self.assertEqual(state["contents"]["A"], [])
            self.assertEqual(state["warnings"], [])
            self.assertTrue(ledger.step(800, [])["reviews"])

    def test_hover_rim_or_moving_interior_never_proves_release(self):
        self.ledger.step(0, [seen("u1", TABLE)], SCANS[:1])
        for ms in range(100, 901, 100):
            state = self.ledger.step(ms, [seen("u1", B, False)])
        self.assertFalse(state["warnings"])
        for ms in range(1000, 1901, 100):
            state = self.ledger.step(ms, [seen("u1", (0.62 + (ms - 1000) / 4000, 0.33))])
        self.assertFalse(state["warnings"])
        for ms in range(2000, 2701, 100):
            state = self.ledger.step(ms, [seen("u1", (0.55, 0.33))])
        self.assertFalse(state["warnings"])
        self.assertEqual(state["status"], "uncertain")
        self.assertEqual(self.ledger.step(2800, [seen("u1", TABLE)])["status"], "packing")

    def test_bad_evidence_and_overlapping_bag_regions_are_rejected(self):
        with self.assertRaises(ValueError):
            Ledger(ORDERS, {"A": ZONES["A"], "B": ZONES["A"]})
        for box in [(0, 0, 0.1, float("nan")), (0.2, 0.2, 0.1, 0.1), (0, 0.2, 1.1, 0.8)]:
            with self.assertRaises(ValueError):
                Observation("u1", box, True)
        for quality in (-1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                Observation("u1", ZONES["A"], True, quality)
        with self.assertRaises(ValueError):
            Scan("u1", "lime", "C")
        with self.assertRaises(ValueError):
            Observation("u1", ZONES["A"], "false")

    def test_continuous_motion_is_not_a_stalled_release(self):
        self.ledger.step(0, [seen("u1", TABLE)], SCANS[:1])
        for ms in range(100, 1001, 100):
            sample = seen("u1", (0.5 + ms * 0.00025, 0.8 - ms * 0.00045), False)
            self.assertFalse(self.ledger.step(ms, [sample])["reviews"])
        for ms in range(1100, 1801, 100):
            state = self.ledger.step(ms, [sample])
        self.assertEqual(state["status"], "uncertain")
        self.assertEqual(state["warnings"], [])

    def test_crossing_directly_over_both_rims_can_verify_a_transfer(self):
        ledger = self.ledger
        ledger.step(0, [seen("u1", TABLE)], SCANS[:1])
        for ms in range(100, 701, 100):
            ledger.step(ms, [seen("u1", B)])
        for i, x in enumerate((0.59, 0.54, 0.50, 0.46, 0.42, 0.37, 0.31)):
            ledger.step(800 + 100 * i, [seen("u1", (x, 0.32), False)])
        for ms in range(1500, 2001, 100):
            state = ledger.step(ms, [seen("u1", A)])
        self.assertEqual(state["contents"]["A"], ["lime"])
        self.assertFalse(state["warnings"])
        self.assertEqual([e["kind"] for e in ledger.events][-3:], ["remove", "place", "corrected"])

    def test_loss_exactly_at_the_rim_is_not_bridged_by_small_elapsed_time(self):
        self.ledger.step(0, [seen("u1", TABLE)], SCANS[:1])
        self.ledger.step(100, [seen("u1", (0.62, 0.63), False)])
        self.ledger.step(160, [])
        for ms in range(220, 901, 80):
            state = self.ledger.step(ms, [seen("u1", B)])
        self.assertEqual(state["status"], "uncertain")
        self.assertFalse(state["warnings"])

    def test_return_to_same_bag_after_removal_is_counted_once(self):
        self.ledger.step(0, pair((0.40, 0.8), (0.60, 0.8)), SCANS)
        for ms in range(100, 601, 100):
            self.ledger.step(ms, pair(A, B))
        for ms in range(700, 1001, 100):
            self.ledger.step(ms, pair(TABLE, B))
        for ms in range(1100, 1901, 100):
            state = self.ledger.step(ms, pair(A, B))
        self.assertEqual(state["status"], "verified")
        self.assertEqual(state["contents"], ORDERS)
        self.assertEqual(
            [e["kind"] for e in self.ledger.events if e["unit"] == "u1"],
            ["scan", "place", "remove", "place"],
        )

    def test_hidden_removal_cannot_be_reported_as_observed_correction(self):
        self.ledger.step(0, [seen("u1", TABLE)], SCANS[:1])
        for ms in range(100, 701, 100):
            self.ledger.step(ms, [seen("u1", B)])
        for ms in range(800, 1201, 100):
            self.ledger.step(ms, [])
        for ms in (1300, 1400):
            self.ledger.step(ms, [seen("u1", TABLE)])
        for ms in range(1500, 2101, 100):
            state = self.ledger.step(ms, [seen("u1", A)])
        self.assertEqual(state["status"], "uncertain")
        self.assertTrue(state["warnings"])
        self.assertFalse(any(e["kind"] in ("remove", "corrected") for e in self.ledger.events))

    def test_all_twenty_equal_count_six_product_allocations(self):
        from itertools import combinations

        # No pixels or model outputs. Complete enumeration at the inventory layer.
        products = ["p1", "p2", "p3", "p4", "p5", "p6"]
        orders = {"A": products[:3], "B": products[3:]}
        scans = [
            Scan(product, product, "A" if i < 3 else "B") for i, product in enumerate(products)
        ]
        self.assertTrue(scan_only(orders, scans)["matches"])
        totals = [0, 0]
        for left in combinations(products, 3):
            with self.subTest(left=left):
                ledger = Ledger(orders, ZONES)
                ledger.step(
                    0, [seen(s.unit, (0.10 + 0.155 * i, 0.83)) for i, s in enumerate(scans)], scans
                )
                slots = {"A": iter([0.13, 0.26, 0.39]), "B": iter([0.61, 0.74, 0.87])}
                observations = []
                wanted = set()
                for scan in scans:
                    actual = "A" if scan.unit in left else "B"
                    observations.append(seen(scan.unit, (next(slots[actual]), 0.26)))
                    if actual != scan.target:
                        wanted.add((scan.sku, actual, scan.target))
                for ms in range(100, 701, 100):
                    state = ledger.step(ms, observations)
                got = {(w["sku"], w["bag"], w["target"]) for w in state["warnings"]}
                self.assertEqual(got, wanted)
                self.assertEqual(state["status"], "fix" if wanted else "verified")
                totals[0] += int(bool(got))
                totals[1] += len(got)
        self.assertEqual(totals, [19, 60])
