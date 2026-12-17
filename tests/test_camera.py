"""Generated pixel fixtures exercise the interface. They are not captured data."""

import unittest

import cv2
import numpy as np

from checkmate.camera import Camera
from checkmate.ledger import Ledger, Scan

ZONES = {"A": (0.04, 0.06, 0.46, 0.62), "B": (0.54, 0.06, 0.96, 0.62)}
PAD = (0.33, 0.65, 0.67, 0.98)
BASE = np.full((360, 640, 3), 190, np.uint8)
for x in (24, 344):
    cv2.rectangle(BASE, (x, 19), (x + 272, 225), (50, 70, 60), 2)
SCANS = [Scan("1", "lime", "A"), Scan("2", "mint", "B")]


def packet(n):
    rng = np.random.default_rng(n)
    crop = np.full((56, 72, 3), (130, 28, 65), np.uint8)
    for x, y in rng.integers(4, 50, size=(18, 2)):
        cv2.circle(crop, (int(x), int(y)), int(rng.integers(1, 5)), (55, 145, 250), -1)
    cv2.putText(
        crop, str(n), (36, 41), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 250, 242), 2, cv2.LINE_AA
    )
    return crop


def pixels(*items, held=False):
    frame = BASE.copy()
    for n, x, y in items:
        frame[y - 28 : y + 28, x - 36 : x + 36] = packet(n)
        if held:
            cv2.rectangle(frame, (x - 49, y - 7), (x - 29, 359), (122, 161, 220), -1)
    return frame


class CameraTest(unittest.TestCase):
    def simulate(self, mode, frames):
        camera = Camera(BASE, ZONES, PAD, mode=mode)
        ledger = Ledger({"A": ["lime"], "B": ["mint"]}, ZONES)
        states = []
        for i, (frame, scans) in enumerate(frames):
            ms = i * 100
            observed, issues = camera.observe(ms, frame, scans)
            states.append(ledger.step(ms, observed, scans, issues))
        return ledger.events, states

    def test_spatial_swap_and_correction_from_pixels(self):
        frames = [(pixels((1, 320, 290)), SCANS[:1])]
        frames += [(pixels((1, 320 + 32 * i, 290 - 34 * i)), []) for i in range(1, 6)]
        frames += [(pixels((1, 480, 120)), [])] * 6
        frames += [(pixels((1, 480 - 32 * i, 120 + 34 * i)), []) for i in range(1, 6)]
        frames += [(pixels((1, 320, 290)), [])] * 2
        frames += [(pixels((1, 320 - 32 * i, 290 - 34 * i)), []) for i in range(1, 6)]
        frames += [(pixels((1, 160, 120)), [])] * 6
        events, states = self.simulate("spatial", frames)
        self.assertEqual(
            [e["kind"] for e in events if e["kind"] != "uncertain"],
            ["scan", "place", "wrong_bag", "remove", "place", "corrected"],
        )
        self.assertEqual(states[10]["warnings"][0]["bag"], "B")
        self.assertEqual(states[-1]["contents"]["A"], ["lime"])

    def test_printed_surface_tracked_while_held_only_counts_after_withdrawal(self):
        frames = [(pixels((1, 320, 290)), SCANS[:1])]
        frames += [(pixels((1, 320 + 32 * i, 290 - 34 * i), held=True), []) for i in range(1, 6)]
        frames += [(pixels((1, 480, 120), held=True), [])] * 7
        frames += [(pixels((1, 480, 120)), [])] * 7
        events, states = self.simulate("appearance", frames)
        self.assertTrue(all(not s["warnings"] for s in states[:13]))
        self.assertEqual([e["ms"] for e in events if e["kind"] == "wrong_bag"], [1700])
        self.assertEqual(states[-1]["contents"]["B"], ["lime"])

    def test_unscanned_stationary_packet_blocks_apparent_completion(self):
        for mode in ("spatial", "appearance"):
            with self.subTest(mode):
                frames = [(pixels((1, 320, 290)), SCANS[:1])]
                frames += [(pixels((1, 320 - 32 * i, 290 - 34 * i)), []) for i in range(1, 6)]
                frames += [(pixels((1, 160, 120)), [])] * 6
                frames += [(pixels((1, 160, 120), (2, 320, 290)), SCANS[1:])]
                frames += [
                    (pixels((1, 160, 120), (2, 320 + 32 * i, 290 - 34 * i)), [])
                    for i in range(1, 6)
                ]
                frames += [(pixels((1, 160, 120), (2, 480, 120)), [])] * 6
                frames += [(pixels((1, 160, 120), (2, 480, 120), (3, 235, 180)), [])] * 7
                _, states = self.simulate(mode, frames)
                self.assertEqual(states[-8]["status"], "verified")
                self.assertEqual(states[-1]["status"], "uncertain")
                self.assertIn("unscanned", states[-1]["reviews"][0]["reason"])
                self.assertFalse(states[-1]["warnings"])

    def test_local_movie_to_event_log_uses_video_time(self):
        import json
        import tempfile
        from pathlib import Path

        from checkmate.run import audit, video

        frames = [BASE] * 12 + [pixels((1, 320, 290))] * 3
        frames.extend(pixels((1, 320 + 32 * i, 290 - 34 * i), held=True) for i in range(1, 6))
        frames.extend([pixels((1, 480, 120))] * 9)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "simulated.avi"
            writer = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"MJPG"), 10, (640, 360))
            for frame in frames:
                writer.write(
                    cv2.putText(frame.copy(), "SIMULATED", (5, 14), 0, 0.4, (10, 10, 10), 1)
                )
            writer.release()
            from checkmate.prepare import prepare

            recording = root / "intake"
            prepare(src, recording, "pilot", "swap", "dev", pair=True)
            plan = json.loads((recording / "plan.json").read_text())
            self.assertEqual(plan["scans"], [])
            self.assertEqual(plan["orders"], {"A": ["P1"], "B": ["P4"]})
            self.assertTrue((recording / "regions.jpg").is_file())
            self.assertEqual(len((recording / "timing.csv").read_text().splitlines()), 30)
            with self.assertRaises(FileExistsError):
                prepare(src, recording, "pilot", "swap", "dev", pair=True)
            example = Path(__file__).resolve().parents[1] / "examples" / "swap.json"
            feed = json.loads(example.read_text())
            feed["scans"] = [{"ms": 1200, "unit": "1", "sku": "lime", "target": "A"}]
            path = root / "input.json"
            path.write_text(json.dumps(feed))
            run = root / "result"
            result = video(path, src, run, "appearance")
            self.assertEqual(result["frames"], len(frames))
            self.assertEqual(result["input_kind"], "simulated video")
            self.assertEqual(result["final"]["warnings"][0]["ms"], 2400)
            self.assertEqual(audit(run)["final"]["ms"], 2800)
            import av

            from checkmate.render import render

            result_path = root / "evidence.mp4"
            render(run, src, result_path)
            with av.open(str(result_path)) as clip:
                self.assertEqual(len(clip.streams.audio), 0)
                times = [round(f.time * 1000) for f in clip.decode(video=0)]
                self.assertEqual(times, list(range(0, 2900, 100)))
            with self.assertRaises(FileExistsError):
                render(run, src, result_path)
            with self.assertRaises(ValueError):
                render(run, path, root / "wrong.mp4")

    def test_turning_a_printed_packet_does_not_break_its_visible_path(self):
        frames = [(pixels((1, 320, 290)), SCANS[:1])]
        for i in range(1, 14):
            phase = min(i / 6, 1)
            x, y = round(320 + phase * 160), round(290 - phase * 170)
            frame = pixels((1, x, y))
            warp = cv2.getRotationMatrix2D((x, y), phase * 44, 1)
            crop = cv2.warpAffine(frame, warp, (640, 360), borderValue=(190, 190, 190))
            # Only the package is turned. The camera and box rims are fixed.
            raw = BASE.copy()
            raw[y - 48 : y + 48, x - 48 : x + 48] = crop[y - 48 : y + 48, x - 48 : x + 48]
            frames.append((raw, []))
        _, states = self.simulate("appearance", frames)
        self.assertEqual(states[-1]["contents"]["B"], ["lime"])
        self.assertEqual(states[-1]["warnings"][0]["kind"], "wrong_bag")

    def test_a_bumped_camera_invalidates_the_fixed_bag_coordinates(self):
        frames = [(pixels((1, 320, 290)), SCANS[:1])]
        frames += [(pixels((1, 320 + 32 * i, 290 - 34 * i)), []) for i in range(1, 6)]
        # The boxes and the packet shift together before the release can be verified.
        moved = np.roll(pixels((1, 480, 120)), 25, axis=1)
        frames += [(moved, [])] * 10
        events, states = self.simulate("appearance", frames)
        self.assertEqual(states[-1]["status"], "uncertain")
        self.assertIn("alignment", str(states[-1]["reviews"]))
        self.assertFalse(any(e["kind"] == "place" for e in events))

    def test_variable_presentation_times_survive_audit_and_render(self):
        import json
        import tempfile
        from fractions import Fraction
        from pathlib import Path

        import av

        from checkmate.render import render
        from checkmate.run import audit, video

        times = [
            0,
            110,
            191,
            301,
            385,
            502,
            601,
            730,
            805,
            899,
            951,
            1000,
            1120,
            1200,
            1300,
            1399,
            1460,
            1521,
            1600,
            1685,
            1790,
            1880,
            1970,
            2040,
            2110,
            2200,
            2310,
            2420,
            2530,
            2610,
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "simulated-irregular.mov"
            with av.open(str(src), "w") as movie:
                stream = movie.add_stream("libx264", rate=10)
                stream.width, stream.height = 640, 360
                stream.pix_fmt = "yuv420p"
                stream.codec_context.time_base = Fraction(1, 1000)
                for ms in times:
                    progress = max(0, min((ms - 1300) / 600, 1))
                    image = (
                        BASE.copy()
                        if ms < 1000
                        else pixels((1, round(320 + progress * 160), round(290 - progress * 170)))
                    )
                    cv2.putText(image, "SIMULATED", (5, 14), 0, 0.4, (10, 10, 10), 1)
                    frame = av.VideoFrame.from_ndarray(image, format="bgr24")
                    frame.pts = ms
                    frame.time_base = Fraction(1, 1000)
                    movie.mux(stream.encode(frame))
                movie.mux(stream.encode())
            template = Path(__file__).resolve().parents[1] / "examples" / "swap.json"
            plan = json.loads(template.read_text())
            plan["scans"] = plan["scans"][:1]
            plan["scans"][0]["ms"] = 1051
            sidecar = root / "manifest.json"
            sidecar.write_text(json.dumps(plan))
            out = root / "output"
            result = video(sidecar, src, out)
            self.assertEqual(result["alignment_anchors"], ["A", "B"])
            self.assertEqual(result["events"][0]["ms"], 1120)
            self.assertEqual(audit(out, src)["final"]["ms"], times[-1])
            destination = root / "evidence.mp4"
            render(out, src, destination)
            with av.open(str(destination)) as marked:
                self.assertEqual([round(f.time * 1000) for f in marked.decode(video=0)], times)
