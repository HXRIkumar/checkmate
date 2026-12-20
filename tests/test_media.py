"""Decoding: threads may speed it up but never change a pixel or the order of frames."""

import hashlib
import tempfile
import unittest
from pathlib import Path

import av
import numpy as np

from checkmate.media import decode


class DecodeIdentityTest(unittest.TestCase):
    def test_decode_gives_the_pixels_of_a_single_threaded_reference(self):
        rng = np.random.default_rng(7)
        texture = rng.integers(0, 255, (360, 640, 3), np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clip.mp4"
            with av.open(str(path), "w") as out:
                stream = out.add_stream("libx264", rate=30)
                stream.width, stream.height, stream.pix_fmt = 640, 360, "yuv420p"
                for i in range(48):  # B-frames and a decoder delay longer than the thread count
                    image = np.roll(texture, 5 * i, axis=1)
                    out.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="bgr24")))
                out.mux(stream.encode())
            got = [(ms, hashlib.sha256(image).hexdigest()) for ms, image in decode(path, 320)]
            with av.open(str(path)) as movie:
                stream = movie.streams.video[0]
                stream.codec_context.thread_count = 1
                want = [
                    hashlib.sha256(
                        f.reformat(width=320, height=180, format="bgr24").to_ndarray()
                    ).hexdigest()
                    for f in movie.decode(stream)
                ]
        self.assertEqual(len(got), 48)
        self.assertEqual([ms for ms, _ in got], [round(i * 1000 / 30) for i in range(48)])
        self.assertEqual([digest for _, digest in got], want)


if __name__ == "__main__":
    unittest.main()
