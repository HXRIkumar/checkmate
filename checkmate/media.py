"""Decode local media on the presentation clock. No network or audio output."""

from pathlib import Path

import av
import cv2
import numpy as np

from .camera import Camera

CALIBRATION_MS = 800


def decode(path, max_width):
    if not Path(path).is_file():
        raise ValueError("a local video file is required")
    with av.open(str(Path(path).resolve())) as movie:
        if not movie.streams.video:
            raise ValueError("no video stream")
        stream = movie.streams.video[0]
        stream.thread_type = "AUTO"  # decode frames in parallel: same pixels, same order
        origin, previous = None, -1
        for frame in movie.decode(stream):
            if frame.pts is None:
                raise ValueError("frame lacks a presentation timestamp")
            pts = frame.pts * frame.time_base
            if origin is None:
                origin = pts
            ms = round((pts - origin) * 1000)
            if ms <= previous:
                raise ValueError("timestamps must increase at millisecond resolution")
            previous = ms
            rotation = frame.rotation
            if rotation % 90:
                raise ValueError("camera rotation must be a multiple of 90 degrees")
            width, height = frame.width, frame.height
            if rotation % 180:
                width, height = height, width
            if height > width:
                raise ValueError("use a landscape recording with the full table visible")
            scale = min(1.0, max_width / width)
            out_w, out_h = 2 * round(width * scale / 2), 2 * round(height * scale / 2)
            if rotation % 180:
                out_w, out_h = out_h, out_w
            image = frame.reformat(width=out_w, height=out_h, format="bgr24").to_ndarray()
            if rotation:
                image = np.ascontiguousarray(np.rot90(image, rotation // 90))
            yield ms, image


def observe_video(source, plan, settings):
    empty = []
    camera = None
    for ms, frame in decode(source, settings["max_width"]):
        if ms < CALIBRATION_MS:
            if len(empty) < 8 and (not empty or ms >= len(empty) * 100):
                empty.append(frame)
            yield ms, lambda due: ([], [])
            continue
        if camera is None:
            if len(empty) < 4:
                raise ValueError("need at least four frames of empty table in the first 800 ms")
            blank = np.mean(empty, axis=0).astype(np.uint8)
            if any((cv2.absdiff(f, blank).max(axis=2) > 35).mean() > 0.01 for f in empty):
                raise ValueError(
                    "background moved during calibration. Start with two still seconds"
                )
            settings["analysis_size"] = [blank.shape[1], blank.shape[0]]
            camera = Camera(blank, plan["zones"], plan["pad"], settings["tracker"])
            settings["alignment_anchors"] = sorted(camera.alignment.anchors)
            empty.clear()
        yield ms, lambda due, now=ms, image=frame, tracker=camera: tracker.observe(now, image, due)
    if camera is None:
        raise ValueError("recording is shorter than calibration")
