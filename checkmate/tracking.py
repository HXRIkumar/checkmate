"""ByteTrack-style multi-object tracking (Zhang et al. 2022) on millisecond timestamps.

A constant-velocity Kalman filter runs on (cx, cy, w/h, h) in normalized coordinates. The
transition uses the real elapsed time, counted in nominal 1/30 s frames, so velocities and
ByteTrack's noise weights keep their meaning at any or a variable frame rate.
"""

from collections import deque
from collections.abc import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from .schema import Detection, TrackState

FRAME_MS = 1000 / 30
W_POS, W_VEL = 1 / 20, 1 / 160
UNCONFIRMED_IOU = 0.3  # ByteTrack's cost gate 0.7 for tracks seen once
EPS = 1e-6


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU of N x 4 and M x 4 xyxy boxes."""
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    wh = np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2])
    inter = np.clip(wh, 0, None).prod(axis=2)
    area_a = np.clip(a[:, 2:] - a[:, :2], 0, None).prod(axis=1)
    area_b = np.clip(b[:, 2:] - b[:, :2], 0, None).prod(axis=1)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def _xyah(box):
    x, y, r, b = box
    h = max(b - y, EPS)
    return np.array([(x + r) / 2, (y + b) / 2, max(r - x, EPS) / h, h])


def _xyxy(mean):
    cx, cy, a, h = mean[:4]
    h = max(h, EPS)
    w = max(a, EPS) * h
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def _noise(h, pos, aspect, vel, vel_aspect):
    return np.square([pos * h, pos * h, aspect, pos * h, vel * h, vel * h, vel_aspect, vel * h])


class _Track:
    """Kalman state and bookkeeping for one object. Velocities are per nominal frame."""

    def __init__(self, track_id, det, ms, history, min_hits):
        z = _xyah(det.box)
        self.mean = np.r_[z, np.zeros(4)]
        self.cov = np.diag(_noise(z[3], 2 * W_POS, 1e-2, 10 * W_VEL, 1e-5))
        self.track_id, self.cls, self.start_ms = track_id, det.cls, ms
        self.hits = 0
        self.confirmed = self.lost = False
        self.history = deque(maxlen=history)
        self._observe(det, ms, min_hits)

    def _observe(self, det, ms, min_hits):
        self.box, self.score, self.last_ms = tuple(det.box), det.score, ms
        self.hits += 1
        self.matched = True
        self.confirmed = self.confirmed or self.hits >= min_hits
        self.history.append((ms, self.box))

    def predict(self, k):
        """Advance k nominal frames. Process noise variance grows linearly with elapsed time."""
        if self.lost:
            self.mean[7] = 0  # as ByteTrack: a lost track stops changing height
        q = _noise(max(self.mean[3], EPS), W_POS, 1e-2, W_VEL, 1e-5) * k
        # F = [[I, kI], [0, I]] applied in place: mean' = F mean, cov' = F cov F^T + Q.
        self.mean[:4] += k * self.mean[4:]
        self.cov[:4] += k * self.cov[4:]
        self.cov[:, :4] += k * self.cov[:, 4:]
        self.cov[np.diag_indices(8)] += q

    def correct(self, det, ms, min_hits):
        h = max(self.mean[3], EPS)
        s = self.cov[:4, :4] + np.diag(_noise(h, W_POS, 1e-1, 0, 0)[:4])
        gain = np.linalg.solve(s, self.cov[:4]).T
        self.mean = self.mean + gain @ (_xyah(det.box) - self.mean[:4])
        self.cov = self.cov - gain @ s @ gain.T
        self._observe(det, ms, min_hits)


class ByteTracker:
    """Confident boxes match every live track first; weak boxes only extend tracks seen last step."""

    def __init__(
        self,
        high=0.5,
        low=0.1,
        new_track=0.6,
        match_iou=0.2,
        second_iou=0.5,
        max_lost_ms=1000,
        min_hits=2,
        fuse_score=True,
        history=64,
    ):
        self.high, self.low, self.new_track = high, low, new_track
        self.match_iou, self.second_iou = match_iou, second_iou
        self.max_lost_ms, self.min_hits = max_lost_ms, min_hits
        self.fuse_score, self.history = fuse_score, history
        self.reset()

    def reset(self) -> None:
        self.tracks = []
        self.ms = None
        self.next_id = 1

    def update(self, ms: int, detections: Sequence[Detection]) -> list[TrackState]:
        if self.ms is not None and ms <= self.ms:
            raise ValueError("frame times must be strictly increasing milliseconds")
        k = 0 if self.ms is None else (ms - self.ms) / FRAME_MS
        self.ms = ms
        self.tracks = [t for t in self.tracks if ms - t.last_ms <= self.max_lost_ms]
        for t in self.tracks:
            t.predict(k)
            t.matched = False
        high = [d for d in detections if d.score >= self.high]
        low = [d for d in detections if self.low <= d.score < self.high]
        confirmed = [t for t in self.tracks if t.confirmed]
        tentative = [t for t in self.tracks if not t.confirmed]
        # Stage 1: confident boxes against confirmed tracks, including recently lost ones.
        rest, high = self._match(confirmed, high, self.match_iou, self.fuse_score)
        # Stage 2: weak boxes (partly occluded objects) only extend tracks matched last step.
        self._match([t for t in rest if not t.lost], low, self.second_iou, False)
        # Tracks seen once get the leftover confident boxes; one miss removes them.
        _, high = self._match(tentative, high, UNCONFIRMED_IOU, self.fuse_score)
        self.tracks = [t for t in self.tracks if t.matched or t.confirmed]
        for t in self.tracks:
            t.lost = not t.matched
        for d in high:
            if d.score >= self.new_track:
                self.tracks.append(_Track(self.next_id, d, ms, self.history, self.min_hits))
                self.next_id += 1
        # Creation order is ID order, and filtering keeps it.
        return [self._state(t) for t in self.tracks if t.confirmed]

    def _match(self, tracks, dets, min_sim, fuse):
        """Correct tracks matched within the same class; return unmatched tracks and detections."""
        if not tracks or not dets:
            return tracks, dets
        sim = iou_matrix([_xyxy(t.mean) for t in tracks], [d.box for d in dets])
        if fuse:
            sim *= np.array([d.score for d in dets])
        sim[np.array([t.cls for t in tracks])[:, None] != np.array([d.cls for d in dets])] = 0
        ok = (sim >= min_sim) & (sim > 0)
        rows, cols = linear_sum_assignment(np.where(ok, 1 - sim, 1e6))
        used = set()
        for r, c in zip(rows, cols, strict=True):
            if ok[r, c]:
                tracks[r].correct(dets[c], self.ms, self.min_hits)
                used.add(c)
        return [t for t in tracks if not t.matched], [
            d for j, d in enumerate(dets) if j not in used
        ]

    def _state(self, t):
        box = t.box if t.matched else tuple(float(v) for v in np.clip(_xyxy(t.mean), 0, 1))
        return TrackState(
            t.track_id,
            box,
            t.score,
            t.cls,
            t.hits,
            self.ms - t.start_ms,
            self.ms - t.last_ms,
            t.confirmed,
            t.matched,
            list(t.history),
        )
