"""Fixed-camera observations. No order targets, event labels or future frames drive tracking."""

from dataclasses import dataclass
from math import dist

import cv2
import numpy as np

from .ledger import DWELL_MS, MAX_GAP_MS, Box, Issue, Observation, check_box, overlap


def center(box):
    x, y, r, b = box
    return ((x + r) / 2, (y + b) / 2)


def contains(outer, point):
    x, y, r, b = outer
    return x < point[0] < r and y < point[1] < b


def area(box):
    x, y, r, b = box
    return (r - x) * (b - y)


def components(mask):
    h, w = mask.shape
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    boxes = []
    for left, top, width, height, n in stats[1:].tolist():
        if n < 0.0015 * w * h or min(width, height) < 10:
            continue
        boxes.append((left / w, top / h, (left + width) / w, (top + height) / h))
    return boxes


@dataclass
class Track:
    unit: str
    start: Box
    box: Box
    last_ms: int

    def plausible(self, box, ms, registered=False):
        # Gate sharp jumps. Elapsed time is measured from the last actual observation.
        # Rotated rectangles have larger axis-aligned boxes. The registration already checked scale.
        return (registered or 0.55 < area(box) / area(self.start) < 1.72) and dist(
            center(box), center(self.box)
        ) < 0.035 + min(250, ms - self.last_ms) * 0.0017


class PrintMatch:
    """One scan-pad crop registered by local features. A box is never extrapolated."""

    def __init__(self, box, features, scale):
        points, descriptors = features
        self.scale = scale
        x, y, r, b = np.array(box) * scale
        self.outline = np.float32([[x, y], [r, y], [r, b], [x, b]])
        inside = (points[:, 0] > x) & (points[:, 0] < r) & (points[:, 1] > y) & (points[:, 1] < b)
        self.points = points[inside]
        self.descriptors = descriptors[inside]

    def locate(self, features):
        points, desc = features
        if len(desc) < 2 or len(self.descriptors) < 5:
            return None
        pairs = cv2.BFMatcher().knnMatch(self.descriptors, desc, k=2)
        strong = [a for a, b in pairs if a.distance < 0.75 * b.distance]
        if len(strong) < 5:
            return None
        before = self.points[[a.queryIdx for a in strong]]
        after = points[[a.trainIdx for a in strong]]
        matrix, good = cv2.estimateAffinePartial2D(
            before, after, method=cv2.RANSAC, ransacReprojThreshold=3, maxIters=250
        )
        if matrix is None or good.sum() < 5 or good.mean() < 0.55:
            return None
        # Text concentrated in a single corner gives a fragile transform.
        supported = before[good.ravel().astype(bool)]
        if np.any(np.ptp(supported, axis=0) < 0.18 * np.ptp(self.outline, axis=0)):
            return None
        if not 0.70 < np.linalg.norm(matrix[:, 0]) < 1.40:
            return None
        corners = cv2.transform(self.outline[None], matrix)[0]
        box = tuple((np.r_[corners.min(axis=0), corners.max(axis=0)] / self.scale).tolist())
        if min(box) < 0 or max(box) > 1:
            return None
        return box, round(float(good.mean()), 3)


def features(detector, image, mask):
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    points, descriptors = detector.detectAndCompute(grey, mask)
    if descriptors is None:
        return np.empty((0, 2), np.float32), np.empty((0, 128), np.float32)
    return np.float32([p.pt for p in points]), descriptors


class Alignment:
    """Check fixed edges near each rim. Featureless regions have no usable visual anchor."""

    def __init__(self, empty, zones):
        h, w = empty.shape[:2]
        edge = self._edges(empty)
        self.anchors = {}
        for bag, (x, y, r, b) in zones.items():
            belt = np.zeros_like(edge)
            cv2.rectangle(
                belt,
                (round(x * w), round(y * h)),
                (round(r * w), round(b * h)),
                255,
                thickness=max(8, round(0.06 * h)),
            )
            points = np.nonzero(edge & belt)
            if len(points[0]) >= 0.5 * ((r - x) * w + (b - y) * h):
                self.anchors[bag] = points
        self.invalid_since = None
        self.stopped = False

    @staticmethod
    def _edges(frame):
        return cv2.Canny(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 60, 140)

    def check(self, ms, frame):
        if not self.anchors:
            return None
        edges = cv2.dilate(self._edges(frame), None, iterations=2)
        shifted = any(
            np.count_nonzero(edges[points]) < 0.62 * len(points[0])
            for points in self.anchors.values()
        )
        if not shifted and not self.stopped:
            self.invalid_since = None
            return None
        if self.invalid_since is None:
            self.invalid_since = ms
        self.stopped |= ms - self.invalid_since >= DWELL_MS
        return Issue("camera", "check camera and box alignment", self.stopped)


class Camera:
    def __init__(self, empty, zones, pad, mode="spatial"):
        check_box(pad)
        if any(overlap(zone, pad) for zone in zones.values()):
            raise ValueError("the scan area must be outside both bags")
        if mode not in ("spatial", "appearance"):
            raise ValueError("unknown tracker")
        self.empty, self.zones, self.pad, self.mode = empty.copy(), zones, pad, mode
        self.alignment = Alignment(empty, zones)
        self.tracks = {}
        self.registered = set()
        self.prints = {}
        self.unmatched = {}
        self.sift = cv2.SIFT_create(nfeatures=1400, contrastThreshold=0.026)
        self.scale = np.array([empty.shape[1], empty.shape[0]] * 2)
        self.kernel = np.ones((3, 3), np.uint8)

    def _mask(self, frame):
        diff = cv2.absdiff(frame, self.empty)
        changed = (diff.max(axis=2) > 35).astype(np.uint8)
        opened = cv2.morphologyEx(changed, cv2.MORPH_OPEN, self.kernel)
        return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, self.kernel, iterations=2)

    def _unexplained(self, ms, boxes, observations):
        issues = []
        for bag, zone in self.zones.items():
            unclaimed = [
                b
                for b in boxes
                if overlap(b, zone) > 0.15
                and not any(
                    overlap(b, obs.box) > 0.65 and (not obs.clear or area(b) < 1.35 * area(obs.box))
                    for obs in observations
                )
            ]
            old = self.unmatched.pop(bag, None)
            if not unclaimed:
                continue
            key = f"scene-{bag}"
            settled = [b for b in unclaimed if overlap(b, zone) > 0.98]
            if settled:
                box = max(settled, key=area)
                stable = (
                    old
                    and ms - old[2] <= MAX_GAP_MS
                    and dist(center(box), center(old[0])) < 0.018
                    and 0.8 < area(box) / area(old[0]) < 1.25
                )
                since = old[1] if stable else ms
                self.unmatched[bag] = (old[0] if stable else box, since, ms)
                if ms - since >= DWELL_MS:
                    issues.append(Issue(key, f"possible unscanned item in {bag}", True))
                    continue
            issues.append(Issue(key, f"unexplained movement at {bag}"))
        return issues

    def observe(self, ms, frame, scans=()):
        if frame.shape != self.empty.shape:
            raise ValueError("camera resolution changed")
        problem = self.alignment.check(ms, frame)
        if problem:
            return [], [problem]
        mask = self._mask(frame)
        boxes = components(mask)
        fresh = sorted({s.unit for s in scans} - self.registered)
        self.registered.update(fresh)
        anchors = [
            b
            for b in boxes
            if contains(self.pad, center(b))
            and overlap(self.pad, b) >= 0.95
            and area(b) < 0.85 * area(self.pad)
        ]
        descriptor = features(self.sift, frame, mask) if self.mode == "appearance" else None
        if len(fresh) == 1 and len(anchors) == 1:
            unit = fresh[0]
            self.tracks[unit] = Track(unit, anchors[0], anchors[0], ms)
            if descriptor is not None:
                self.prints[unit] = PrintMatch(anchors[0], descriptor, self.scale)
        observations = []
        for track in self.tracks.values():
            if descriptor is not None:
                found = self.prints[track.unit].locate(descriptor)
                if not found:
                    continue
                box, quality = found
                if not track.plausible(box, ms, registered=True):
                    continue
                # A connected protrusion (hand, another packet) blocks release.
                clear = any(
                    overlap(b, box) > 0.85 and 0.65 < area(b) / area(box) < 1.25 for b in boxes
                )
                observation = Observation(track.unit, box, clear, quality)
            else:
                options = sorted(
                    (dist(center(b), center(track.box)), b) for b in boxes if track.plausible(b, ms)
                )
                if not options or (len(options) > 1 and options[1][0] - options[0][0] < 0.025):
                    continue
                _, box = options[0]
                observation = Observation(track.unit, box, True)
            observations.append(observation)
            track.box, track.last_ms = box, ms
        return observations, self._unexplained(ms, boxes, observations)
