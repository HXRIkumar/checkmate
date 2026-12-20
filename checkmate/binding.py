"""Scan-to-packet association: turns anonymous package tracks into the ledger's per-unit evidence.

Rules (deliberately conservative; the ledger downstream is stricter still):
  * A scan binds to a packet only if exactly one confirmed, detected package lies inside the scan
    area with no hand on it, within `scan_window_ms`. Otherwise the scan stays unassociated and
    is reported, never guessed.
  * A bound unit is observed only while its track is matched to a detection this frame. A coasting
    (predicted) box is never evidence. A hand covering the packet means release is not clear.
  * After a track is lost, a unit may be re-linked to a new track only when that pairing is
    mutually unique, spatially plausible and similar in appearance to the scan-time crop.
  * A packet that settles inside a bag with no scan behind it raises a persistent check.
"""

from collections import deque
from dataclasses import dataclass, field
from itertools import combinations
from math import dist

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .ledger import BAGS, DWELL_MS, STILL_RADIUS, Issue, Observation, overlap
from .schema import HAND, PACKAGE

GRACE_MS = 300
MISMATCH_MS = 400  # a track must show another product this long before its unit lets go of it
JUMP = 0.05  # a learned signature is recomputed once its track moved this far (normalized)
HANDOFF_MS = 1500  # how long a released packet may still be handed off from its carrier's trail


def signature(frame, box):
    """Hue-saturation histogram of a packet crop (illumination-tolerant colour layout)."""
    h, w = frame.shape[:2]
    # Use the central part of the box: rotated packets leave background in the box corners.
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    hw, hh = (box[2] - box[0]) * 0.32, (box[3] - box[1]) * 0.32
    x, y, r, b = (round(v) for v in ((cx - hw) * w, (cy - hh) * h, (cx + hw) * w, (cy + hh) * h))
    crop = frame[max(0, y) : max(y + 1, b), max(0, x) : max(x + 1, r)]
    if crop.size < 48:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [18, 8], [0, 180, 0, 256])
    return cv2.normalize(hist, None).flatten()


def similarity(a, b):
    if a is None or b is None:
        return 0.0
    return float(cv2.compareHist(a, b, cv2.HISTCMP_CORREL))


def gap(box, region):
    """Distance from the centre of `box` to the rectangle `region` (0 when inside it)."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    dx = max(region[0] - cx, 0.0, cx - region[2])
    dy = max(region[1] - cy, 0.0, cy - region[3])
    return (dx * dx + dy * dy) ** 0.5


def coverage(hand, box):
    """Fraction of the packet box covered by the hand box."""
    x, y, r, b = box
    u, v, s, t = hand
    inter = max(0, min(r, s) - max(x, u)) * max(0, min(b, t) - max(y, v))
    return inter / max(1e-9, (r - x) * (b - y))


@dataclass
class Unit:
    unit: str
    scan_ms: int
    track: int | None = None
    bound_ms: int | None = None
    sig: np.ndarray | None = field(default=None, repr=False)
    last: tuple | None = None
    last_ms: int | None = None
    failed: bool = False
    crossed: bool = False
    partners: set = field(default_factory=set, repr=False)
    doubt_since: int | None = None
    mismatch_since: int | None = None  # its track has looked like another product since
    confirmed: tuple | None = None  # last centre at which it was recognised as itself
    carrier: int | None = None
    trail: deque = field(default_factory=deque, repr=False)
    carried: deque = field(default_factory=deque, repr=False)  # (ms, hand box) while hidden


class Binder:
    def __init__(self, zones, pad, cfg, appearance=None, recognise=False, names=None):
        self.zones, self.pad, self.cfg = {k: tuple(v) for k, v in zones.items()}, tuple(pad), cfg
        # (signature, similarity): the colour histogram by default, or a learned embedding
        # (checkmate.appearance) whose thresholds are set in the same config section.
        self.signature, self.similarity = appearance or (signature, similarity)
        # A learned embedding costs milliseconds: keep one per track, refreshed every 400 ms.
        # The colour histogram is cheap and stays exactly per frame.
        self.refresh_ms = 0 if appearance is None else 400
        # With catalogue identity, a packet confidently recognised as its unit's product is
        # marked so; the ledger may then re-link it after a gap (see Observation.identified).
        self.recognise = recognise
        self.names = names  # catalogue product names, to say what an unscanned item looks like
        self.cache = {}
        self.first_seen = {}
        self.units = {}
        self.owner = {}
        self.unbound_seen = {}
        self.settled = {}
        self.reported = set()
        self.log = []

    def _note(self, ms, kind, unit=None, track=None, **extra):
        self.log.append({"ms": ms, "kind": kind, "unit": unit, "track": track, **extra})

    def _sig(self, ms, frame, t):
        """The track's signature, computed at most 400 ms ago and within JUMP of where it is now:
        a track that jumps onto another packet is looked at again at once."""
        cached = self.cache.get(t.track_id)
        # A jump is measured against the packet: half of a small dropper is a lot of movement.
        jump = min(JUMP, 0.5 * min(t.box[2] - t.box[0], t.box[3] - t.box[1]))
        if cached is None or ms - cached[0] >= self.refresh_ms or dist(t.center, cached[2]) > jump:
            cached = (ms, self.signature(frame, t.box), t.center)
            self.cache[t.track_id] = cached
        return cached[1]

    def _on_pad(self, t):
        return overlap(t.box, self.pad) >= self.cfg.pad_overlap

    def step(self, ms, frame, tracks, scans=()):
        cfg = self.cfg
        packages = {
            t.track_id: t
            for t in tracks
            if t.cls == PACKAGE and min(t.box[2] - t.box[0], t.box[3] - t.box[1]) > 1e-4
        }
        hand_tracks = {t.track_id: t for t in tracks if t.cls == HAND and t.matched}
        for tid in packages:
            self.first_seen.setdefault(tid, ms)
        hands = [t.box for t in hand_tracks.values()]
        live = set(packages)
        for tid in [t for t in self.owner if t not in live]:
            unit = self.units[self.owner.pop(tid)]
            unit.track = None
            self._note(ms, "track_lost", unit.unit, tid)
        for scan in scans:
            if scan.unit not in self.units:
                self.units[scan.unit] = Unit(scan.unit, ms)
        issues = []
        waiting = [u for u in self.units.values() if u.bound_ms is None and not u.failed]
        candidates = [
            t
            for tid, t in packages.items()
            if tid not in self.owner
            and t.matched
            and self._on_pad(t)
            and all(coverage(h, t.box) < cfg.hand_clear for h in hands)
        ]
        if len(waiting) == 1 and len(candidates) == 1:
            unit, t = waiting[0], candidates[0]
            unit.track, unit.bound_ms, unit.last, unit.last_ms = t.track_id, ms, t.center, ms
            unit.sig = self.signature(frame, t.box)
            self.owner[t.track_id] = unit.unit
            self._note(ms, "bind", unit.unit, t.track_id, box=list(t.box))
        for unit in waiting:
            if unit.bound_ms is None and ms - unit.scan_ms > cfg.scan_window_ms:
                unit.failed = True
                reason = (
                    "several packets on the scan area"
                    if len(candidates) > 1
                    else ("no isolated packet on the scan area")
                )
                self._note(ms, "scan_not_associated", unit.unit, reason=reason)
        for unit in self.units.values():
            if unit.failed:
                issues.append(Issue(unit.unit, "scan not associated", True))
        self._handoff(ms, frame, packages)
        self._rebind(ms, frame, packages)
        observations = []
        owned = {name: packages[tid] for tid, name in self.owner.items()}
        for a, b in combinations(owned, 2):
            # Include coasting tracks: a fully covered packet is exactly when identities swap.
            if overlap(owned[a].box, owned[b].box) >= 0.3:
                self.units[a].crossed = self.units[b].crossed = True
                self.units[a].partners.add(b)
                self.units[b].partners.add(a)
        seen = {name: t for name, t in owned.items() if t.matched}
        moving = {}
        for name, t in seen.items():
            trail = self.units[name].trail
            trail.append((ms, t.center))
            while len(trail) > 2 and ms - trail[1][0] >= 150:
                trail.popleft()
            moving[name] = dist(t.center, trail[0][1])
        hidden = set()
        for a, b in combinations(seen, 2):
            fast, slow = (a, b) if moving[a] >= moving[b] else (b, a)
            # Seen from above, a carried packet passing over a resting one occludes it. Report
            # the resting one as not visible instead of as an ambiguous overlap. "Resting" is
            # relative: a partly covered box jitters, so compare motions, not a fixed threshold.
            if (
                overlap(seen[a].box, seen[b].box) >= 0.3
                and moving[fast] > 0.02
                and moving[slow] < moving[fast] / 3
            ):
                hidden.add(slow)
        for name in hidden:
            self.units[name].crossed = True
            del seen[name]
        seen = self._repair(ms, frame, seen)
        for name, t in seen.items():
            unit = self.units[name]
            others = [o.box for n, o in seen.items() if n != name]
            touching = any(overlap(t.box, o) >= 0.3 for o in others)
            clear = all(coverage(h, t.box) < cfg.hand_clear for h in hands)
            if touching or name in hidden:
                unit.crossed = True
            elif unit.crossed and clear:
                # After two packets overlapped, the tracker's identities must be re-confirmed
                # against the scan-time appearance before the unit counts as itself again.
                score = self.similarity(unit.sig, self._sig(ms, frame, t))
                unit.crossed = score < cfg.verify_similarity
                self._note(
                    ms,
                    "identity_check",
                    name,
                    t.track_id,
                    similarity=round(score, 3),
                    passed=not unit.crossed,
                )
            doubtful = unit.crossed and not touching and clear
            if doubtful:
                unit.carrier = None  # never infer a carry for an unconfirmed identity
                unit.doubt_since = ms if unit.doubt_since is None else unit.doubt_since
                if ms - unit.doubt_since <= cfg.doubt_grace_ms:
                    # Identity unconfirmed: give no evidence for now (repair may still fix it).
                    continue
            else:
                unit.doubt_since = None
            # While packets touch, a crop may show the neighbour reaching into the box; the
            # catalogue check then runs only if the product it shows is not accounted for.
            check = self.recognise and (
                not touching or not self._accounted(ms, frame, t, packages, unit)
            )
            if check and self._shows_another(ms, frame, unit, t):
                continue
            if t.score < cfg.min_score:
                # A faint box (e.g. a packet under fingers) is weak evidence of position, not
                # evidence of a different identity: report "not visible", which the ledger may
                # bridge for a short gap, rather than "weak identity", which breaks the path.
                continue
            box = tuple(float(v) for v in t.box)
            identified = (
                self.recognise
                and not doubtful
                and self.similarity(unit.sig, self._sig(ms, frame, t)) >= cfg.rebind_similarity
            )
            if identified:
                unit.confirmed = self.cache[t.track_id][2]  # where it was actually recognised
            observations.append(
                Observation(name, box, clear, 0.4 if doubtful else 1.0, identified=identified)
            )
            unit.last, unit.last_ms = t.center, ms
            unit.carried.clear()
            cover = {tid: coverage(h.box, t.box) for tid, h in hand_tracks.items()}
            best = max(cover, key=cover.get, default=None)
            unit.carrier = best if best is not None and cover[best] >= cfg.carry_coverage else None
        # A packet that vanished under the hand holding it is carried, not gone: report the
        # carrying hand's box as an *inferred* observation while that same hand stays tracked.
        # The ledger only uses it to keep identity linked; it never places or removes.
        reported = {o.unit for o in observations}
        for name, unit in self.units.items():
            if (
                name in reported
                or name in hidden
                or unit.bound_ms is None
                or unit.carrier not in hand_tracks
            ):
                continue
            hand = tuple(float(v) for v in hand_tracks[unit.carrier].box)
            observations.append(Observation(name, hand, False, 1.0, inferred=True))
            unit.carried.append((ms, hand))
            while unit.carried and ms - unit.carried[0][0] > HANDOFF_MS:
                unit.carried.popleft()
        issues += self._unscanned(ms, frame, packages)
        return observations, issues

    def _shows_another(self, ms, frame, unit, t):
        """Catalogue check that a unit's track still shows its product.

        When a packet lands beside a resting one, the tracker can move the resting packet's track
        onto the newcomer without ever losing it; nothing else notices. If the track has shown a
        different catalogue product, confidently, for MISMATCH_MS, the unit lets go of it and is
        looked for where it was last recognised; the track is free for the packet it really shows.
        """
        sig = self._sig(ms, frame, t)
        other = sig is not None and float(np.max(sig)) >= 0.8
        if not other or self.similarity(unit.sig, sig) >= 0.2:
            unit.mismatch_since = None
            return False
        if unit.mismatch_since is None:
            unit.mismatch_since = ms
        if ms - unit.mismatch_since < MISMATCH_MS:
            return False
        self._note(ms, "identity_mismatch", unit.unit, t.track_id, looks_like=self._looks(sig))
        self.owner.pop(t.track_id, None)
        unit.track, unit.mismatch_since, unit.carrier = None, None, None
        unit.last = unit.confirmed or unit.last
        unit.last_ms = ms
        return True

    def _accounted(self, ms, frame, t, packages, owner):
        """Is the product that track `t` shows visible on the own track of a unit of that product?

        Asked only while `t` touches another packet. If so, the other product inside this box is
        the neighbour itself, not a packet the tracker moved this track onto, and the unit keeps
        its track. A product whose unit is missing or sits on a track that shows something else
        (a stolen or swapped track), or that nobody scanned, is not accounted for.
        """
        sig = self._sig(ms, frame, t)
        if sig is None or float(np.max(sig)) < 0.8:
            return True  # no confident opinion: nothing to act on
        for u in self.units.values():
            if u is owner or u.bound_ms is None:
                continue
            if self.similarity(u.sig, sig) < self.cfg.rebind_similarity:
                continue
            own = packages.get(u.track) if u.track is not None else None
            if own is None or not own.matched:
                continue
            if self.similarity(u.sig, self._sig(ms, frame, own)) >= self.cfg.verify_similarity:
                return True
        return False

    def _looks(self, sig):
        if self.names is None or sig is None or float(np.max(sig)) < 0.8:
            return None
        return self.names[int(np.argmax(sig))]

    def _repair(self, ms, frame, seen):
        """Undo tracker identity swaps among packets that overlapped, using appearance.

        Runs once the crossed packets are apart again. The unit-to-track assignment with the
        highest total similarity to each unit's scan-time crop replaces the tracker's choice
        only if it is clearly better and every pairing passes the verification threshold.
        """
        crossed = [n for n in seen if self.units[n].crossed]
        if len(crossed) < 2 or any(
            overlap(seen[a].box, seen[b].box) >= 0.3 for a, b in combinations(crossed, 2)
        ):
            return seen
        crops = [self._sig(ms, frame, seen[n]) for n in crossed]
        sim = np.array([[self.similarity(self.units[a].sig, c) for c in crops] for a in crossed])
        # Only packets that actually overlapped each other may exchange identities.
        for i, a in enumerate(crossed):
            for j, b in enumerate(crossed):
                if i != j and b not in self.units[a].partners:
                    sim[i, j] = -1.0
        rows, cols = linear_sum_assignment(-sim)
        gain = sim[rows, cols].sum() - np.trace(sim)
        if gain < 0.3 or sim[rows, cols].min() < self.cfg.verify_similarity:
            return seen
        repaired = dict(seen)
        for r, c in zip(rows, cols, strict=True):
            name, track = crossed[r], seen[crossed[c]]
            repaired[name] = track
            self.owner[track.track_id] = name
            self.units[name].track = track.track_id
            self.units[name].trail.clear()
            if r != c:
                self._note(
                    ms,
                    "identity_repaired",
                    name,
                    track.track_id,
                    similarity=round(float(sim[r, c]), 3),
                )
        return repaired

    def _missing(self, ms, packages):
        """Bound units whose packet is not seen now: track deleted, or coasting > 150 ms."""
        out = []
        for u in self.units.values():
            if u.bound_ms is None or u.last is None:
                continue
            t = packages.get(u.track) if u.track is not None else None
            if t is None or (not t.matched and ms - (u.last_ms or ms) > 150):
                out.append(u)
        return out

    def _new_since(self, unit, t):
        """Did track `t` first appear after `unit` was last seen (300 ms tolerance)?"""
        return self.first_seen.get(t.track_id, 0) >= (unit.last_ms or 0) - 300

    def _released_near(self, ms, unit, t):
        """Did packet track `t` appear where the hand carrying the hidden `unit` just was?"""
        if not unit.carried or ms - unit.carried[-1][0] > HANDOFF_MS:
            return False
        if not self._new_since(unit, t):
            return False  # a packet already there before the unit vanished is another packet
        return min(gap(t.box, hand) for _, hand in unit.carried) <= self.cfg.rebind_radius

    def _handoff(self, ms, frame, packages):
        """A packet that appears where the hand carrying a hidden unit just was is that unit.

        While a bound packet is hidden in the hand carrying it, the binder keeps the carrying
        hand's recent boxes (`Unit.carried`). When the hand lets go, the packet reappears as a
        new track where the hand was: spatial evidence the general re-link (distance from the last
        *seen* position, strict appearance) does not use. Hidden units and the new packets beside
        their carriers' trails are matched by appearance (Hungarian); each pairing must still pass
        the identity-check threshold, so an unrelated packet near the hand is not taken.
        """
        units = [u for u in self._missing(ms, packages) if u.carried]
        if not units:
            return
        fresh = [t for tid, t in packages.items() if tid not in self.owner and t.matched]
        near = [t for t in fresh if any(self._released_near(ms, u, t) for u in units)]
        if not near:
            return
        sim = np.full((len(units), len(near)), -1.0)
        for i, u in enumerate(units):
            for j, t in enumerate(near):
                if self._released_near(ms, u, t):
                    sim[i, j] = self.similarity(u.sig, self._sig(ms, frame, t))
        for r, c in zip(*linear_sum_assignment(-sim), strict=True):
            if sim[r, c] < self.cfg.verify_similarity:
                continue
            unit, t = units[r], near[c]
            if unit.track is not None:  # the old track is still coasting: retire it
                self.owner.pop(unit.track, None)
            unit.track = t.track_id
            unit.carried.clear()
            self.owner[t.track_id] = unit.unit
            self._note(ms, "handoff", unit.unit, t.track_id, similarity=round(float(sim[r, c]), 3))

    def _rebind(self, ms, frame, packages):
        cfg = self.cfg
        lost = self._missing(ms, packages)
        if not lost:
            return
        fresh = [t for tid, t in packages.items() if tid not in self.owner and t.matched]
        pairs = {}
        for u in lost:
            for t in fresh:
                # With catalogue identity a packet that has just appeared and is recognised as
                # the missing product is that product wherever it appears: the hand can carry it
                # across the table in under a second. Otherwise the search radius grows with the
                # time since the unit was last seen.
                appeared = self.recognise and self._new_since(u, t)
                reach = cfg.rebind_radius + 0.0004 * min(2000, ms - (u.last_ms or ms))
                if not appeared and dist(t.center, u.last) > reach:
                    continue
                score = self.similarity(u.sig, self._sig(ms, frame, t))
                if score >= cfg.rebind_similarity:
                    pairs[(u.unit, t.track_id)] = score
        for (name, tid), score in pairs.items():
            if sum(k[0] == name for k in pairs) == 1 and sum(k[1] == tid for k in pairs) == 1:
                unit = self.units[name]
                if unit.track is not None:  # the old track is still coasting: retire it
                    self.owner.pop(unit.track, None)
                unit.track = tid
                self.owner[tid] = name
                self._note(ms, "rebind", name, tid, similarity=round(score, 3))

    def _unaccounted(self, ms, frame, t, packages):
        """Is a scanned unit of the product `t` shows not confidently on its own track now?

        Then `t` is probably that unit, and re-linking or the mismatch check decides before any
        unscanned alarm. Nothing unsafe is released meanwhile: a missing unit holds the order.
        """
        sig = self._sig(ms, frame, t)
        if sig is None or float(np.max(sig)) < 0.8:
            return False
        for u in self.units.values():
            if u.bound_ms is None or self.similarity(u.sig, sig) < self.cfg.rebind_similarity:
                continue
            own = packages.get(u.track) if u.track is not None else None
            if own is None or not own.matched:
                return True
            if self.similarity(u.sig, self._sig(ms, frame, own)) < self.cfg.verify_similarity:
                return True
        return False

    def _unscanned(self, ms, frame, packages):
        issues = []
        missing = self._missing(ms, packages)
        for tid, t in packages.items():
            if tid in self.owner or not t.matched:
                continue
            if any(
                dist(t.center, u.last)
                <= self.cfg.rebind_radius + 0.0004 * min(2000, ms - u.last_ms)
                and ms - u.last_ms <= 2000
                for u in missing
            ):
                # Probably a known unit seen again: give re-linking a chance before raising an
                # unscanned-item check (which is persistent and cannot be withdrawn).
                continue
            if any(self._released_near(ms, u, t) for u in missing):
                continue  # just released by the hand carrying a known unit: hand-off decides
            if self.recognise and self._unaccounted(ms, frame, t, packages):
                continue
            first = self.unbound_seen.setdefault(tid, ms)
            for bag in BAGS:
                zone = self.zones[bag]
                if overlap(t.box, zone) <= 0.15:
                    continue
                inside = overlap(t.box, zone) > 0.98
                old = self.settled.get(tid)
                if inside and old and dist(t.center, old[1]) < STILL_RADIUS:
                    since = old[0]
                else:
                    since = ms
                    self.settled[tid] = (ms, t.center)
                if inside and ms - since >= DWELL_MS + GRACE_MS:
                    issues.append(Issue(f"scene-{bag}", f"possible unscanned item in {bag}", True))
                    if tid not in self.reported:
                        self.reported.add(tid)
                        looks = self._looks(self._sig(ms, frame, t)) if self.recognise else None
                        extra = {"looks_like": looks} if looks else {}
                        self._note(ms, "unscanned_item", track=tid, bag=bag, **extra)
                elif ms - first >= GRACE_MS:
                    issues.append(Issue(f"scene-{bag}", f"unexplained movement at {bag}"))
        return issues

    def summary(self):
        return {
            "units": {
                u.unit: {"scan_ms": u.scan_ms, "bound_ms": u.bound_ms, "failed": u.failed}
                for u in self.units.values()
            },
            "log": self.log,
        }
