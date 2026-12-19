"""Causal packing state. Observations always describe visible evidence at a single time."""

from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from math import dist

Box = tuple[float, float, float, float]
BAGS = ("A", "B")
DWELL_MS = 400
STILL_RADIUS = 0.018
MAX_GAP_MS = 220


def label(value):
    if not isinstance(value, str) or not value.strip() or not value.isprintable():
        raise ValueError("expected nonempty printable identifier")
    return value


def check_box(box):
    if len(box) != 4 or any(type(p) not in (int, float) for p in box):
        raise ValueError("expected four normalized coordinates")
    x, y, right, bottom = box
    if not (0 <= x < right <= 1 and 0 <= y < bottom <= 1):
        raise ValueError("invalid normalized box")


@dataclass(frozen=True)
class Scan:
    unit: str
    sku: str
    target: str

    def __post_init__(self):
        label(self.unit)
        label(self.sku)
        if self.target not in BAGS:
            raise ValueError("target must be A or B")


@dataclass(frozen=True)
class Observation:
    unit: str
    box: Box
    clear: bool
    quality: float = 1.0
    inferred: bool = False  # not seen: position inferred from the hand carrying it
    identified: bool = False  # recognised as the scanned product (catalogue identity)

    def __post_init__(self):
        label(self.unit)
        check_box(self.box)
        if (
            type(self.clear) is not bool
            or type(self.inferred) is not bool
            or type(self.identified) is not bool
            or type(self.quality) not in (int, float)
            or not 0 <= self.quality <= 1
        ):
            raise ValueError("invalid clearance flag or evidence quality")

    def region(self, zones):
        left, top, right, bottom = self.box
        for bag, (x, y, end_x, end_y) in zones.items():
            # A zone that ends at the frame border has no rim there: nothing is seen beyond it.
            inside = (
                (x < left or x <= 0)
                and (y < top or y <= 0)
                and (right < end_x or end_x >= 1)
                and (bottom < end_y or end_y >= 1)
            )
            if inside and left < end_x and top < end_y and right > x and bottom > y:
                return bag
            if left < end_x and top < end_y and right > x and bottom > y:
                return "rim"
        return "table"

    @property
    def center(self):
        x, y, end_x, end_y = self.box
        return ((x + end_x) / 2, (y + end_y) / 2)


def overlap(first, second):
    """Intersection as a fraction of the smaller box, including full containment."""
    x, y, r, b = first
    u, v, s, t = second
    intersection = max(0, min(r, s) - max(x, u)) * max(0, min(b, t) - max(y, v))
    return intersection / min((r - x) * (b - y), (s - u) * (t - v))


def unique_scans(scans):
    unique = {}
    for scan in scans:
        if unique.setdefault(scan.unit, scan) != scan:
            raise ValueError(f"conflicting scan ID {scan.unit}")
    return unique


def scan_only(orders, scans):
    """No observation input. A scan is a claim about the intended order."""
    expected = Counter((bag, sku) for bag in BAGS for sku in orders[bag])
    actual = Counter((s.target, s.sku) for s in unique_scans(scans).values())
    return {
        "matches": expected == actual,
        "missing": sorted((expected - actual).elements()),
        "extra": sorted((actual - expected).elements()),
    }


@dataclass(frozen=True)
class Issue:
    unit: str
    reason: str
    persistent: bool = False


@dataclass
class Unit:
    scan: Scan
    surplus: bool = False
    at: str | None = None
    candidate: str | None = None
    since: int = 0
    anchor: tuple = ()
    warning: dict | None = None
    outside_since: int | None = None
    rim_seen: bool = False
    seen_ms: int | None = None
    linked: bool = False
    visible_at: str | None = None
    review: str | None = None
    blocked_since: int | None = None
    blocked_anchor: tuple = ()
    carry_since: int | None = None


class Ledger:
    def __init__(self, orders, zones, bridge_ms=0, ambiguous_overlap=0.30, carry_ms=0):
        """bridge_ms > 0 keeps a unit's path linked across observation gaps up to that length.

        The default 0 keeps the original rule (any missing sample breaks the link). Evidence
        never accumulates during a gap: dwell, removal and blocking timers restart.

        ambiguous_overlap: two observations overlapping at least this fraction of the smaller
        box are treated as indistinguishable. 0.30 is the original rule for a tracker that merges
        touching packets; a source with separate per-packet detections and identity checks may
        raise it. Both values are stored in the run report and replayed by audit.
        """
        if not 0 <= bridge_ms <= MAX_GAP_MS:
            raise ValueError("bridge_ms must be within 0..MAX_GAP_MS")
        if not 0.30 <= ambiguous_overlap <= 0.95:
            raise ValueError("ambiguous_overlap must be within 0.30..0.95")
        if not 0 <= carry_ms <= 5000:
            raise ValueError("carry_ms must be within 0..5000")
        self.bridge_ms = bridge_ms
        self.ambiguous_overlap = ambiguous_overlap
        # carry_ms > 0: an observation marked `inferred` (packet hidden inside the hand that is
        # carrying it) keeps the identity chain linked for up to carry_ms. It is never evidence
        # of a placement or a removal; the history records a "carry" event. 0 = original rule.
        self.carry_ms = carry_ms
        if set(orders) != set(BAGS) or set(zones) != set(BAGS):
            raise ValueError("two orders and two regions, keyed A and B, are required")
        for bag in BAGS:
            if not isinstance(orders[bag], (list, tuple)) or not orders[bag] or "?" in orders[bag]:
                raise ValueError("each order needs a nonempty list of known products")
            check_box(zones[bag])
        if overlap(zones["A"], zones["B"]) > 0:
            raise ValueError("bag regions overlap")
        self.orders = {bag: tuple(map(label, orders[bag])) for bag in BAGS}
        self.zones = {bag: tuple(zones[bag]) for bag in BAGS}
        self.ms = -1
        self.units = {}
        self.events = []
        self.unresolved = {}
        self.pending = {}

    def _emit(self, kind, unit, bag):
        scan = unit.scan
        event = {
            "ms": self.ms,
            "kind": kind,
            "unit": scan.unit,
            "sku": scan.sku,
            "target": scan.target,
            "bag": bag,
        }
        self.events.append(event)
        return event

    def _observe(self, u, obs):
        u.visible_at = None
        if u.seen_ms is None or self.ms - u.seen_ms > MAX_GAP_MS:
            u.linked = False
            u.rim_seen = False
            u.blocked_since = None
            u.candidate = u.outside_since = None
        if obs is not None and obs.inferred:
            if self.carry_ms and u.linked:
                if u.carry_since is None:
                    u.carry_since = self.ms
                    self._emit("carry", u, u.at)["reason"] = "carried out of view (inferred)"
                if self.ms - u.carry_since <= self.carry_ms:
                    u.seen_ms = self.ms
                    u.candidate = u.outside_since = u.blocked_since = None
                    # Visible rim evidence from before the carry is kept; time outside the old
                    # bag must still be seen afterwards (outside_since restarts) to count.

                    u.review = None
                    return
            obs = None  # no carry allowance: the packet is simply not visible
        elif obs is not None:
            u.carry_since = None
        if (
            obs is None
            and u.linked
            and u.seen_ms is not None
            and self.ms - u.seen_ms <= self.bridge_ms
        ):
            # A brief detector dropout (e.g. a hand over the packet) inside the allowed gap.
            u.candidate = u.outside_since = u.blocked_since = None
            return
        if obs is None or obs.quality < 0.5:
            # Even one missing sample at a boundary can hide a handoff.
            u.linked = u.rim_seen = False
            u.candidate = u.outside_since = u.blocked_since = None
            u.review = "not visible" if obs is None else "weak identity"
            return
        u.seen_ms = self.ms
        region = obs.region(self.zones)
        if obs.identified and region in BAGS and u.at and region != u.at:
            # Recognised as the scanned product in the other bag: it is no longer in the old one.
            event = self._emit("remove", u, u.at)
            event["reason"] = f"recognised in {region} (path not seen)"
            u.at, u.rim_seen, u.outside_since, u.candidate = None, False, None, None
            u.linked = True
        elif obs.identified and not u.linked and region != u.at:
            # Product recognition re-establishes who this is after a gap in its path; the
            # placement itself still needs its own dwell and a clear release.
            u.linked = True
            event = self._emit("identified", u, region if region in BAGS else u.at)
            event["reason"] = "recognised after a gap in its path"
        if region == "table" and u.at is None:
            u.linked = True
        if not u.linked and region != u.at:
            u.review = "path lost"
            return
        u.review = None
        if u.at and region == u.at:
            u.rim_seen = False
        if u.at and (
            (region == "rim" and overlap(obs.box, self.zones[u.at]) > 0) or region == "table"
        ):
            u.rim_seen = True
        if u.at and u.rim_seen and not overlap(obs.box, self.zones[u.at]):
            if u.outside_since is None:
                u.outside_since = self.ms
            elif self.ms - u.outside_since >= 100:
                self._emit("remove", u, u.at)
                u.at = None
                if u.warning and not u.surplus:
                    u.warning = dict(u.warning, action="place")
        else:
            u.outside_since = None
        if u.at and region in BAGS and region != u.at:
            u.review = "removal unconfirmed"
            u.candidate = None
            return
        if region == "rim" or not obs.clear:
            if u.blocked_since is None or dist(obs.center, u.blocked_anchor) > STILL_RADIUS:
                u.blocked_since = self.ms
                u.blocked_anchor = obs.center
            if self.ms - u.blocked_since >= DWELL_MS:
                u.review = "at rim" if region == "rim" else "release unclear"
            u.candidate = None
            return
        u.blocked_since = None
        if u.candidate != region or dist(obs.center, u.anchor) > STILL_RADIUS:
            u.candidate, u.since, u.anchor = region, self.ms, obs.center
        if self.ms - u.since < DWELL_MS:
            return
        u.linked = True
        u.visible_at = region
        if region == "table":
            if u.surplus and u.warning and u.at is None:
                self._emit("returned", u, region)
                u.warning = None
            return
        if u.at != region:
            u.at = region
            self._emit("place", u, region)
            if u.surplus:
                u.warning = dict(self._emit("extra", u, region), action="return")
            elif region != u.scan.target:
                u.warning = dict(self._emit("wrong_bag", u, region), action="move")
            elif u.warning:
                self._emit("corrected", u, region)
                u.warning = None

    def step(self, ms, observations, scans=(), issues=()):
        if type(ms) is not int or ms <= self.ms:
            raise ValueError("frame times must be increasing non-negative integer milliseconds")
        new = unique_scans(scans)
        for token, scan in new.items():
            if token in self.units and self.units[token].scan != scan:
                raise ValueError(f"conflicting scan ID {token}")
        self.ms = ms
        for token, scan in new.items():
            if token in self.units:
                continue
            copies = sum(
                (u.scan.sku, u.scan.target) == (scan.sku, scan.target) for u in self.units.values()
            )
            surplus = copies >= self.orders[scan.target].count(scan.sku)
            self.units[scan.unit] = Unit(scan, surplus)
            self._emit("scan", self.units[scan.unit], None)
        by_id = {obs.unit: obs for obs in observations}
        ambiguous = set()
        for a, b in combinations(observations, 2):
            if a.inferred or b.inferred:
                # A carrying hand's box says nothing about other packets; two units inferred in
                # the same hand are indistinguishable.
                if a.inferred and b.inferred and overlap(a.box, b.box) >= 0.5:
                    ambiguous.update((a.unit, b.unit))
                continue
            if a.unit == b.unit or overlap(a.box, b.box) >= self.ambiguous_overlap:
                ambiguous.update((a.unit, b.unit))
        pending = {}
        missing = [
            Issue(obs.unit, "missing scan", True)
            for obs in observations
            if obs.unit not in self.units
        ]
        for issue in [*missing, *issues]:
            token, reason = issue.unit, issue.reason
            if token in self.unresolved:
                continue
            pending[token] = reason
            if issue.persistent:
                self.unresolved[token] = reason
            if self.pending.get(token) != reason:
                self.events.append(
                    {
                        "ms": ms,
                        "kind": "uncertain",
                        "unit": token,
                        "sku": None,
                        "target": None,
                        "bag": None,
                        "reason": reason,
                    }
                )
        self.pending = pending
        reviews = [{"unit": k, "reason": v} for k, v in (pending | self.unresolved).items()]
        for token, u in self.units.items():
            old = u.review
            if u.scan.sku == "?" or token in self.unresolved:
                u.review = "unidentified item"
            elif token in ambiguous:
                u.linked = False
                u.candidate = u.outside_since = u.visible_at = None
                u.review = "multiple or overlapping items"
            else:
                self._observe(u, by_id.get(token))
            if u.review:
                reviews.append({"unit": token, "reason": u.review})
                if u.review != old:
                    self._emit("uncertain", u, u.at)["reason"] = u.review
        contents = {
            bag: sorted(u.scan.sku for u in self.units.values() if u.visible_at == bag)
            for bag in BAGS
        }
        warnings = [u.warning for u in self.units.values() if u.warning]
        complete = all(contents[bag] == sorted(self.orders[bag]) for bag in BAGS) and all(
            u.visible_at == ("table" if u.surplus else u.scan.target) for u in self.units.values()
        )
        if reviews:
            status = "uncertain"
        else:
            status = "fix" if warnings else "verified" if complete else "packing"
        return {
            "ms": ms,
            "contents": contents,
            "warnings": warnings,
            "status": status,
            "reviews": reviews,
            "last_known": {k: u.at for k, u in self.units.items()},
        }
