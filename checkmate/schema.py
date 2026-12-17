"""Shared value types for the learned pipeline. Boxes are normalized xyxy in [0, 1]."""

from dataclasses import dataclass, field

Box = tuple[float, float, float, float]

PACKAGE = 0
HAND = 1
CLASS_NAMES = ("package", "hand")


@dataclass(frozen=True, slots=True)
class Detection:
    """One detector output on one frame."""

    box: Box
    score: float
    cls: int = PACKAGE


@dataclass(slots=True)
class TrackState:
    """A tracker's public view of one object at the current frame."""

    track_id: int
    box: Box
    score: float
    cls: int
    hits: int
    age_ms: int
    since_update_ms: int
    confirmed: bool
    matched: bool  # True if a detection was associated at this frame (not a prediction)
    history: list[tuple[int, Box]] = field(default_factory=list, repr=False)

    @property
    def center(self):
        x, y, r, b = self.box
        return ((x + r) / 2, (y + b) / 2)
