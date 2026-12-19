"""Typed, validated pipeline settings loaded from TOML (stdlib tomllib, no extra dependency)."""

import hashlib
import json
import tomllib
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class VideoConfig:
    max_width: int = 960


@dataclass(frozen=True)
class DetectorConfig:
    kind: str = "onnx"
    model: str = "models/checkmate-yolo11n.onnx"
    providers: tuple[str, ...] = ("CPUExecutionProvider",)
    input: tuple[int, int] = (384, 640)
    conf: float = 0.1
    nms_iou: float = 0.6
    batch: int = 1
    threads: int = 4
    absorb: float = 0.0  # 0 = off; else the least score of a package box that absorbs its parts


@dataclass(frozen=True)
class TrackerConfig:
    high: float = 0.5
    low: float = 0.1
    new_track: float = 0.6
    match_iou: float = 0.2
    second_iou: float = 0.5
    max_lost_ms: int = 1000
    min_hits: int = 2


@dataclass(frozen=True)
class BindingConfig:
    scan_window_ms: int = 1500
    pad_overlap: float = 0.9
    hand_clear: float = 0.06
    min_score: float = 0.45
    rebind_similarity: float = 0.80
    rebind_radius: float = 0.12
    verify_similarity: float = 0.5
    doubt_grace_ms: int = 200
    carry_coverage: float = 0.3
    appearance: str = "hsv"
    appearance_model: str = "models/dinov2-small.onnx"
    catalog: str = "private/sku/refs"


@dataclass(frozen=True)
class LedgerConfig:
    bridge_ms: int = 220
    ambiguous_overlap: float = 0.80
    carry_ms: int = 2500


@dataclass(frozen=True)
class AlertConfig:
    sinks: tuple[str, ...] = ("console", "jsonl")


@dataclass(frozen=True)
class Config:
    video: VideoConfig = field(default_factory=VideoConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    binding: BindingConfig = field(default_factory=BindingConfig)
    ledger: LedgerConfig = field(default_factory=LedgerConfig)
    alerts: AlertConfig = field(default_factory=AlertConfig)

    def to_dict(self):
        return json.loads(json.dumps(asdict(self)))

    @property
    def digest(self):
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:16]

    def model_path(self, model=None):
        path = Path(model or self.detector.model)
        return path if path.is_absolute() else ROOT / path

    def appearance(self):
        """((signature, similarity) or None for the default histogram, catalogue names or None)."""
        if self.binding.appearance == "hsv":
            return None, None
        from .appearance import Catalog, Embedder, cosine

        # CPU on purpose: DINOv2-small takes 27 ms per crop there on an M4, against 145 ms
        # through the Core ML provider (48 ms with a fixed input shape).
        embedder = Embedder(self.model_path(self.binding.appearance_model))
        if self.binding.appearance == "catalog":
            catalog = Catalog(embedder, self.model_path(self.binding.catalog))
            return (catalog.signature, catalog.similarity), catalog.names
        return (embedder, cosine), None

    def replace(self, **sections):
        """Return a copy with some fields changed, e.g. replace(detector={"batch": 8})."""
        data = self.to_dict()
        for name, values in sections.items():
            data[name].update(values)
        return _build(data)


def _section(cls, values, name):
    known = {f.name: f for f in fields(cls)}
    unknown = set(values) - set(known)
    if unknown:
        raise ValueError(f"unknown [{name}] settings: {sorted(unknown)}")
    out = {}
    for key, value in values.items():
        default = getattr(cls(), key)
        if isinstance(default, tuple):
            value = tuple(value)
        elif isinstance(default, float) and isinstance(value, int):
            value = float(value)
        if type(value) is not type(default):
            raise ValueError(f"[{name}] {key} must be {type(default).__name__}")
        out[key] = value
    return cls(**out)


def _build(data):
    sections = {
        "video": VideoConfig,
        "detector": DetectorConfig,
        "tracker": TrackerConfig,
        "binding": BindingConfig,
        "ledger": LedgerConfig,
        "alerts": AlertConfig,
    }
    unknown = set(data) - set(sections)
    if unknown:
        raise ValueError(f"unknown config sections: {sorted(unknown)}")
    cfg = Config(**{k: _section(cls, data.get(k, {}), k) for k, cls in sections.items()})
    d, t, b = cfg.detector, cfg.tracker, cfg.binding
    if d.kind not in ("onnx", "detr", "oracle"):
        raise ValueError("detector.kind must be onnx, detr or oracle")
    if not 0 < d.conf <= t.low < t.high <= t.new_track <= 1:
        raise ValueError("need 0 < detector.conf <= tracker.low < high <= new_track <= 1")
    if not 0 <= t.low < t.high <= 1 or d.batch < 1 or len(d.input) != 2:
        raise ValueError("invalid tracker thresholds, batch or input size")
    if any(v % 32 for v in d.input):
        raise ValueError("detector.input must be multiples of 32")
    if not 0 < b.hand_clear < 1 or not 0 < b.pad_overlap <= 1:
        raise ValueError("invalid binding thresholds")
    if b.appearance not in ("hsv", "dinov2", "catalog"):
        raise ValueError("binding.appearance must be hsv, dinov2 or catalog")
    if not 480 <= cfg.video.max_width <= 1920:
        raise ValueError("video.max_width must be within 480..1920")
    return cfg


def load(path=None):
    """Load a TOML config; None gives the built-in defaults (identical to configs/default.toml)."""
    if path is None:
        return Config()
    with Path(path).open("rb") as f:
        return _build(tomllib.load(f))
