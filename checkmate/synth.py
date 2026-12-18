"""Procedural overhead packing scenes with exact ground truth. Every output is SIMULATED.

The generator serves two purposes:
  * domain-randomized still frames to train the package/hand detector (YOLO format), and
  * scripted packing clips (video + plan + independent truth + per-frame boxes) to evaluate
    the full pipeline on known events.
Nothing here is evidence of accuracy on real footage.
"""

import gzip
import json
import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from .schema import HAND, PACKAGE

W, H = 960, 540
FPS = 30
ZONES = {"A": (0.04, 0.06, 0.46, 0.62), "B": (0.54, 0.06, 0.96, 0.62)}
PAD = (0.33, 0.65, 0.67, 0.98)
SKIN = [(60, 90, 140), (80, 120, 175), (105, 150, 205), (130, 175, 225), (45, 65, 100)]
GLOVES = [(200, 120, 40), (40, 40, 40), (235, 235, 235), (60, 160, 230)]
WORDS = ["CRISP", "OAT", "MINT", "LIME", "CHOCO", "TEA", "RICE", "SOAP", "BEAN", "NUTS", "MILK"]
HAND_ID = 255
SIMULATED = "SIMULATED"
IGNORE = -1  # "don't care" region in ground-truth boxes (COCO-style ignore)
WATERMARK = (0.86, 0.93, 1.0, 1.0)  # where make_clip burns in the SIMULATED disclosure


def _ease(a):
    return a * a * (3 - 2 * a)


def _px(box, w=W, h=H):
    x, y, r, b = box
    return int(x * w), int(y * h), int(r * w), int(b * h)


def package_texture(rng, w, h, base=None, word=None):
    """A printed package face: colour fields, a logo, brand text and a barcode."""
    color = np.array(base if base is not None else rng.integers(25, 235, 3), float)
    ramp = np.linspace(0.82, 1.12, h)[:, None, None] * np.ones((1, w, 1))
    img = np.clip(color * ramp, 0, 255).astype(np.uint8)
    for _ in range(int(rng.integers(1, 4))):
        c = tuple(int(v) for v in rng.integers(0, 256, 3))
        if rng.random() < 0.6:
            y0 = int(rng.integers(0, h))
            cv2.rectangle(img, (0, y0), (w, y0 + int(rng.integers(3, max(4, h // 4)))), c, -1)
        else:
            x0 = int(rng.integers(0, w))
            cv2.rectangle(img, (x0, 0), (x0 + int(rng.integers(3, max(4, w // 5))), h), c, -1)
    c = tuple(int(v) for v in rng.integers(0, 256, 3))
    cx, cy, r = int(rng.integers(w // 5, w - w // 5)), int(rng.integers(h // 5, h // 2)), h // 6
    if rng.random() < 0.5:
        cv2.circle(img, (cx, cy), r, c, -1, cv2.LINE_AA)
    else:
        pts = np.int32([[cx, cy - r], [cx + r, cy + r], [cx - r, cy + r]])
        cv2.fillConvexPoly(img, pts, c, cv2.LINE_AA)
    word = word or WORDS[int(rng.integers(len(WORDS)))]
    ink = (255, 255, 255) if color.mean() < 128 else (20, 20, 20)
    scale = 0.35 + 0.004 * w
    cv2.putText(img, word, (4, h - 8), cv2.FONT_HERSHEY_DUPLEX, scale, ink, 1, cv2.LINE_AA)
    bx, by = int(w * 0.62), int(h * 0.55)
    if w - bx > 14 and h - by > 12:
        cv2.rectangle(img, (bx, by), (w - 4, h - 4), (245, 245, 245), -1)
        for x in range(bx + 2, w - 6, 2):
            if rng.random() < 0.55:
                cv2.line(img, (x, by + 2), (x, h - 7), (15, 15, 15), 1)
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), tuple(int(v * 0.6) for v in color), 1)
    return img


def package_mask(rng, w, h, pouch=None):
    mask = np.zeros((h, w), np.uint8)
    pouch = rng.random() < 0.35 if pouch is None else pouch
    r = int(min(w, h) * (0.22 if pouch else 0.04))
    cv2.rectangle(mask, (r, 0), (w - 1 - r, h - 1), 255, -1)
    cv2.rectangle(mask, (0, r), (w - 1, h - 1 - r), 255, -1)
    for x, y in ((r, r), (w - 1 - r, r), (r, h - 1 - r), (w - 1 - r, h - 1 - r)):
        cv2.circle(mask, (x, y), r, 255, -1, cv2.LINE_AA)
    return mask


@dataclass
class Product:
    sku: str
    tex: np.ndarray
    mask: np.ndarray


def load_assets(*paths):
    """Real photo crops for cut-paste training, JPEG bytes: "packages" and "distractors" from
    training/make_assets.py, "hands" from training/make_hand_assets.py. Several files merge."""
    assets = {}
    for path in paths:
        data = np.load(path, allow_pickle=True)
        for key in data.files:
            assets.setdefault(key, []).extend(list(data[key]))
    return assets


def _hand_photo(frame, ids, photo):
    """Paste a real hand crop (soft elliptical matte, rotated). Returns its box in pixels."""
    tex = photo["tex"]
    h, w = tex.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    cv2.ellipse(mask, (w // 2, h // 2), (int(w * 0.47), int(h * 0.47)), 0, 0, 360, 255, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), max(1.5, min(w, h) * 0.06))
    m, (bw, bh) = _warp(mask, photo["a"], photo["scale"])
    tex = cv2.warpAffine(tex, m, (bw, bh), flags=cv2.INTER_LINEAR)
    alpha = cv2.warpAffine(mask, m, (bw, bh), flags=cv2.INTER_LINEAR)
    x0, y0 = round(photo["x"] - bw / 2), round(photo["y"] - bh / 2)
    fh, fw = frame.shape[:2]
    fx0, fy0, fx1, fy1 = max(0, x0), max(0, y0), min(fw, x0 + bw), min(fh, y0 + bh)
    if fx0 >= fx1 or fy0 >= fy1:
        return None
    sl = (slice(fy0 - y0, fy1 - y0), slice(fx0 - x0, fx1 - x0))
    a = alpha[sl][..., None].astype(np.float32) / 255
    roi = frame[fy0:fy1, fx0:fx1].astype(np.float32)
    frame[fy0:fy1, fx0:fx1] = (roi * (1 - a) + tex[sl] * a).astype(np.uint8)
    solid = alpha[sl] > 127
    ids[fy0:fy1, fx0:fx1][solid] = HAND_ID
    ys, xs = np.nonzero(solid)
    if len(xs) < 50:
        return None
    return (
        float(fx0 + xs.min()),
        float(fy0 + ys.min()),
        float(fx0 + xs.max() + 1),
        float(fy0 + ys.max() + 1),
    )


def _photo(rng, pool, w, h, keep_size=False):
    raw = pool[int(rng.integers(len(pool)))]
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    return image if keep_size else cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)


def catalog(rng, skus, lookalike=None, assets=None):
    """Distinct products, optionally with one near-identical pair (e.g. two flavours).

    With `assets`, half the packages wear a real packaging photo instead of procedural print.
    """
    products = {}
    for sku in skus:
        w, h = int(rng.integers(70, 128)), int(rng.integers(52, 96))
        if assets and assets.get("packages") and rng.random() < 0.5:
            tex = _photo(rng, assets["packages"], w, h)
        else:
            tex = package_texture(rng, w, h)
        products[sku] = Product(sku, tex, package_mask(rng, w, h))
    if lookalike:
        a, b = lookalike
        base = products[a]
        tex = base.tex.copy()
        hsv = cv2.cvtColor(tex, cv2.COLOR_BGR2HSV)
        hsv[..., 0] = (hsv[..., 0].astype(int) + 6) % 180
        tex = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        cv2.putText(
            tex, "XL", (tex.shape[1] - 26, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (250, 250, 250), 1
        )
        products[b] = Product(b, tex, base.mask.copy())
    return products


class Look:
    """Per-session appearance: table, bins, light, hand colour. Zones stay as configured."""

    def __init__(self, rng, zones=ZONES, pad=PAD, w=W, h=H, clutter=True):
        self.w, self.h, self.zones, self.pad = w, h, zones, pad
        self.rng = rng
        table = np.array(rng.integers(90, 215, 3), float)
        noise = cv2.resize(rng.normal(0, 1, (h // 24, w // 4)), (w, h))
        grain = cv2.resize(rng.normal(0, 1, (h // 2, w // 40)), (w, h))
        img = table[None, None] * (1 + 0.05 * noise[..., None] + 0.03 * grain[..., None])
        gx, gy = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h))
        light = 1 + rng.uniform(-0.18, 0.18) * gx + rng.uniform(-0.18, 0.18) * gy
        self.light = (light * (1 - 0.12 * (gx**2 + gy**2)))[..., None]
        img = np.clip(img, 0, 255).astype(np.uint8)
        if clutter:
            for _ in range(int(rng.integers(0, 4))):
                c = tuple(int(v) for v in rng.integers(40, 250, 3))
                x, y = int(rng.integers(0, w)), int(rng.integers(int(h * 0.62), h))
                if rng.random() < 0.5:
                    cv2.circle(img, (x, y), int(rng.integers(8, 22)), c, 3, cv2.LINE_AA)
                else:
                    cv2.line(img, (x, y), (x + int(rng.integers(-60, 60)), y + 4), c, 2)
        px, py, pr, pb = _px(pad, w, h)
        mat = tuple(int(v) for v in rng.integers(30, 90, 3))
        cv2.rectangle(img, (px, py), (pr, pb), mat, -1)
        cv2.rectangle(img, (px, py), (pr, pb), tuple(min(255, v + 40) for v in mat), 2)
        rim = int(rng.integers(8, 16))
        for name, zone in zones.items():
            x, y, r, b = _px(zone, w, h)
            outer = tuple(int(v) for v in rng.integers(40, 200, 3))
            cv2.rectangle(img, (x - rim, y - rim), (r + rim, b + rim), outer, -1)
            inner = np.array(outer, float) * rng.uniform(0.45, 0.7)
            iw, ih = r - x, b - y
            yy, xx = np.mgrid[0:ih, 0:iw]
            edge = np.minimum(np.minimum(xx, iw - 1 - xx), np.minimum(yy, ih - 1 - yy))
            shade = 0.72 + 0.28 * np.clip(edge / (0.18 * min(iw, ih)), 0, 1)
            img[y:b, x:r] = np.clip(inner * shade[..., None], 0, 255).astype(np.uint8)
            cv2.putText(
                img,
                name,
                (x - rim + 3, y - 1),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        self.background = img
        glove = rng.random() < 0.3
        palette = GLOVES if glove else SKIN
        self.skin = tuple(int(v) for v in palette[int(rng.integers(len(palette)))])
        self.sleeve = tuple(int(v) for v in rng.integers(20, 200, 3))
        self.noise = rng.uniform(1.5, 5.0)
        self.tint = rng.uniform(0.9, 1.1, 3)


def _warp(img, angle, scale=1.0):
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    bw, bh = int(h * sin + w * cos) + 2, int(h * cos + w * sin) + 2
    m[0, 2] += bw / 2 - w / 2
    m[1, 2] += bh / 2 - h / 2
    return m, (bw, bh)


def _paste(frame, ids, product, cx, cy, angle, z, ident, blur=0):
    """Draw a package with a height-dependent drop shadow. Returns its amodal box in pixels."""
    scale = 1 + z / 220
    m, (bw, bh) = _warp(product.mask, angle, scale)
    x0, y0 = round(cx - bw / 2), round(cy - bh / 2)
    corners = cv2.transform(np.float32([[[0, 0], [1, 0], [1, 1], [0, 1]]]), np.eye(2, 3))[0]
    h, w = product.mask.shape
    corners = cv2.transform((corners * [w, h])[None].astype(np.float32), m)[0] + [x0, y0]
    fh, fw = frame.shape[:2]
    tex = cv2.warpAffine(product.tex, m, (bw, bh), flags=cv2.INTER_LINEAR)
    alpha = cv2.warpAffine(product.mask, m, (bw, bh), flags=cv2.INTER_LINEAR)
    if blur:
        k = np.zeros((blur, blur), np.float32)
        k[blur // 2] = 1 / blur
        tex = cv2.filter2D(tex, -1, k)
        alpha = cv2.filter2D(alpha, -1, k)
    off = int(3 + z * 0.7)
    shadow = cv2.GaussianBlur(alpha, (0, 0), 3 + z / 6).astype(np.float32) / 255
    for layer, dx, dy, kind in ((shadow, off, off, "shadow"), (alpha, 0, 0, "item")):
        ax, ay = x0 + dx, y0 + dy
        fx0, fy0, fx1, fy1 = max(0, ax), max(0, ay), min(fw, ax + bw), min(fh, ay + bh)
        if fx0 >= fx1 or fy0 >= fy1:
            continue
        sl = (slice(fy0 - ay, fy1 - ay), slice(fx0 - ax, fx1 - ax))
        roi = frame[fy0:fy1, fx0:fx1].astype(np.float32)
        if kind == "shadow":
            a = layer[sl][..., None] * (0.45 - min(z, 40) / 140)
            frame[fy0:fy1, fx0:fx1] = (roi * (1 - a)).astype(np.uint8)
        else:
            a = layer[sl][..., None].astype(np.float32) / 255
            frame[fy0:fy1, fx0:fx1] = (roi * (1 - a) + tex[sl] * a).astype(np.uint8)
            ids[fy0:fy1, fx0:fx1][layer[sl] > 127] = ident
    x, y = corners.min(axis=0)
    r, b = corners.max(axis=0)
    return (max(0.0, x), max(0.0, y), min(fw, r), min(fh, b))


def _hand(frame, ids, look, hx, hy, grip, entry_x):
    """Overhead forearm in a sleeve with a hand. Returns the hand-only box in pixels."""
    fh, fw = frame.shape[:2]
    s = fw / 960
    wrist = np.array([hx + (entry_x - hx) * 0.08, hy + 58 * s])
    elbow = np.array([entry_x, fh + 140 * s])
    cv2.line(frame, tuple(elbow.astype(int)), tuple(wrist.astype(int)), look.sleeve, int(64 * s))
    mask = np.zeros(frame.shape[:2], np.uint8)
    d = wrist - np.array([hx, hy])
    ang = math.degrees(math.atan2(d[0], d[1]))
    cv2.ellipse(
        mask, (int(hx), int(hy + 18 * s)), (int(34 * s), int(36 * s)), -ang, 0, 360, 255, -1
    )
    spread = 9 if grip else 15
    for i, dx in enumerate((-1.5, -0.5, 0.5, 1.5)):
        fx = hx + dx * spread * s
        length = (30 if grip else 44) * s * (0.85 if i in (0, 3) else 1)
        cv2.line(
            mask,
            (int(fx), int(hy + 4 * s)),
            (int(fx + dx * 2 * s), int(hy - length)),
            255,
            int(11 * s),
            cv2.LINE_AA,
        )
    side = -1 if entry_x > hx else 1
    tx, ty = hx + side * (32 if grip else 44) * s, hy + 4 * s
    cv2.line(
        mask, (int(hx + side * 18 * s), int(hy + 30 * s)), (int(tx), int(ty)), 255, int(13 * s)
    )
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    shade = cv2.GaussianBlur(mask, (0, 0), 6).astype(np.float32) / 255
    color = np.array(look.skin, np.float32) * (0.75 + 0.25 * shade[..., None])
    sel = mask > 127
    frame[sel] = color[sel].astype(np.uint8)
    edge = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    frame[edge] = (np.array(look.skin) * 0.55).astype(np.uint8)
    ids[sel] = HAND_ID
    return (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))


def render(look, products, state, rng, extra_noise=True):
    """Render one state. Returns BGR frame and ground-truth objects (normalized boxes)."""
    frame = look.background.copy()
    ids = np.zeros(frame.shape[:2], np.uint8)
    drawn = []
    items = sorted(state["items"].items(), key=lambda kv: kv[1]["z"])
    for n, (uid, it) in enumerate(items, start=1):
        if not it.get("shown", True):
            continue
        blur = int(min(9, it.get("speed", 0) * 0.6)) | 1 if it.get("speed", 0) > 4 else 0
        box = _paste(frame, ids, products[it["sku"]], it["x"], it["y"], it["a"], it["z"], n, blur)
        if it.get("label", True):
            drawn.append((n, uid, it["sku"], box))
    hand_boxes = []
    if state.get("hand"):
        hd = state["hand"]
        hand_boxes.append(_hand(frame, ids, look, hd["x"], hd["y"], hd["grip"], hd["entry"]))
    for photo in state.get("hand_photos", ()):
        hand_boxes.append(_hand_photo(frame, ids, photo))
    occ = state.get("occluder")
    if occ:
        x, y, r, b = (int(v) for v in occ)
        cv2.rectangle(frame, (x, y), (r, b), (70, 110, 150), -1)
        cv2.rectangle(frame, (x, y), (r, b), (40, 70, 100), 3)
        ids[max(0, y) : b, max(0, x) : r] = 254
    out = frame.astype(np.float32) * look.light * look.tint
    if extra_noise:
        out += rng.normal(0, look.noise, out.shape)
    frame = np.clip(out, 0, 255).astype(np.uint8)
    fh, fw = frame.shape[:2]
    objects = []
    for n, uid, sku, (x, y, r, b) in drawn:
        if r - x < 2 or b - y < 2:
            continue
        full = max(1, int(np.count_nonzero(ids[int(y) : int(b), int(x) : int(r)] == n)))
        area = cv2.countNonZero(products[sku].mask) * (1 + state["items"][uid]["z"] / 220) ** 2
        objects.append(
            {
                "cls": PACKAGE,
                "uid": uid,
                "sku": sku,
                "box": [x / fw, y / fh, r / fw, b / fh],
                "vis": round(min(1.0, full / area), 3),
            }
        )
    for hand_box in hand_boxes:
        if hand_box:
            x, y, r, b = hand_box
            objects.append({"cls": HAND, "box": [x / fw, y / fh, r / fw, b / fh], "vis": 1.0})
    return frame, objects


# ---------------------------------------------------------------------------------------------
# Scripted clips


class Choreo:
    """Builds a frame-by-frame packing script and its independent truth timeline."""

    def __init__(self, rng, products, look, fps=FPS, pace=1.0):
        self.rng, self.products, self.look, self.fps = rng, products, look, fps
        self.pace = pace
        self.frames = []
        self.items = {}
        self.hand = None
        self.held = None
        self.occluder = None
        self.scans = []
        self.truth = []
        self.inside = {}
        self.slots = {bag: [] for bag in look.zones}
        self.entry_x = W * 0.5

    @property
    def ms(self):
        return round(len(self.frames) * 1000 / self.fps)

    def _zone_of(self, uid):
        it, p = self.items[uid], self.products[self.items[uid]["sku"]]
        h, w = p.mask.shape
        x0, y0, x1, y1 = it["x"] - w / 2, it["y"] - h / 2, it["x"] + w / 2, it["y"] + h / 2
        for bag, zone in self.look.zones.items():
            zx, zy, zr, zb = _px(zone)
            if zx < x0 and zy < y0 and x1 < zr and y1 < zb:
                return bag
        return None

    def _snap(self):
        for uid, bag in list(self.inside.items()):
            if uid == self.held and self._zone_of(uid) != bag:
                it = self.items[uid]
                self.truth.append(
                    {
                        "kind": "remove",
                        "unit": uid,
                        "ms": self.ms,
                        "sku": it["sku"],
                        "bag": bag,
                        "target": it["target"],
                    }
                )
                del self.inside[uid]
                self.slots[bag] = [s for s in self.slots[bag] if s[0] != uid]
        state = {
            "items": {k: dict(v) for k, v in self.items.items()},
            "hand": dict(self.hand) if self.hand else None,
            "occluder": self.occluder,
        }
        self.frames.append(state)

    def wait(self, seconds):
        for _ in range(max(1, round(seconds * self.fps))):
            for it in self.items.values():
                it["speed"] = 0
            self._snap()

    def _move(self, to, seconds, lift=0.0, lower=False, occlude=False):
        n = max(2, round(seconds * self.pace * self.fps))
        x0, y0 = self.hand["x"], self.hand["y"]
        z0 = self.items[self.held]["z"] if self.held else 0
        prev = (x0, y0)
        for i in range(1, n + 1):
            a = _ease(i / n)
            x, y = x0 + (to[0] - x0) * a, y0 + (to[1] - y0) * a
            arc = math.sin(math.pi * a) * lift
            self.hand.update(x=x, y=y - arc * 0.3)
            if self.held:
                it = self.items[self.held]
                it.update(x=x, y=y - 6 - arc * 0.3, speed=math.dist(prev, (x, y)))
                it["z"] = z0 + (0 - z0) * a if lower else max(z0, 18 + arc * 0.2)
            if occlude:
                self.occluder = (x - 95, y - 80, x + 95, y + 70)
            prev = (x, y)
            self._snap()
        self.occluder = None

    def enter(self, at=None):
        x = at[0] if at else W * self.rng.uniform(0.35, 0.65)
        self.entry_x = x + self.rng.uniform(-60, 60)
        self.hand = {"x": x, "y": H + 70, "grip": False, "entry": self.entry_x}

    def leave(self, seconds=0.5):
        if self.hand is None:
            return
        self.hand["grip"] = False
        self.held = None
        self._move((self.hand["x"] * 0.7 + self.entry_x * 0.3, H + 90), seconds)
        self.hand = None

    def present(self, uid, sku, target, scan=True):
        """Bring a new unit to the scan pad, let go, and scan it with the hand clear."""
        px, py, pr, pb = _px(self.look.pad)
        spot = (self.rng.uniform(px + 60, pr - 60), self.rng.uniform(py + 45, pb - 40))
        self.enter(spot)
        self.hand["grip"] = True
        self.items[uid] = {
            "sku": sku,
            "target": target,
            "x": spot[0],
            "y": H + 60,
            "a": 0.0,
            "z": 18.0,
            "speed": 0,
        }
        self.items[uid]["a"] = float(self.rng.uniform(-12, 12))
        self.held = uid
        self._move(spot, 0.7, lower=True)
        self.hand["grip"] = False
        self.held = None
        self.leave(0.45)
        self.wait(0.25)
        if scan:
            self.scans.append({"ms": self.ms, "unit": uid, "sku": sku, "target": target})
        self.wait(0.35)

    def _slot(self, bag, uid):
        x, y, r, b = _px(self.look.zones[bag])
        p = self.products[self.items[uid]["sku"]]
        h, w = p.mask.shape
        margin = max(w, h) * 0.62 + 6
        for _ in range(200):
            cx = self.rng.uniform(x + margin, r - margin)
            cy = self.rng.uniform(y + margin, b - margin)
            if all(math.dist((cx, cy), s[1]) > 105 for s in self.slots[bag]):
                break
        self.slots[bag].append((uid, (cx, cy)))
        return cx, cy

    def pick(self, uid):
        it = self.items[uid]
        if self.hand is None:
            self.enter((it["x"], it["y"]))
        self._move((it["x"], it["y"] + 6), 0.55)
        self.hand["grip"] = True
        self.held = uid
        self.wait(0.12)

    def put(self, bag, hover=None, occlude=False, leave=True):
        """Carry the held unit into a bag (or a table point) and release it there."""
        uid = self.held
        if hover:
            hx, hy = self.look_center(hover)
            self._move((hx, hy), 0.7, lift=30)
            self.wait(self.rng.uniform(0.5, 0.9))
        dest = self._slot(bag, uid) if bag in self.look.zones else bag
        self._move((dest[0], dest[1] + 6), 0.65, lift=25, occlude=occlude)
        self._move((dest[0], dest[1] + 6), 0.25, lower=True, occlude=occlude)
        it = self.items[uid]
        it["a"] += float(self.rng.uniform(-8, 8))
        self.hand["grip"] = False
        self.held = None
        if bag in self.look.zones:
            self.inside[uid] = bag
            event = {"kind": "place", "unit": uid, "ms": self.ms, "sku": it["sku"], "bag": bag}
            event["target"] = it["target"]
            if occlude:
                # The release happened behind the occluder: a camera cannot establish it.
                event.update(observable=False, note="transfer and release hidden by occluder")
            self.truth.append(event)
        if occlude:
            self.occluder = (dest[0] - 95, dest[1] - 80, dest[0] + 95, dest[1] + 70)
            self.wait(0.3)
            self.occluder = None
        if leave:
            self.leave(0.55)
        self.wait(0.3)

    def look_center(self, bag):
        x, y, r, b = _px(self.look.zones[bag])
        return (x + r) / 2, (y + b) / 2

    def to_table(self):
        """Take the held unit out to a free table point beside the pad."""
        px, py, pr, pb = _px(self.look.pad)
        side = self.rng.choice([px * 0.5, (pr + W) / 2])
        self.put((side, self.rng.uniform(py + 40, pb - 40)))


def _orders(pair):
    return (
        {"A": ["P1"], "B": ["P4"]} if pair else {"A": ["P1", "P2", "P3"], "B": ["P4", "P5", "P6"]}
    )


def _units(orders):
    return [(sku, bag) for bag in orders for sku in orders[bag]]


SCENARIOS = {}


def scenario(name, pair=False, lookalike=None, skus=()):
    def wrap(fn):
        SCENARIOS[name] = (fn, pair, lookalike, skus)
        return fn

    return wrap


def _pack(c, units, wrong=()):
    for i, (sku, target) in enumerate(units, start=1):
        uid = f"u{i}"
        c.present(uid, sku, target)
        c.pick(uid)
        c.put(("B" if target == "A" else "A") if sku in wrong else target)


@scenario("clean")
def _clean(c, orders):
    units = _units(orders)
    c.rng.shuffle(units)
    _pack(c, units)


@scenario("swap")
def _swap(c, orders):
    _pack(
        c,
        [("P1", "A"), ("P4", "B"), ("P2", "A"), ("P5", "B"), ("P3", "A"), ("P6", "B")],
        wrong=("P2", "P5"),
    )


@scenario("swap_fix")
def _swap_fix(c, orders):
    _swap(c, orders)
    for uid, bag in (("u3", "A"), ("u4", "B")):
        c.pick(uid)
        c.put(bag)


@scenario("pair_swap_fix", pair=True)
def _pair(c, orders):
    _pack(c, [("P1", "A"), ("P4", "B")], wrong=("P1", "P4"))
    for uid, bag in (("u1", "A"), ("u2", "B")):
        c.pick(uid)
        c.put(bag)


@scenario("remove_return")
def _remove_return(c, orders):
    _pack(c, [("P1", "A"), ("P4", "B"), ("P2", "A")])
    c.pick("u1")
    c.to_table()
    c.pick("u1")
    c.put("A")
    _pack_more(c, [("P5", "B"), ("P3", "A"), ("P6", "B")], start=4)


def _pack_more(c, units, start):
    for i, (sku, target) in enumerate(units, start=start):
        uid = f"u{i}"
        c.present(uid, sku, target)
        c.pick(uid)
        c.put(target)


@scenario("extra_unit")
def _extra(c, orders):
    _pack(c, [("P1", "A"), ("P4", "B"), ("P2", "A"), ("P5", "B"), ("P3", "A"), ("P6", "B")])
    c.present("u7", "P1", "A")
    c.items["u7"]["target"] = "extra"
    c.pick("u7")
    c.put("A")
    c.pick("u7")
    c.to_table()


@scenario("hover")
def _hover(c, orders):
    units = _units(orders)
    for i, (sku, target) in enumerate(units, start=1):
        uid = f"u{i}"
        c.present(uid, sku, target)
        c.pick(uid)
        c.put(target, hover=("B" if target == "A" else "A") if i in (2, 5) else None)


@scenario("hidden")
def _hidden(c, orders):
    _pack(c, [("P1", "A"), ("P4", "B")])
    c.present("u3", "P2", "A")
    c.pick("u3")
    c.put("B", occlude=True)
    _pack_more(c, [("P5", "B"), ("P3", "A"), ("P6", "B")], start=4)


@scenario("unknown", skus=("X9",))
def _unknown(c, orders):
    _pack(c, [("P1", "A"), ("P4", "B"), ("P2", "A")])
    c.present("x1", "X9", "unknown", scan=False)
    c.pick("x1")
    c.put("B")
    _pack_more(c, [("P5", "B"), ("P3", "A"), ("P6", "B")], start=4)


@scenario("lookalike_swap", lookalike=("P2", "P5"))
def _lookalike(c, orders):
    _swap(c, orders)


def make_clip(out, name, seed, fps=FPS, split="fixture", layout="fixed"):
    """Write clip.mp4, plan.json, truth.json and boxes.jsonl.gz for one scripted scenario.

    layout="session" draws the bag and scan-pad geometry per seed (one seed = one session) from
    a separate generator, so the "fixed" layout reproduces earlier clips bit for bit.
    """
    import av

    fn, pair, lookalike, extra_skus = SCENARIOS[name]
    rng = np.random.default_rng(seed)
    zones, pad = (
        (ZONES, PAD) if layout == "fixed" else random_zones(np.random.default_rng(seed + 7919))
    )
    orders = _orders(pair)
    skus = sorted({s for bag in orders.values() for s in bag} | set(extra_skus))
    products = catalog(rng, skus, lookalike)
    look = Look(rng, zones, pad)
    c = Choreo(rng, products, look, fps=fps, pace=rng.uniform(0.8, 1.25))
    c.wait(1.2)  # empty table for background calibration
    fn(c, orders)
    c.wait(1.5)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    clip = f"{name}-s{seed}"
    with (
        av.open(str(out / "clip.mp4"), "w", format="mp4") as movie,
        gzip.open(out / "boxes.jsonl.gz", "wt") as boxes,
    ):
        stream = movie.add_stream("libx264", rate=fps)
        stream.width, stream.height, stream.pix_fmt = W, H, "yuv420p"
        stream.options = {"crf": "23", "preset": "veryfast"}
        stream.codec_context.time_base = Fraction(1, 1000)
        for i, state in enumerate(c.frames):
            frame, objects = render(look, products, state, rng)
            cv2.putText(
                frame,
                SIMULATED,
                (W - 118, H - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            ms = round(i * 1000 / fps)
            vf = av.VideoFrame.from_ndarray(frame, format="bgr24")
            vf.pts = ms
            movie.mux(stream.encode(vf))
            # The burned-in disclosure is not an object: mark it "don't care" for detection metrics.
            objects.append({"cls": IGNORE, "box": list(WATERMARK), "note": "disclosure overlay"})
            boxes.write(json.dumps({"ms": ms, "objects": objects}, separators=(",", ":")) + "\n")
        movie.mux(stream.encode())
    from .run import digest

    source = digest(out / "clip.mp4")
    wrong = {e["bag"] for e in c.truth if e["kind"] == "place" and e["bag"] != e["target"]}
    wrong |= {
        e["target"]
        for e in c.truth
        if e["kind"] == "place" and e["target"] in orders and e["bag"] != e["target"]
    }
    plan = {
        "version": 1,
        "clip": clip,
        "session": f"sim-{seed}",
        "split": split,
        "order_source": "simulated",
        "scan_source": "simulated",
        "source_sha256": source,
        "orders": orders,
        "zones": {k: [round(v, 4) for v in box] for k, box in zones.items()},
        "pad": [round(v, 4) for v in pad],
        "scans": c.scans,
    }
    truth = {
        "clip": clip,
        "session": f"sim-{seed}",
        "source_sha256": source,
        "label_source": "simulated",
        "clean_orders": sorted(set(orders) - wrong),
        "events": sorted(c.truth, key=lambda e: e["ms"]),
    }
    for path, obj in (("plan.json", plan), ("truth.json", truth)):
        (out / path).write_text(json.dumps(obj, indent=2) + "\n")
    return {"clip": clip, "frames": len(c.frames), "events": len(c.truth), "scans": len(c.scans)}


# ---------------------------------------------------------------------------------------------
# Detector training stills


def paste_packages(image, rng, avoid=(), count=(1, 4)):
    """Paste labelled procedural packets onto a real photo, away from the given (hand) boxes.

    Used when mixing real photos that carry hand labels only: without labelled packets in real
    photos, a detector learns "real-looking image => no packet" (measured: detector v4 found 0.1%
    of real packaged goods). Returns the image and YOLO labels (class 0, cx cy w h normalized).
    """
    image = image.copy()
    h, w = image.shape[:2]
    ids = np.zeros((h, w), np.uint8)
    labels = []
    for _ in range(int(rng.integers(count[0], count[1] + 1))):
        pw, ph = (
            int(rng.integers(int(0.12 * w), int(0.3 * w))),
            int(rng.integers(int(0.08 * h), int(0.2 * h))),
        )
        product = Product("P", package_texture(rng, pw, ph), package_mask(rng, pw, ph))
        for _ in range(20):
            cx, cy = rng.uniform(0.15 * w, 0.85 * w), rng.uniform(0.15 * h, 0.85 * h)
            box = (cx - pw * 0.7, cy - ph * 0.7, cx + pw * 0.7, cy + ph * 0.7)
            clear = all(
                min(box[2], r * w) <= max(box[0], x * w) or min(box[3], b * h) <= max(box[1], y * h)
                for x, y, r, b in avoid
            )
            if clear:
                x0, y0, x1, y1 = _paste(
                    image, ids, product, cx, cy, float(rng.uniform(-40, 40)), 0, 1
                )
                labels.append(
                    (PACKAGE, (x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h)
                )
                break
    return image, labels


def paste_hands(image, rng, crops, boxes, count=(1, 2), min_visible=0.4):
    """Paste real hand crops onto a real photo whose packets are labelled (`boxes`, normalized).

    The mirror of `paste_packages`: real packet photos carry no hands, so without this a
    detector learns "real-looking image => no hand". Hands may cover packets, as they do while
    packing; a packet left less than `min_visible` visible loses its label. Returns the image and
    YOLO labels for both classes (class, cx cy w h normalized).
    """
    image = image.copy()
    h, w = image.shape[:2]
    ids = np.zeros((h, w), np.uint8)
    labels = []
    for _ in range(int(rng.integers(count[0], count[1] + 1))):
        tex = _photo(rng, crops, 0, 0, keep_size=True)
        photo = {
            "tex": tex,
            "x": rng.uniform(0.1 * w, 0.9 * w),
            "y": rng.uniform(0.1 * h, 0.9 * h),
            "a": float(rng.uniform(0, 360)),
            "scale": rng.uniform(0.12, 0.25) * w / max(tex.shape[:2]),
        }
        box = _hand_photo(image, ids, photo)
        if box:
            x0, y0, x1, y1 = box
            labels.append(
                (HAND, (x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h)
            )
    covered = ids == HAND_ID
    for x, y, r, b in boxes:
        sl = (
            slice(int(y * h), max(int(y * h) + 1, int(b * h))),
            slice(int(x * w), max(int(x * w) + 1, int(r * w))),
        )
        if 1 - covered[sl].mean() >= min_visible:
            labels.append((PACKAGE, (x + r) / 2, (y + b) / 2, r - x, b - y))
    return image, labels


def random_zones(rng):
    gap = rng.uniform(0.04, 0.12)
    top = rng.uniform(0.03, 0.12)
    bottom = rng.uniform(0.5, 0.66)
    left = rng.uniform(0.02, 0.08)
    width = (1 - 2 * left - gap) / 2
    a = (left, top, left + width, bottom)
    b = (left + width + gap, top, 1 - left, bottom)
    pad = (rng.uniform(0.28, 0.36), bottom + 0.05, rng.uniform(0.64, 0.72), 0.97)
    return {"A": a, "B": b}, pad


def random_still(rng, w=W, h=H, assets=None):
    """One domain-randomized frame with YOLO labels (cls cx cy w h, normalized).

    With `assets`, real fruit/vegetable crops are added as unlabelled distractors (hard
    negatives): things on a packing table that are not packets must not become packets.
    """
    zones, pad = random_zones(rng)
    look = Look(rng, zones, pad, w, h)
    skus = [f"S{i}" for i in range(int(rng.integers(1, 9)))]
    products = catalog(rng, skus, assets=assets) if skus else {}
    items = {}
    for i, sku in enumerate(skus):
        where = rng.choice(["A", "B", "table", "pad"], p=[0.3, 0.3, 0.15, 0.25])
        if where in zones:
            x, y, r, b = _px(zones[where], w, h)
        elif where == "pad":
            x, y, r, b = _px(pad, w, h)
        else:
            x, y, r, b = 20, int(h * 0.6), w - 20, h - 20
        items[f"i{i}"] = {
            "sku": sku,
            "x": rng.uniform(x + 40, max(x + 41, r - 40)),
            "y": rng.uniform(y + 35, max(y + 36, b - 35)),
            "a": float(rng.uniform(-35, 35)),
            "z": 0.0,
            "speed": 0,
        }

    if assets:
        for j in range(int(rng.integers(0, 5))):
            size = int(rng.integers(45, 130))
            tex = _photo(rng, assets["distractors"], size, size)
            mask = np.zeros((size, size), np.uint8)
            cv2.ellipse(
                mask,
                (size // 2, size // 2),
                (size // 2 - 1, int(size * rng.uniform(0.3, 0.5))),
                float(rng.uniform(0, 180)),
                0,
                360,
                255,
                -1,
                cv2.LINE_AA,
            )
            products[f"D{j}"] = Product(f"D{j}", tex, mask)
            x, y, r, b = (
                (20, int(h * 0.55), w - 20, h - 20)
                if rng.random() < 0.6
                else _px(zones[str(rng.choice(["A", "B"]))], w, h)
            )
            items[f"d{j}"] = {
                "sku": f"D{j}",
                "x": rng.uniform(x + 40, max(x + 41, r - 40)),
                "y": rng.uniform(y + 35, max(y + 36, b - 35)),
                "a": float(rng.uniform(-90, 90)),
                "z": 0.0,
                "speed": 0,
                "label": False,
            }
    hand = None
    if rng.random() < 0.75:
        if items and rng.random() < 0.6:
            uid = str(rng.choice(list(items)))
            items[uid]["z"] = float(rng.uniform(5, 30))
            items[uid]["speed"] = float(rng.uniform(0, 14))
            hx, hy = items[uid]["x"], items[uid]["y"] + 6
            grip = True
        else:
            hx, hy, grip = rng.uniform(60, w - 60), rng.uniform(60, h - 30), rng.random() < 0.4
        hand = {"x": hx, "y": hy, "grip": grip, "entry": hx + rng.uniform(-150, 150)}
    hand_photos = []
    if assets and assets.get("hands"):
        # Real hands from photos of other people: replace the drawn hand most of the time and
        # sometimes add a second one, so "hand" is learned from real skin, nails and sleeves.
        spots = [(hand["x"], hand["y"])] if hand and rng.random() < 0.7 else []
        if hand and spots:
            hand = None
        if rng.random() < 0.35:
            spots.append((rng.uniform(60, w - 60), rng.uniform(60, h - 30)))
        for x, y in spots:
            tex = _photo(rng, assets["hands"], 0, 0, keep_size=True)
            size = rng.uniform(70, 150)
            hand_photos.append(
                {
                    "tex": tex,
                    "x": x,
                    "y": y,
                    "a": float(rng.uniform(0, 360)),
                    "scale": size / max(tex.shape[:2]),
                }
            )
    occluder = None
    if rng.random() < 0.08:
        ox, oy = rng.uniform(0, w), rng.uniform(0, h)
        occluder = (ox - 90, oy - 70, ox + 90, oy + 70)
    frame, objects = render(
        look,
        products,
        {"items": items, "hand": hand, "hand_photos": hand_photos, "occluder": occluder},
        rng,
    )
    if rng.random() < 0.3:
        k = int(rng.choice([3, 5]))
        frame = cv2.GaussianBlur(frame, (k, k), 0)
    if rng.random() < 0.5:
        q = int(rng.integers(35, 90))
        frame = cv2.imdecode(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, q])[1], 1)
    labels = []
    for o in objects:
        if o["cls"] == PACKAGE and o["vis"] < 0.35:
            continue
        x, y, r, b = (min(1.0, max(0.0, v)) for v in o["box"])
        if r - x > 0.005 and b - y > 0.005:
            labels.append((o["cls"], (x + r) / 2, (y + b) / 2, r - x, b - y))
    return frame, labels


def export_yolo(out, n_train=3000, n_val=400, seed=0):
    """Write an Ultralytics-format dataset of domain-randomized stills."""
    out = Path(out)
    rng = np.random.default_rng(seed)
    counts = {}
    for split, n in (("train", n_train), ("val", n_val)):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        boxes = 0
        for i in range(n):
            frame, labels = random_still(rng)
            cv2.imwrite(
                str(out / "images" / split / f"{i:05d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92]
            )
            (out / "labels" / split / f"{i:05d}.txt").write_text(
                "".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in labels)
            )
            boxes += len(labels)
        counts[split] = {"images": n, "boxes": boxes}
    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\n"
        "names:\n  0: package\n  1: hand\n"
    )
    (out / "PROVENANCE.txt").write_text(
        "SIMULATED: procedurally generated by checkmate.synth (domain randomization). "
        f"seed={seed}. Not captured footage.\n"
    )
    return counts


# ---------------------------------------------------------------------------------------------
# Evaluation dataset


def _clip_job(args):
    out, name, seed, layout = args
    return make_clip(Path(out) / f"{name}-s{seed}", name, seed, layout=layout)


def build_dataset(out, seeds_by_split, scenarios=None, workers=8, layout="fixed"):
    """Scripted clips for every scenario and seed, with a manifest recording each clip's split.

    Splits are by whole clip and by seed (one seed = one simulated session): no test clip
    shares a seed with a development clip.
    """
    from multiprocessing import Pool

    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    scenarios = list(scenarios or SCENARIOS)
    jobs, split_of = [], {}
    for split, seeds in seeds_by_split.items():
        for seed in seeds:
            for name in scenarios:
                jobs.append((str(out), name, seed, layout))
                split_of[f"{name}-s{seed}"] = split
    with Pool(workers) as pool:
        clips = pool.map(_clip_job, jobs)
    manifest = {
        "provenance": SIMULATED,
        "generator": "checkmate.synth",
        "note": "Procedurally rendered scenes with scripted events. Not captured footage.",
        "splits": {k: sorted(v) for k, v in seeds_by_split.items()},
        "layout": layout,
        "clips": [{**c, "split": split_of[c["clip"]]} for c in clips],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
