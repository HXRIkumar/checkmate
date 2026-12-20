"""Annotate the recording that produced the trace. No resynthesized motion or audio."""

import gzip
import json
from collections import Counter, deque
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import av
import cv2
from PIL import Image, ImageDraw, ImageFont

from .ledger import MAX_GAP_MS
from .media import decode
from .run import audit, digest, read_plan

BG = "#101919"
PANEL = "#192626"
INK = "#FAFCF9"
MUTED = "#B2C4C0"
GREEN = "#90EDB8"
RED = "#FF907D"
GOLD = "#FFD47C"
BAG = {"A": "#66D8F1", "B": "#FFC678"}
SIZE = (1600, 900)


@lru_cache(maxsize=48)
def font(size, style):
    variants = {
        "text": ("Avenir Next.ttc", 5),
        "bold": ("Avenir Next.ttc", 2),
        "title": ("Avenir Next.ttc", 0),
        "mono": ("Menlo.ttc", 0),
    }
    family, index = variants[style]
    try:
        return ImageFont.truetype(str(Path("/System/Library/Fonts") / family), size, index=index)
    except OSError:
        try:
            return ImageFont.truetype("DejaVuSans.ttf", size)
        except OSError:
            return ImageFont.load_default(size)


def write(draw, x, y, text, size=22, fill=INK, style="text", limit=1400):
    face = font(size, style)
    text = str(text)
    while size > 15 and draw.textlength(text, font=face) > limit:
        size -= 1
        face = font(size, style)
    if draw.textlength(text, font=face) > limit:
        while text and draw.textlength(text + "…", font=face) > limit:
            text = text[:-1]
        text += "…"
    draw.text((x, y), text, font=face, fill=fill, anchor="lt")


def actions(state, last_fix, ms, name=str, unit_name=str):
    if state["reviews"]:
        return (
            "CHECK BEFORE SEALING",
            GOLD,
            [f"{unit_name(r['unit'])}  /  {r['reason']}" for r in state["reviews"]],
        )
    if state["warnings"]:
        lines = []
        for w in state["warnings"]:
            sku = name(w["sku"])
            if w["action"] == "return":
                lines.append(f"Return extra {sku} to the table")
            elif w["action"] == "place":
                lines.append(f"Place {sku} in {w['target']}")
            else:
                lines.append(f"Move {sku} from {w['bag']} to {w['target']}")
        return "CORRECTION NEEDED", RED, lines
    if (
        last_fix
        and ms - last_fix["ms"] < 1700
        and last_fix["sku"] in state["contents"][last_fix["bag"]]
    ):
        fixed = f"{name(last_fix['sku'])} confirmed in {last_fix['bag']}"
        return "CORRECTION VERIFIED", GREEN, [fixed]
    if state["status"] == "verified":
        return "ORDERS MATCH", GREEN, ["Both orders match the visible contents"]
    return "PACKING", MUTED, ["Waiting for a clear, stable placement"]


class Overlay:
    def __init__(self, plan, report, products=None):
        self.plan = plan
        self.report = report
        self.products = products or {}  # SKU -> display name, e.g. {"P2": "Sticky notes"}
        self.names = {s["unit"]: self.label(s["sku"]) for s in plan["scans"]}
        self.trails = {}
        self.fixes = deque(e for e in report["events"] if e["kind"] == "corrected")
        self.last_fix = None
        self.tracks = {}

    def label(self, sku):
        return self.products.get(sku, sku)

    def _inventory(self, draw, state, bag, top):
        x = 1152
        draw.rectangle((1124, top, 1560, top + 285), PANEL)
        draw.rectangle((1124, top, 1130, top + 285), BAG[bag])
        contents = Counter(state["contents"][bag])
        order = Counter(self.plan["orders"][bag])
        write(draw, x, top + 24, f"Order {bag}", 32, BAG[bag], "title")
        write(draw, x + 246, top + 32, "SEEN / DUE", 18, MUTED, "mono")
        draw.line((x, top + 76, 1532, top + 76), "#3C5350", 1)
        keys = list(order.keys() | contents.keys())
        keys.sort(key=lambda k: (k not in order, k))
        for i, sku in enumerate(keys[:5]):
            if i == 4 and len(keys) > 5:
                write(draw, x, top + 95 + i * 37, f"+ {len(keys) - 4} more products", 18, MUTED)
                break
            count = contents[sku]
            need = order[sku]
            color = GREEN if count == need else (RED if count > need else MUTED)
            write(draw, x, top + 95 + i * 37, self.label(sku), 23, INK, "bold", 238)
            write(draw, x + 277, top + 97 + i * 37, f"{count} / {need}", 21, color, "mono", 108)

    def frame(self, image, row):
        ms, state = row["ms"], row["state"]
        while self.fixes and self.fixes[0]["ms"] <= ms:
            self.last_fix = self.fixes.popleft()
        canvas = Image.new("RGB", SIZE, BG)
        draw = ImageDraw.Draw(canvas)
        scale = min(1056 / image.shape[1], 594 / image.shape[0])
        w, h = round(image.shape[1] * scale), round(image.shape[0] * scale)
        left, top = 40 + (1056 - w) // 2, 102 + (594 - h) // 2
        picture = cv2.cvtColor(cv2.resize(image, (w, h)), cv2.COLOR_BGR2RGB)
        canvas.paste(Image.fromarray(picture), (left, top))

        def box(rect):
            x, y, r, b = rect
            return round(left + x * w), round(top + y * h), round(left + r * w), round(top + b * h)

        write(draw, 40, 32, "CHECKMATE", 36, INK, "title")
        write(draw, 300, 43, self.report["input_kind"].upper(), 20, MUTED, "mono", 343)
        sources = f"ORDERS {self.plan['order_source'].upper()}    SCANS {self.plan['scan_source'].upper()}"
        write(draw, 660, 43, sources, 19, INK, "mono", 632)
        write(
            draw,
            1377,
            36,
            f"{ms // 60000:02d}:{(ms // 1000) % 60:02d}.{ms % 1000:03d}",
            25,
            INK,
            "mono",
            183,
        )
        for bag, rect in self.plan["zones"].items():
            x, y, r, b = box(rect)
            draw.rectangle((x, y, r, b), outline=BAG[bag], width=2)
            draw.rectangle((x, y, x + 35, y + 35), BAG[bag])
            write(draw, x + 9, y + 6, bag, 22, BG, "title")
        x, y, r, b = box(self.plan["pad"])
        draw.rectangle((x, y, r, b), outline="#E0E7DF", width=1)
        draw.rectangle((x, y, x + 78, y + 24), BG)
        write(draw, x + 7, y + 5, "SCAN", 16, INK, "mono")
        current = {o["unit"] for o in row["observations"]}
        self.trails = {k: v for k, v in self.trails.items() if k in current}
        reviews = {v["unit"] for v in state["reviews"]}
        warnings = {v["unit"] for v in state["warnings"]}
        for obs in row["observations"]:
            unit = obs["unit"]
            x, y, r, b = box(obs["box"])
            color = (
                GOLD if unit in reviews or not obs["clear"] else RED if unit in warnings else GREEN
            )
            trail = self.trails.setdefault(unit, deque())
            while trail and (ms - trail[0][0] > 1300 or ms - trail[-1][0] > MAX_GAP_MS):
                trail.popleft()
            if unit in reviews or obs["quality"] < 0.5:
                trail.clear()
            else:
                trail.append((ms, ((x + r) // 2, (y + b) // 2)))
            if len(trail) > 1:
                draw.line([point for _, point in trail], color, width=3)
            draw.rectangle((x, y, r, b), outline=color, width=3)
            name = self.names.get(unit, "?")
            tag = min(215, round(draw.textlength(name, font=font(17, "bold"))) + 20)
            tx, ty = min(x, left + w - tag), max(top, y - 26)
            draw.rectangle((tx, ty, tx + tag, ty + 26), BG)
            write(draw, tx + 8, ty + 5, name, 17, color, "bold", tag - 14)
        perceived = self.tracks.get(ms)
        if perceived:
            # Learned runs: hands (thin, dotted outline) and packages not yet tied to a scan.
            bound = {box(o["box"]) for o in row["observations"]}
            for t in perceived["tracks"]:
                if not t[6]:
                    continue
                rect = box(t[1:5])
                if t[5] == 1:
                    x, y, r, b = rect
                    for i in range(x, r, 10):
                        draw.line((i, y, min(i + 5, r), y), "#E8B4F8", 2)
                        draw.line((i, b, min(i + 5, r), b), "#E8B4F8", 2)
                    for j in range(y, b, 10):
                        draw.line((x, j, x, min(j + 5, b)), "#E8B4F8", 2)
                        draw.line((r, j, r, min(j + 5, b)), "#E8B4F8", 2)
                    write(draw, x + 3, b + 3, "hand", 14, "#E8B4F8", "mono")
                elif rect not in bound:
                    draw.rectangle(rect, outline="#7F8F8C", width=1)
                    write(draw, rect[0] + 3, rect[3] + 3, f"#{t[0]}", 13, "#9FB0AC", "mono")
        self._inventory(draw, state, "A", 102)
        self._inventory(draw, state, "B", 411)

        def unit_name(unit):
            return self.names.get(unit, unit)

        title, color, lines = actions(state, self.last_fix, ms, self.label, unit_name)
        draw.line((40, 729, 1560, 729), "#435351", 1)
        write(draw, 40, 767, title, 24, color, "title", 370)
        write(draw, 40, 813, "OBSERVED CONTENTS ONLY", 17, MUTED, "mono")
        if len(lines) > 2:
            lines = [lines[0], f"{len(lines) - 1} further checks in the event log"]
        for i, line in enumerate(lines):
            write(draw, 432, 756 + i * 52 if len(lines) > 1 else 780, line, 34, INK, "bold", 1100)
        return canvas


def render(run, source, out, products=None):
    report = audit(run)
    if report["tracker"] == "none" or digest(source) != report["source_sha256"]:
        raise ValueError("rendering requires the original analysed video")
    if out.suffix.lower() != ".mp4":
        raise ValueError("choose a new .mp4 path")
    plan, _ = read_plan(run / "plan.json")
    overlay = Overlay(plan, report, products)
    tracks = run / "tracks.jsonl.gz"
    if tracks.is_file():
        with gzip.open(tracks, "rt") as f:
            overlay.tracks = {row["ms"]: row for row in map(json.loads, f)}
    with (
        gzip.open(run / "trace.jsonl.gz", "rt") as trace,
        out.open("xb") as target,
        av.open(target, mode="w", format="mp4") as movie,
    ):
        stream = movie.add_stream("libx264", rate=30)
        stream.width, stream.height = SIZE
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "18", "preset": "fast"}
        stream.codec_context.time_base = Fraction(1, 1000)
        for (ms, image), row in zip(
            decode(source, report["max_width"]), map(json.loads, trace), strict=True
        ):
            if ms != row["ms"]:
                raise ValueError("video and trace timestamps disagree")
            frame = av.VideoFrame.from_image(overlay.frame(image, row))
            frame.pts = ms
            frame.time_base = Fraction(1, 1000)
            movie.mux(stream.encode(frame))
        movie.mux(stream.encode())
