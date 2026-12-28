"""The tray icon's picture, drawn with the standard library alone.

Status lights on a dark tile, or Unsloth's sticker with the lights as a badge. Shapes are worked
out pixel by pixel from their distance to the edge, so every edge comes out smooth.
"""

from __future__ import annotations

import math
import struct
import zlib
from functools import lru_cache
from pathlib import Path

TILE = 64  # the measures below are for a 64 px icon; other sizes are scaled from it
RGB = tuple[int, int, int]


class Picture:
    """A square of RGBA pixels."""

    def __init__(self, size: int) -> None:
        self.size = size
        self.data = bytearray(size * size * 4)

    def getpixel(self, x: int, y: int) -> tuple[int, int, int, int]:
        at = (y * self.size + x) * 4
        return tuple(self.data[at:at + 4])  # type: ignore[return-value]

    def paint(self, box: tuple[float, float, float, float], rgb: RGB, cover) -> None:
        """Lay `rgb` over the pixels in `box`; cover(x, y) says how much, 0 to 1, at a pixel's centre."""
        n, k = self.size, TILE / self.size
        x0, y0 = (max(0, math.floor(v / k)) for v in box[:2])
        x1, y1 = (min(n, math.ceil(v / k)) for v in box[2:])
        for j in range(y0, y1):
            for i in range(x0, x1):
                a = cover((i + 0.5) * k, (j + 0.5) * k)
                if a > 0:
                    self.blend((j * n + i) * 4, rgb, min(1.0, a))

    def blend(self, at: int, rgb: RGB, a: float) -> None:
        d = self.data
        under = d[at + 3] / 255 * (1 - a)
        total = a + under
        for c in range(3):
            d[at + c] = round((rgb[c] * a + d[at + c] * under) / total)
        d[at + 3] = round(total * 255)

    def icon_bits(self) -> bytes:
        """The picture as Windows keeps an icon: a header, BGRA rows from the bottom up, and an empty mask."""
        n = self.size
        rows = bytearray()
        for y in reversed(range(n)):
            row = self.data[y * n * 4:(y + 1) * n * 4]
            row[0::4], row[2::4] = row[2::4], row[0::4]
            rows += row
        mask = bytes((n + 31) // 32 * 4 * n)
        return struct.pack("<IiiHHIIiiII", 40, n, n * 2, 1, 32, 0, len(rows) + len(mask), 0, 0, 0, 0) + rows + mask


def _dot(cx: float, cy: float, r: float, soft: float, strength: float = 1.0):
    """A round spot that fades out over `soft` either side of its edge."""
    def cover(x: float, y: float) -> float:
        t = min(1.0, max(0.0, (r + soft - math.hypot(x - cx, y - cy)) / (2 * soft)))
        return strength * t * t * (3 - 2 * t)
    return cover


def _tile(x0: float, y0: float, x1: float, y1: float, r: float):
    """A rectangle with round corners."""
    def cover(x: float, y: float) -> float:
        dx, dy = max(x0 + r - x, x - x1 + r), max(y0 + r - y, y - y1 + r)
        edge = math.hypot(max(dx, 0), max(dy, 0)) + min(max(dx, dy), 0) - r
        return 0.5 - edge
    return cover


def _lights(pic: Picture, segments, x0: float, y0: float, size: float, gap: float, glow: float) -> None:
    """One whole round dot per GPU. A lit one has a halo: a bright inner ring and a wide soft glow."""
    r, pad = size / 2, max(6, size * 0.55)
    dots = [(x0 + r + k * (size + gap), y0 + r, rgb, lit) for k, (rgb, lit) in enumerate(segments)]
    for spread, strength, blur in ((pad * 0.45, 0.67, pad * 0.42), (pad * 0.15, 0.94, pad * 0.18)):
        for cx, cy, rgb, lit in dots:
            if lit:
                soft = max(1.0, blur) * 1.6
                reach = r + spread * glow - soft * 0.45
                e = reach + soft
                pic.paint((cx - e, cy - e, cx + e, cy + e), rgb, _dot(cx, cy, reach, soft, strength * glow * 0.85))
    for cx, cy, rgb, _ in dots:
        pic.paint((cx - r - 1, cy - r - 1, cx + r + 1, cy + r + 1), rgb, _dot(cx, cy, r, 0.6))


# Dot size and gap for 1, 2 and 3 GPUs: plain icon, then the badge on Unsloth's sticker.
# (About 1.5x the first version, at the user's request.)
_PLAIN = {1: (40, 0), 2: (24, 5), 3: (16, 3)}
_BADGE = {1: (28, 0), 2: (18, 3), 3: (13, 3)}


@lru_cache(maxsize=64)  # the glow pulses through the same few pictures
def draw(segments: tuple[tuple[RGB, bool], ...], sticker: Path | None = None, glow: float = 1.0,
         size: int = TILE) -> Picture:
    segments = segments[:3]
    n, pic = len(segments), Picture(size)
    art = _sticker(sticker) if sticker else None
    if art is None:
        pic.paint((2, 2, 62, 62), (24, 24, 27), _tile(2, 2, 62, 62, 14))
        dot, gap = _PLAIN[n]
        _lights(pic, segments, 32 - (n * dot + (n - 1) * gap) / 2, 32 - dot / 2, dot, gap, glow)
        return pic
    _stamp(pic, art)
    dot, gap = _BADGE[n]
    x0, y0 = 63 - (n * dot + (n - 1) * gap) - 6, 63 - dot - 6
    # a dark ring, or a pill for several GPUs, keeps the badge visible on the sticker
    pic.paint((x0, y0, 64, 64), (24, 24, 24), _tile(x0, y0, 64, 64, (dot + 6) / 2))
    _lights(pic, segments, x0 + 3.5, y0 + 3.5, dot, gap, glow)
    return pic


def _stamp(pic: Picture, art: tuple[int, int, bytes], room: int = 60) -> None:
    """Shrink the sticker into the top left `room` px of the icon; each pixel averages those it covers."""
    w, h, src = art
    n = round(room * pic.size / TILE)
    for j in range(n):
        ys = range(j * h // n, max(j * h // n + 1, (j + 1) * h // n))
        for i in range(n):
            xs = range(i * w // n, max(i * w // n + 1, (i + 1) * w // n))
            total = [0, 0, 0, 0]
            for y in ys:
                for x in xs:
                    r, g, b, a = src[(y * w + x) * 4:(y * w + x) * 4 + 4]
                    total[0] += r * a
                    total[1] += g * a
                    total[2] += b * a
                    total[3] += a
            if total[3]:
                rgb = tuple(round(c / total[3]) for c in total[:3])
                pic.blend((j * pic.size + i) * 4, rgb, total[3] / 255 / (len(xs) * len(ys)))


@lru_cache(maxsize=2)
def _sticker(path: Path) -> tuple[int, int, bytes] | None:
    try:
        return read_png(path.read_bytes())
    except (OSError, ValueError, IndexError, struct.error, zlib.error):
        return None  # not a picture we can read: use the plain icon


def read_png(raw: bytes) -> tuple[int, int, bytes]:
    """Width, height and RGBA pixels of an ordinary 8-bit PNG (colour, with alpha, or with a palette)."""
    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG")
    at, packed, palette, clear = 8, b"", b"", b""
    w = h = depth = kind = laced = 0
    while at + 8 <= len(raw):
        length, name = struct.unpack(">I4s", raw[at:at + 8])
        body = raw[at + 8:at + 8 + length]
        at += length + 12
        if name == b"IHDR":
            w, h, depth, kind, _, _, laced = struct.unpack(">IIBBBBB", body)
        elif name == b"PLTE":
            palette = body
        elif name == b"tRNS":
            clear = body
        elif name == b"IDAT":
            packed += body
    step = {2: 3, 3: 1, 6: 4}.get(kind)
    if step is None or depth != 8 or laced or not 0 < w * h <= 1 << 20:
        raise ValueError("a kind of PNG this does not read")
    stride, out = w * step, bytearray()
    want = h * (stride + 1)
    data = zlib.decompressobj().decompress(packed, want)
    if len(data) < want:
        raise ValueError("the PNG is cut short")
    before = bytearray(stride)
    for y in range(h):
        how, row = data[y * (stride + 1)], bytearray(data[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
        for i in range(stride):
            left, up = row[i - step] if i >= step else 0, before[i]
            corner = before[i - step] if i >= step else 0
            if how == 1:
                add = left
            elif how == 2:
                add = up
            elif how == 3:
                add = (left + up) // 2
            elif how == 4:
                guess = left + up - corner
                add = min((left, up, corner), key=lambda v, g=guess: abs(g - v))
            else:
                add = 0
            row[i] = (row[i] + add) & 255
        before = row
        if kind == 6:
            out += row
        elif kind == 2:
            for i in range(0, stride, 3):
                out += row[i:i + 3] + b"\xff"
        else:
            for p in row:
                out += palette[p * 3:p * 3 + 3] + (clear[p:p + 1] or b"\xff")
    return w, h, bytes(out)
