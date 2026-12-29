"""Small 2D animation engine: shapes, cel shading, light maps, text, post, encoding."""

from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

try:  # pycairo (has Windows wheels) or cairocffi (Linux)
    import cairo
except ImportError:
    import cairocffi as cairo
import itertools

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1080, 1920, 30
REPO_FONTS = Path(__file__).resolve().parents[2] / "assets" / "fonts"
INK = (0.045, 0.045, 0.06)


# ---------- timing ----------


def clamp(x, a=0.0, b=1.0):
    return a if x < a else b if x > b else x


def smooth(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def seg(t, a, b):
    return smooth((t - a) / (b - a))


def ease_out(x):
    x = clamp(x)
    return 1 - (1 - x) ** 3


def ease_in(x):
    x = clamp(x)
    return x**3


def back_out(x, k=1.70158):
    """Overshoots a little and settles: for snappy moves."""
    x = clamp(x) - 1
    return 1 + (k + 1) * x**3 + k * x**2


def lerp(a, b, k):
    return a + (b - a) * k


def mix_pose(p, q, k):
    return {j: lerp(p[j], q.get(j, p[j]), k) for j in p}


def keyed(keys, t, ease=smooth):
    """keys: [(time, pose dict)], returns the blended pose at t."""
    if t <= keys[0][0]:
        return dict(keys[0][1])
    for (t0, p0), (t1, p1) in itertools.pairwise(keys):
        if t < t1:
            return mix_pose(p0, p1, ease((t - t0) / (t1 - t0)))
    return dict(keys[-1][1])


def wobble(t, seed, hz=1.0):
    """Smooth pseudo-random -1..1 (sum of sines), for handheld drift and tremble."""
    return (
        math.sin(t * hz * 2.1 + seed) * 0.5
        + math.sin(t * hz * 3.7 + seed * 1.7) * 0.3
        + math.sin(t * hz * 6.3 + seed * 2.3) * 0.2
    )


def decay_osc(t, t0, hz=6.0, damp=5.0):
    """A damped spring after an impulse at t0 (0 before)."""
    if t < t0:
        return 0.0
    d = t - t0
    return math.exp(-d * damp) * math.sin(d * hz * 2 * math.pi)


# ---------- shapes ----------


def rrect(c, x, y, w, h, r):
    r = min(r, w / 2, h / 2)
    c.new_sub_path()
    c.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    c.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    c.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    c.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    c.close_path()


def capsule(c, p0, r0, p1, r1):
    """A tapered capsule path between two circles."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    d = math.hypot(dx, dy)
    if d < 1e-3:
        c.new_sub_path()
        c.arc(p0[0], p0[1], max(r0, r1), 0, 2 * math.pi)
        return
    th = math.atan2(dy, dx)
    phi = math.asin(clamp((r0 - r1) / d, -0.99, 0.99))
    a = math.pi / 2 + phi
    c.new_sub_path()
    c.arc(p1[0], p1[1], r1, th - a, th + a)
    c.arc(p0[0], p0[1], r0, th + a, th + 2 * math.pi - a)
    c.close_path()


def circle(c, x, y, r):
    c.new_sub_path()
    c.arc(x, y, r, 0, 2 * math.pi)
    c.close_path()


def ellipse(c, x, y, rx, ry, rot=0.0):
    c.save()
    c.translate(x, y)
    c.rotate(rot)
    c.scale(max(rx, 0.01), max(ry, 0.01))
    c.new_sub_path()
    c.arc(0, 0, 1, 0, 2 * math.pi)
    c.close_path()
    c.restore()


def poly(c, pts):
    c.new_sub_path()
    c.move_to(*pts[0])
    for p in pts[1:]:
        c.line_to(*p)
    c.close_path()


def darker(rgb, k):
    return tuple(v * k for v in rgb)


# ---------- hand-drawn treatment ----------
# "clean" draws perfect vector shapes. "sketch" redraws every contour through jittered points
# (re-seeded STYLE["fps"] times a second: line boil), hatches the shadow side, adds a faint
# second pencil pass, and Post lays paper grain over the frame.
STYLE = {"sketch": False, "tick": 0, "count": 0, "fps": 12, "amp": 1.0}


def begin_frame(t, sketch):
    STYLE["sketch"] = sketch
    STYLE["tick"] = int(t * STYLE["fps"])
    STYLE["count"] = 0


def _seed():
    STYLE["count"] += 1
    return (STYLE["tick"] * 7919 + STYLE["count"] * 104729) % (2**32)


def _subpaths(c):
    """The current path, flattened, as [(points array, closed)]."""
    out, cur, closed = [], [], False
    for kind, pts in c.copy_path_flat():
        if kind == 0:  # move_to
            if len(cur) > 1:
                out.append((np.array(cur), closed))
            cur, closed = [pts[:2]], False
        elif kind == 1:  # line_to
            cur.append(pts[:2])
        elif kind == 3:  # close_path
            closed = True
    if len(cur) > 1:
        out.append((np.array(cur), closed))
    return out


def _resample(pts, closed, step):
    if closed:
        pts = np.vstack([pts, pts[:1]])
    seglen = np.hypot(*np.diff(pts, axis=0).T)
    total = float(seglen.sum())
    if total < 1e-6:
        return pts
    n = max(4, int(total / step))
    d = np.concatenate([[0.0], np.cumsum(seglen)])
    u = np.linspace(0, total, n, endpoint=not closed)
    return np.stack([np.interp(u, d, pts[:, 0]), np.interp(u, d, pts[:, 1])], axis=1)


def _jitter(pts, amp, rng):
    """Smooth wobble: random offsets at coarse knots, interpolated along the line."""
    n = len(pts)
    knots = max(2, n // 3)
    k = np.linspace(0, n - 1, knots)
    off = rng.normal(0, amp, (knots, 2))
    i = np.arange(n)
    return pts + np.stack([np.interp(i, k, off[:, 0]), np.interp(i, k, off[:, 1])], axis=1)


def _curve(c, pts, closed):
    """Catmull-Rom through the points, as cubic Beziers."""
    n = len(pts)
    if n < 3:
        c.move_to(*pts[0])
        for q in pts[1:]:
            c.line_to(*q)
        return
    c.move_to(*pts[0])
    last = n if closed else n - 1
    for i in range(last):
        p0 = pts[(i - 1) % n] if (closed or i > 0) else pts[0]
        p1, p2 = pts[i], pts[(i + 1) % n]
        p3 = pts[(i + 2) % n] if (closed or i + 2 < n) else pts[-1]
        c.curve_to(
            p1[0] + (p2[0] - p0[0]) / 6,
            p1[1] + (p2[1] - p0[1]) / 6,
            p2[0] - (p3[0] - p1[0]) / 6,
            p2[1] - (p3[1] - p1[1]) / 6,
            p2[0],
            p2[1],
        )
    if closed:
        c.close_path()


def _sketched(c, subs, amp, rng, step=11.0, shape_rng=None):
    """Build a jittered copy of flattened subpaths as the current path; returns it for reuse.
    shape_rng adds a slow, unchanging wobble (the shape is not perfectly round), rng the boil."""
    c.new_path()
    made = []
    for pts, closed in subs:
        q = _resample(pts, closed, step)
        if shape_rng is not None and len(q) > 12:
            n = len(q)
            knots = max(3, n // 10)
            kk = np.linspace(0, n - 1, knots)
            off = shape_rng.normal(0, 2.4 * amp * STYLE["amp"], (knots, 2))
            i = np.arange(n)
            q = q + np.stack([np.interp(i, kk, off[:, 0]), np.interp(i, kk, off[:, 1])], axis=1)
        q = _jitter(q, amp * STYLE["amp"], rng)
        made.append((q, closed))
        _curve(c, q, closed)
    return made


def _replay(c, made, dx=0.0, dy=0.0):
    c.new_path()
    for q, closed in made:
        _curve(c, q + np.array((dx, dy)), closed)


def _brush(c, made, width, light, rng, rgb=INK, alpha=1.0):
    """Ink with a living line weight: thicker on the side away from the light, varying along
    the stroke like a brush, tapering at the ends of open lines."""
    lx, ly = light
    ll = math.hypot(lx, ly) or 1.0
    lx, ly = lx / ll, ly / ll
    c.new_path()
    for q, closed in made:
        n = len(q)
        if n < 3:
            continue
        if closed:
            tang = np.roll(q, -1, axis=0) - np.roll(q, 1, axis=0)
            area = np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1])
        else:
            tang = np.gradient(q, axis=0)
            area = 1.0
        tl = np.hypot(tang[:, 0], tang[:, 1]) + 1e-9
        nx, ny = -tang[:, 1] / tl, tang[:, 0] / tl
        if area > 0:  # make the normals point outwards
            nx, ny = -nx, -ny
        away = np.clip(-(nx * lx + ny * ly), 0, 1)  # 1 on the shadow side
        knots = max(2, n // 6)
        kk = np.linspace(0, n - 1, knots)
        vary = np.interp(np.arange(n), kk, rng.uniform(-1, 1, knots))
        w = width * (0.62 + 0.22 * vary + 0.55 * away)
        if not closed:
            u = np.linspace(0, 1, n)
            w = w * np.clip(np.sin(np.pi * u) * 1.6, 0.25, 1.0)
        off = np.stack([nx * w / 2, ny * w / 2], axis=1)
        outer, inner = q + off, q - off
        if closed:
            _curve(c, outer, True)
            _curve(c, inner[::-1], True)
        else:
            _curve(c, np.vstack([outer, inner[::-1]]), True)
    c.set_source_rgba(*rgb, alpha)
    c.set_fill_rule(cairo.FILL_RULE_WINDING)
    c.fill()


def _hatch(c, made, rgb, gap=7.0, angle=0.8, alpha=0.5, rng=None):
    pts = np.vstack([q for q, _ in made])
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    cx, cy, r = (x0 + x1) / 2, (y0 + y1) / 2, math.hypot(x1 - x0, y1 - y0) / 2 + 2
    ux, uy = math.cos(angle), math.sin(angle)
    c.set_source_rgba(*rgb, alpha)
    c.set_line_width(1.6)
    for k in np.arange(-r, r, gap):
        jx, jy = rng.normal(0, 0.8, 2) if rng is not None else (0, 0)
        ox, oy = cx - uy * k + jx, cy + ux * k + jy
        c.move_to(ox - ux * r, oy - uy * r)
        c.line_to(ox + ux * r, oy + uy * r)
    c.stroke()


def part(c, path, rgb, light=(6, -4), outline=5.0, shade=0.6, ink=INK, amp=1.6, hatch=True):
    """Fill a shape cel-shaded: shadow tone, then the lit tone offset toward the light."""
    c.new_path()
    path(c)
    if STYLE["sketch"]:
        _part_sketch(c, rgb, light, outline, shade, ink, amp, hatch)
        return
    if outline:
        c.set_source_rgb(*ink)
        c.set_line_width(outline * 2)
        c.set_line_join(cairo.LINE_JOIN_ROUND)
        c.stroke_preserve()
    c.set_source_rgb(*darker(rgb, shade))
    c.fill_preserve()
    c.save()
    c.clip()
    c.translate(light[0], light[1])
    c.new_path()
    path(c)
    c.set_source_rgb(*rgb)
    c.fill()
    c.restore()


def _part_sketch(c, rgb, light, outline, shade, ink, amp, hatch):
    subs = _subpaths(c)
    if not subs:
        return
    STYLE["count"] += 1
    shape_rng = np.random.default_rng(STYLE["count"] * 2654435761 % (2**32))
    rng = np.random.default_rng(_seed())
    made = _sketched(c, subs, amp, rng, shape_rng=shape_rng)
    dark = darker(rgb, shade)
    c.set_source_rgb(*dark)
    c.fill_preserve()
    c.save()
    c.clip()
    if hatch:
        _hatch(c, made, darker(rgb, shade * 0.5), rng=rng)
    _replay(c, made, light[0], light[1])
    c.set_source_rgb(*rgb)
    c.fill()
    # the edge away from the light sinks into shadow (a cheap ambient occlusion)
    _replay(c, made, -light[0] * 1.4, -light[1] * 1.4)
    c.set_source_rgba(*darker(rgb, shade * 0.6), 0.28)
    c.set_line_width(16)
    c.stroke()
    # a thin rim of light on the lit edge: the shape minus itself shifted away from the light
    c.new_path()
    for q, closed in made:
        _curve(c, q, closed)
        _curve(c, q - (light[0] * 0.55, light[1] * 0.55), closed)
    c.set_fill_rule(cairo.FILL_RULE_EVEN_ODD)
    c.set_source_rgba(*(min(1.0, v * 1.25 + 0.08) for v in rgb), 0.55)
    c.fill()
    c.set_fill_rule(cairo.FILL_RULE_WINDING)
    c.restore()
    if outline:
        _brush(c, made, outline * 1.35, light, rng, ink)
        _sketched(c, subs, amp * 1.6, rng)  # a faint second pencil pass
        c.set_source_rgba(*ink, 0.3)
        c.set_line_width(max(1.2, outline * 0.35))
        c.stroke()


def flat(c, path, rgb, alpha=1.0):
    c.new_path()
    path(c)
    c.set_source_rgba(*rgb, alpha)
    c.fill()


def line(c, pts, width, rgb, alpha=1.0, cap=cairo.LINE_CAP_ROUND, amp=1.0):
    c.new_path()
    c.move_to(*pts[0])
    for p in pts[1:]:
        c.line_to(*p)
    if STYLE["sketch"] and width >= 1.5:
        subs = _subpaths(c)
        if subs:
            _sketched(c, subs, amp, np.random.default_rng(_seed()), step=9.0)
    c.set_source_rgba(*rgb, alpha)
    c.set_line_width(width)
    c.set_line_cap(cap)
    c.set_line_join(cairo.LINE_JOIN_ROUND)
    c.stroke()


def glow(c, x, y, r, rgb, a, op=cairo.OPERATOR_OVER):
    g = cairo.RadialGradient(x, y, 0, x, y, r)
    g.add_color_stop_rgba(0, *rgb, a)
    g.add_color_stop_rgba(0.4, *rgb, a * 0.35)
    g.add_color_stop_rgba(1, *rgb, 0)
    c.save()
    c.set_operator(op)
    c.set_source(g)
    c.arc(x, y, r, 0, 2 * math.pi)
    c.fill()
    c.restore()


def contact(c, x, y, rx, ry, alpha=0.55):
    """A soft contact shadow on the floor under something, so it stands instead of floating."""
    c.save()
    c.translate(x, y)
    c.scale(rx, ry)
    g = cairo.RadialGradient(0, 0, 0, 0, 0, 1)
    g.add_color_stop_rgba(0, 0, 0, 0, alpha)
    g.add_color_stop_rgba(0.6, 0, 0, 0, alpha * 0.45)
    g.add_color_stop_rgba(1, 0, 0, 0, 0)
    c.set_source(g)
    c.arc(0, 0, 1, 0, 2 * math.pi)
    c.fill()
    c.restore()


def vgrad(c, x, y, w, h, top, bottom):
    g = cairo.LinearGradient(0, y, 0, y + h)
    g.add_color_stop_rgb(0, *top)
    g.add_color_stop_rgb(1, *bottom)
    c.set_source(g)
    c.rectangle(x, y, w, h)
    c.fill()


# ---------- surfaces ----------


def new_canvas(w=W, h=H):
    s = cairo.ImageSurface(cairo.FORMAT_RGB24, w, h)
    return s, cairo.Context(s)


def to_bgr(surf):
    surf.flush()
    w, h = surf.get_width(), surf.get_height()
    buf = np.ndarray((h, surf.get_stride() // 4, 4), np.uint8, surf.get_data())[:, :w]
    return cv2.cvtColor(buf, cv2.COLOR_BGRA2BGR)


class LightMap:
    """Light drawn at quarter size: ambient + additive lights, 128 = 1.0 (up to 2.0)."""

    Q = 4

    def __init__(self, ambient):
        self.s = cairo.ImageSurface(cairo.FORMAT_RGB24, W // self.Q, H // self.Q)
        self.c = cairo.Context(self.s)
        self.c.scale(1 / self.Q, 1 / self.Q)
        self.c.set_source_rgb(*(v * 0.5 for v in ambient))
        self.c.paint()
        self.c.set_operator(cairo.OPERATOR_ADD)

    def point(self, x, y, r, rgb, k=1.0):
        g = cairo.RadialGradient(x, y, 0, x, y, r)
        g.add_color_stop_rgb(0, *(v * 0.5 * k for v in rgb))
        g.add_color_stop_rgb(0.35, *(v * 0.5 * k * 0.45 for v in rgb))
        g.add_color_stop_rgb(1, 0, 0, 0)
        self.c.set_source(g)
        self.c.arc(x, y, r, 0, 2 * math.pi)
        self.c.fill()

    def shape(self, path, rgb, k=1.0):
        self.c.new_path()
        path(self.c)
        self.c.set_source_rgb(*(v * 0.5 * k for v in rgb))
        self.c.fill()

    def shadow(self, path, k=0.5):
        """Darken: multiply what is there by k inside the path."""
        self.c.save()
        self.c.set_operator(cairo.OPERATOR_OVER)
        self.c.new_path()
        path(self.c)
        self.c.clip()
        self.c.set_source_rgba(0, 0, 0, 1 - k)
        self.c.paint()
        self.c.restore()

    def apply(self, frame, blur=9):
        lm = to_bgr(self.s)
        if blur:
            lm = cv2.GaussianBlur(lm, (0, 0), blur)
        lm = cv2.resize(lm, (W, H), interpolation=cv2.INTER_LINEAR)
        return cv2.multiply(frame, lm, scale=1 / 128.0)


def soft_shadow(c, draw, alpha, blur=6, transform=None):
    """Draw a blurred black silhouette (draw(ctx) fills paths) onto c, at quarter size."""
    q = 4
    s = cairo.ImageSurface(cairo.FORMAT_A8, W // q, H // q)
    k = cairo.Context(s)
    k.scale(1 / q, 1 / q)
    if transform:
        transform(k)
    k.set_source_rgba(0, 0, 0, 1)
    draw(k)
    s.flush()
    stride = s.get_stride()
    a = np.ndarray((H // q, stride), np.uint8, s.get_data())
    a[:, : W // q] = cv2.GaussianBlur(np.ascontiguousarray(a[:, : W // q]), (0, 0), blur)
    s.mark_dirty()
    c.save()
    c.identity_matrix()
    c.scale(q, q)
    c.set_source_rgba(0, 0, 0, alpha)
    c.mask_surface(s, 0, 0)
    c.restore()


# ---------- text ----------

# System fonts are only used at runtime (never copied into the repo).
SYSTEM_FONTS = {
    "sans": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ],
    "sans_b": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "C:/Windows/Fonts/segoeuib.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    ],
    "light": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-ExtraLight.ttf",
        "C:/Windows/Fonts/segoeuil.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ],
}
REPO = {"type": "Special-Elite.ttf", "anton": "Anton.ttf", "bold": "Montserrat-ExtraBold.ttf"}


def font(name, size):
    if name in REPO:
        return ImageFont.truetype(str(REPO_FONTS / REPO[name]), size)
    for path in SYSTEM_FONTS[name]:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.truetype(str(REPO_FONTS / REPO["bold"]), size)  # last resort


_TEXT_CACHE: dict = {}


def text_patch(text, fnt, rgb, shadow=True):
    key = (text, id(fnt), rgb, shadow)
    if key in _TEXT_CACHE:
        return _TEXT_CACHE[key]
    x0, y0, x1, y1 = fnt.getbbox(text)
    pad = 12
    img = Image.new("RGBA", (x1 - x0 + pad * 2, y1 - y0 + pad * 2), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    if shadow:
        d.text((pad - x0 + 3, pad - y0 + 4), text, font=fnt, fill=(0, 0, 0, 170))
    d.text((pad - x0, pad - y0), text, font=fnt, fill=(*rgb, 255))
    arr = np.asarray(img)
    out = (cv2.cvtColor(arr[:, :, :3], cv2.COLOR_RGB2BGR), arr[:, :, 3], x0 - pad, y0 - pad)
    _TEXT_CACHE[key] = out
    return out


def put_text(
    frame,
    text,
    fnt,
    rgb,
    x,
    y,
    anchor="center",
    alpha=1.0,
    shown=None,
    full=None,
    shadow=True,
    blur=0,
):
    """Draw text onto a BGR frame. shown: number of typed characters (keeps layout fixed)."""
    if shown is not None:
        full = text
        text = text[: max(0, int(shown))]
    if not text or alpha <= 0:
        return
    bgr, a, ox, oy = text_patch(text, fnt, rgb, shadow)
    width = fnt.getlength(full if full else text)
    x0 = x - width / 2 if anchor == "center" else (x - width if anchor == "right" else x)
    x0, y0 = round(x0 + ox), round(y + oy)
    h, w = a.shape
    fx0, fy0 = max(0, x0), max(0, y0)
    fx1, fy1 = min(W, x0 + w), min(H, y0 + h)
    if fx1 <= fx0 or fy1 <= fy0:
        return
    pa = a[fy0 - y0 : fy1 - y0, fx0 - x0 : fx1 - x0]
    pb = bgr[fy0 - y0 : fy1 - y0, fx0 - x0 : fx1 - x0]
    if blur:
        pa = cv2.GaussianBlur(pa, (0, 0), blur)
    k = (pa.astype(np.float32) * (alpha / 255.0))[..., None]
    roi = frame[fy0:fy1, fx0:fx1].astype(np.float32)
    frame[fy0:fy1, fx0:fx1] = (roi * (1 - k) + pb.astype(np.float32) * k).astype(np.uint8)


# ---------- post ----------


class Post:
    def __init__(self, seed=7):
        rng = np.random.default_rng(seed)
        self.grain = []
        for _ in range(10):
            n = rng.normal(0, 7.5, (H // 2, W // 2)).astype(np.float32)
            n = cv2.resize(n, (W, H), interpolation=cv2.INTER_LINEAR)
            pos = np.clip(n, 0, 255).astype(np.uint8)
            neg = np.clip(-n, 0, 255).astype(np.uint8)
            self.grain.append((cv2.merge([pos] * 3), cv2.merge([neg] * 3)))
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        r = ((xx - W / 2) / (W * 0.72)) ** 2 + ((yy - H / 2) / (H * 0.62)) ** 2
        v = np.clip(1.0 - 0.75 * r, 0.18, 1.0)
        self.vignette = cv2.merge([(v * 255).astype(np.uint8)] * 3)
        self.paper = self._paper(rng)

    @staticmethod
    def _paper(rng):
        """Paper grain: soft blotches plus fine tooth and fibres, as a multiplier (255 = 1.0)."""
        blot = cv2.resize(
            rng.normal(0, 1, (H // 48, W // 48)).astype(np.float32),
            (W, H),
            interpolation=cv2.INTER_CUBIC,
        )
        tooth = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 0.8)
        fib = cv2.GaussianBlur(
            rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), sigmaX=6, sigmaY=0.7
        )
        m = 0.93 + 0.035 * blot / 1.0 + 0.03 * tooth / tooth.std() + 0.02 * fib / fib.std()
        m = np.clip(m, 0.8, 1.0)
        tint = (0.97, 0.99, 1.0)  # BGR: a touch warm
        return cv2.merge([(np.clip(m * k, 0, 1) * 255).astype(np.uint8) for k in tint])

    def __call__(self, frame, i, chroma=0, glitch=0.0, flash=0.0, fade=1.0):
        if chroma:
            b, g, r = cv2.split(frame)
            m = np.float32([[1, 0, chroma], [0, 1, 0]])
            r = cv2.warpAffine(r, m, (W, H), borderMode=cv2.BORDER_REPLICATE)
            m[0, 2] = -chroma
            b = cv2.warpAffine(b, m, (W, H), borderMode=cv2.BORDER_REPLICATE)
            frame = cv2.merge([b, g, r])
        if glitch > 0:
            rng = np.random.default_rng(i * 13 + 5)
            for _ in range(int(4 + glitch * 10)):
                y0 = int(rng.integers(0, H - 80))
                h = int(rng.integers(12, 120))
                frame[y0 : y0 + h] = np.roll(
                    frame[y0 : y0 + h],
                    int(rng.integers(-1, 2) * glitch * rng.integers(20, 140)),
                    axis=1,
                )
        if flash > 0:
            frame = cv2.addWeighted(frame, 1 - flash, np.full_like(frame, 235), flash, 0)
        if STYLE["sketch"]:
            frame = cv2.multiply(frame, self.paper, scale=1 / 255.0)
        frame = cv2.multiply(frame, self.vignette, scale=1 / 255.0)
        pos, neg = self.grain[i % len(self.grain)]
        frame = cv2.subtract(cv2.add(frame, pos), neg)
        if fade < 1.0:
            frame = cv2.convertScaleAbs(frame, alpha=max(fade, 0.0))
        return frame


# ---------- encoding ----------


@dataclass
class Shot:
    name: str
    start: float
    end: float
    draw: object  # draw(t, i) -> BGR frame (before post)


def encode(path, frames):
    """frames: iterator of RGB uint8 arrays -> one mp4, written to a temp name first."""
    path = Path(path)
    tmp = path.with_suffix(".part.mp4")
    p = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{W}x{H}",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-r",
            str(FPS),
            str(tmp),
        ],
        stdin=subprocess.PIPE,
    )
    for f in frames:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    if p.wait() != 0:
        raise RuntimeError(f"ffmpeg failed for {path}")
    tmp.replace(path)
