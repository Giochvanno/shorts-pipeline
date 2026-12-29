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


def part(c, path, rgb, light=(6, -4), outline=5.0, shade=0.6, ink=INK):
    """Fill a shape cel-shaded: shadow tone, then the lit tone offset toward the light."""
    c.new_path()
    path(c)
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


def flat(c, path, rgb, alpha=1.0):
    c.new_path()
    path(c)
    c.set_source_rgba(*rgb, alpha)
    c.fill()


def line(c, pts, width, rgb, alpha=1.0, cap=cairo.LINE_CAP_ROUND):
    c.new_path()
    c.move_to(*pts[0])
    for p in pts[1:]:
        c.line_to(*p)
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
