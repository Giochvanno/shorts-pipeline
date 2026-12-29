"""How a shape is put on the page: filled cel-shaded and outlined in ink.

Two looks from the same calls:

- clean: perfect vector shapes, a shadow tone and a lit tone shifted toward the light;
- sketch: the hand-drawn look. Every contour is redrawn through jittered points: a slow
  wobble fixed per shape (nothing is a perfect circle) plus a fast one re-seeded `boil_fps`
  times a second (line boil). The outline is a brush stroke, thicker on the side away from
  the light; shadows are hatched; the lit edge gets a thin rim and the far edge darkens;
  a faint second pencil pass sits over the ink.

The jitter depends only on the frame's boil tick and the order of the shapes, so the same
frame always comes out the same (renders can run in parallel and be redone).
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

from pipeline.animate.canvas import INK, RGB, Ctx, Point, Size, cairo, darker
from pipeline.animate.shapes import PathFn, Points, curve

Subpaths = list[tuple[Points, bool]]


@dataclass
class Ink:
    sketch: bool = False
    boil_fps: int = 12
    amp: float = 1.0  # scales every wobble
    tick: int = field(default=0, init=False)
    count: int = field(default=0, init=False)

    def begin(self, t: float) -> None:
        """Call once per frame, before drawing it."""
        self.tick = int(t * self.boil_fps)
        self.count = 0

    # ----- the two public drawing calls -----

    def part(
        self,
        c: Ctx,
        path: PathFn,
        rgb: RGB,
        light: Point = (6, -4),
        outline: float = 5.0,
        shade: float = 0.6,
        ink: RGB = INK,
        amp: float = 1.6,
        hatch: bool = True,
    ) -> None:
        """Fill a shape cel-shaded (shadow tone, then the lit tone shifted toward `light`)
        and outline it. outline 0: no ink line."""
        c.new_path()
        path(c)
        if self.sketch:
            self._part_sketch(c, rgb, light, outline, shade, ink, amp, hatch)
            return
        if outline:
            c.set_source_rgb(*ink)
            c.set_line_width(outline * 2)  # half of it is covered by the fill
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

    def line(
        self,
        c: Ctx,
        pts: Sequence[Point],
        width: float,
        rgb: RGB,
        alpha: float = 1.0,
        amp: float = 1.0,
    ) -> None:
        c.new_path()
        c.move_to(*pts[0])
        for p in pts[1:]:
            c.line_to(*p)
        if self.sketch and width >= 1.5:
            subs = subpaths(c)
            if subs:
                self._sketched(c, subs, amp, self._rng(), step=9.0)
        c.set_source_rgba(*rgb, alpha)
        c.set_line_width(width)
        c.set_line_cap(cairo.LINE_CAP_ROUND)
        c.set_line_join(cairo.LINE_JOIN_ROUND)
        c.stroke()

    # ----- the sketch look -----

    def _rng(self) -> np.random.Generator:
        self.count += 1
        return np.random.default_rng((self.tick * 7919 + self.count * 104729) % 2**32)

    def _shape_rng(self) -> np.random.Generator:
        """Seeded by the shape's place in the frame only: the same every frame."""
        self.count += 1
        return np.random.default_rng(self.count * 2654435761 % 2**32)

    def _sketched(
        self,
        c: Ctx,
        subs: Subpaths,
        amp: float,
        rng: np.random.Generator,
        step: float = 11.0,
        shape_rng: np.random.Generator | None = None,
    ) -> Subpaths:
        """Make a jittered copy of the subpaths the current path; return it for reuse."""
        c.new_path()
        made: Subpaths = []
        for pts, closed in subs:
            q = resample(pts, closed, step)
            if shape_rng is not None and len(q) > 12:
                q = q + smooth_noise(len(q), max(3, len(q) // 10), 2.4 * amp * self.amp, shape_rng)
            q = q + smooth_noise(len(q), max(2, len(q) // 3), amp * self.amp, rng)
            made.append((q, closed))
            curve(c, q, closed)
        return made

    def _part_sketch(
        self,
        c: Ctx,
        rgb: RGB,
        light: Point,
        outline: float,
        shade: float,
        ink: RGB,
        amp: float,
        hatch: bool,
    ) -> None:
        subs = subpaths(c)
        if not subs:
            return
        shape_rng = self._shape_rng()
        rng = self._rng()
        made = self._sketched(c, subs, amp, rng, shape_rng=shape_rng)
        c.set_source_rgb(*darker(rgb, shade))
        c.fill_preserve()
        c.save()
        c.clip()
        if hatch:
            _hatch(c, made, darker(rgb, shade * 0.5), rng)
        _replay(c, made, light)
        c.set_source_rgb(*rgb)
        c.fill()
        # the edge away from the light sinks into shadow (a cheap ambient occlusion)
        _replay(c, made, (-light[0] * 1.4, -light[1] * 1.4))
        c.set_source_rgba(*darker(rgb, shade * 0.6), 0.28)
        c.set_line_width(16)
        c.stroke()
        # a thin rim of light on the lit edge: the shape minus itself moved away from the light
        c.new_path()
        away = np.array((light[0] * 0.55, light[1] * 0.55))
        for q, closed in made:
            curve(c, q, closed)
            curve(c, q - away, closed)
        c.set_fill_rule(cairo.FILL_RULE_EVEN_ODD)
        c.set_source_rgba(*(min(1.0, v * 1.25 + 0.08) for v in rgb), 0.55)
        c.fill()
        c.set_fill_rule(cairo.FILL_RULE_WINDING)
        c.restore()
        if outline:
            _brush(c, made, outline * 1.35, light, rng, ink)
            self._sketched(c, subs, amp * 1.6, rng)  # a faint second pencil pass
            c.set_source_rgba(*ink, 0.3)
            c.set_line_width(max(1.2, outline * 0.35))
            c.stroke()


# ----- path helpers -----


def subpaths(c: Ctx) -> Subpaths:
    """The current path, flattened to line segments, as [(points, closed)]."""
    out: Subpaths = []
    cur: list[tuple[float, float]] = []
    closed = False
    for kind, pts in c.copy_path_flat():
        if kind == cairo.PATH_MOVE_TO:
            if len(cur) > 1:
                out.append((np.array(cur), closed))
            cur, closed = [(pts[0], pts[1])], False
        elif kind == cairo.PATH_LINE_TO:
            cur.append((pts[0], pts[1]))
        elif kind == cairo.PATH_CLOSE_PATH:
            closed = True
    if len(cur) > 1:
        out.append((np.array(cur), closed))
    return out


def resample(pts: Points, closed: bool, step: float) -> Points:
    """Evenly spaced points along a polyline, about `step` apart."""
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


def smooth_noise(n: int, knots: int, amp: float, rng: np.random.Generator) -> Points:
    """n smooth 2D offsets: random at `knots` evenly spaced points, interpolated between."""
    k = np.linspace(0, n - 1, knots)
    off = rng.normal(0, amp, (knots, 2))
    i = np.arange(n)
    return np.stack([np.interp(i, k, off[:, 0]), np.interp(i, k, off[:, 1])], axis=1)


def _replay(c: Ctx, made: Subpaths, offset: Point = (0.0, 0.0)) -> None:
    c.new_path()
    shift = np.array(offset)
    for q, closed in made:
        curve(c, q + shift, closed)


def _hatch(c: Ctx, made: Subpaths, rgb: RGB, rng: np.random.Generator, gap: float = 7.0) -> None:
    pts = np.vstack([q for q, _ in made])
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    r = math.hypot(x1 - x0, y1 - y0) / 2 + 2
    ux, uy = math.cos(0.8), math.sin(0.8)
    c.set_source_rgba(*rgb, 0.5)
    c.set_line_width(1.6)
    for k in np.arange(-r, r, gap):
        jx, jy = rng.normal(0, 0.8, 2)
        ox, oy = cx - uy * k + jx, cy + ux * k + jy
        c.move_to(ox - ux * r, oy - uy * r)
        c.line_to(ox + ux * r, oy + uy * r)
    c.stroke()


def _brush(
    c: Ctx, made: Subpaths, width: float, light: Point, rng: np.random.Generator, rgb: RGB
) -> None:
    """Ink with a living weight: thicker on the side away from the light, varying along the
    stroke like a brush, tapering at the ends of open lines."""
    ll = math.hypot(*light) or 1.0
    lx, ly = light[0] / ll, light[1] / ll
    c.new_path()
    for q, closed in made:
        n = len(q)
        if n < 3:
            continue
        if closed:
            tang = np.roll(q, -1, axis=0) - np.roll(q, 1, axis=0)
            area = float(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]))
        else:
            tang = np.gradient(q, axis=0)
            area = 1.0
        tl = np.hypot(tang[:, 0], tang[:, 1]) + 1e-9
        nx, ny = -tang[:, 1] / tl, tang[:, 0] / tl
        if area > 0:  # make the normals point outwards
            nx, ny = -nx, -ny
        away = np.clip(-(nx * lx + ny * ly), 0, 1)  # 1 on the shadow side
        kk = np.linspace(0, n - 1, max(2, n // 6))
        vary = np.interp(np.arange(n), kk, rng.uniform(-1, 1, len(kk)))
        w = width * (0.62 + 0.22 * vary + 0.55 * away)
        if not closed:
            w = w * np.clip(np.sin(np.pi * np.linspace(0, 1, n)) * 1.6, 0.25, 1.0)
        off = np.stack([nx * w / 2, ny * w / 2], axis=1)
        outer, inner = q + off, q - off
        if closed:
            curve(c, outer, True)
            curve(c, inner[::-1], True)
        else:
            curve(c, np.vstack([outer, inner[::-1]]), True)
    c.set_source_rgba(*rgb, 1.0)
    c.set_fill_rule(cairo.FILL_RULE_WINDING)
    c.fill()


# ----- fills that are not shapes -----


def glow(c: Ctx, x: float, y: float, r: float, rgb: RGB, alpha: float) -> None:
    g = cairo.RadialGradient(x, y, 0, x, y, r)
    g.add_color_stop_rgba(0, *rgb, alpha)
    g.add_color_stop_rgba(0.4, *rgb, alpha * 0.35)
    g.add_color_stop_rgba(1, *rgb, 0)
    c.save()
    c.set_source(g)
    c.arc(x, y, r, 0, 2 * math.pi)
    c.fill()
    c.restore()


def vgrad(c: Ctx, x: float, y: float, w: float, h: float, top: RGB, bottom: RGB) -> None:
    g = cairo.LinearGradient(0, y, 0, y + h)
    g.add_color_stop_rgb(0, *top)
    g.add_color_stop_rgb(1, *bottom)
    c.set_source(g)
    c.rectangle(x, y, w, h)
    c.fill()


def contact(c: Ctx, x: float, y: float, rx: float, ry: float, alpha: float = 0.55) -> None:
    """A soft contact shadow on the floor, so a thing stands on it instead of floating."""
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


def soft_shadow(
    c: Ctx,
    size: Size,
    draw: PathFn,
    alpha: float,
    blur: float = 6,
    transform: PathFn | None = None,
) -> None:
    """A blurred black silhouette (draw fills paths) laid onto c, rendered at quarter size.
    transform sets up the shadow's own projection (camera, light) on the mask context."""
    q = 4
    w, h = size.width // q, size.height // q
    mask = cairo.ImageSurface(cairo.FORMAT_A8, w, h)
    k = cairo.Context(mask)
    k.scale(1 / q, 1 / q)
    if transform is not None:
        transform(k)
    k.set_source_rgba(0, 0, 0, 1)
    draw(k)
    mask.flush()
    a = np.ndarray((h, mask.get_stride()), np.uint8, mask.get_data())
    a[:, :w] = cv2.GaussianBlur(np.ascontiguousarray(a[:, :w]), (0, 0), blur)
    mask.mark_dirty()
    c.save()
    c.identity_matrix()
    c.scale(q, q)
    c.set_source_rgba(0, 0, 0, alpha)
    c.mask_surface(mask, 0, 0)
    c.restore()
