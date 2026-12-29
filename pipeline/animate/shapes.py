"""Paths for shapes. Each function adds a closed sub-path to the context and draws nothing:
the ink decides how a path is filled and outlined."""

import math
from collections.abc import Callable, Sequence

import numpy as np
import numpy.typing as npt

from pipeline.animate.canvas import Ctx, Point
from pipeline.animate.timing import clamp

PathFn = Callable[[Ctx], None]
Points = npt.NDArray[np.float64]


def rrect(c: Ctx, x: float, y: float, w: float, h: float, r: float) -> None:
    r = min(r, w / 2, h / 2)
    c.new_sub_path()
    c.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    c.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    c.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    c.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    c.close_path()


def circle(c: Ctx, x: float, y: float, r: float) -> None:
    c.new_sub_path()
    c.arc(x, y, r, 0, 2 * math.pi)
    c.close_path()


def ellipse(c: Ctx, x: float, y: float, rx: float, ry: float, rotation: float = 0.0) -> None:
    c.save()
    c.translate(x, y)
    c.rotate(rotation)
    c.scale(max(rx, 0.01), max(ry, 0.01))
    c.new_sub_path()
    c.arc(0, 0, 1, 0, 2 * math.pi)
    c.close_path()
    c.restore()


def poly(c: Ctx, pts: Sequence[Point]) -> None:
    c.new_sub_path()
    c.move_to(*pts[0])
    for p in pts[1:]:
        c.line_to(*p)
    c.close_path()


def capsule(c: Ctx, p0: Point, r0: float, p1: Point, r1: float) -> None:
    """A tapered capsule: two circles joined by their outer tangents."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    d = math.hypot(dx, dy)
    if d < 1e-3:
        circle(c, p0[0], p0[1], max(r0, r1))
        return
    th = math.atan2(dy, dx)
    a = math.pi / 2 + math.asin(clamp((r0 - r1) / d, -0.99, 0.99))
    c.new_sub_path()
    c.arc(p1[0], p1[1], r1, th - a, th + a)
    c.arc(p0[0], p0[1], r0, th + a, th + 2 * math.pi - a)
    c.close_path()


def curve(c: Ctx, pts: Points | Sequence[Point], closed: bool) -> None:
    """A Catmull-Rom curve through every point, drawn as cubic Beziers."""
    p = np.asarray(pts, float)
    n = len(p)
    c.move_to(p[0, 0], p[0, 1])
    if n < 3:
        for q in p[1:]:
            c.line_to(q[0], q[1])
        return
    last = n if closed else n - 1
    for i in range(last):
        p0 = p[(i - 1) % n] if (closed or i > 0) else p[0]
        p1, p2 = p[i], p[(i + 1) % n]
        p3 = p[(i + 2) % n] if (closed or i + 2 < n) else p[-1]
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


def closed_curve(c: Ctx, pts: Points | Sequence[Point]) -> None:
    c.new_sub_path()
    curve(c, pts, closed=True)


def catmull_rom(points: Sequence[Point], samples: int = 8) -> tuple[Points, Points]:
    """Sample an open Catmull-Rom curve through the points. Returns the samples and, for each,
    its position in joint units (1.5 = halfway between the second and third point)."""
    p = np.asarray(points, float)
    ext = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out: list[Points] = []
    where: list[float] = []
    for i in range(len(p) - 1):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        for k in range(samples):
            t = k / samples
            out.append(
                0.5
                * (
                    2 * p1
                    + (p2 - p0) * t
                    + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
                    + (3 * p1 - p0 - 3 * p2 + p3) * t**3
                )
            )
            where.append(i + t)
    out.append(p[-1])
    where.append(len(p) - 1.0)
    return np.array(out), np.array(where)


def ribbon(c: Ctx, joints: Sequence[Point], widths: Sequence[float], samples: int = 8) -> None:
    """One continuous limb through its joints, with a full width at each joint and round
    ends: no capsule seams at the elbow or the knee."""
    if len(joints) != len(widths) or len(joints) < 2:
        raise ValueError("one width per joint, at least two joints")
    q, where = catmull_rom(joints, samples)
    w = np.interp(where, np.arange(len(widths)), widths)
    tang = np.gradient(q, axis=0)
    tl = np.hypot(tang[:, 0], tang[:, 1]) + 1e-9
    n = np.stack([-tang[:, 1] / tl, tang[:, 0] / tl], axis=1)
    left = q + n * w[:, None] / 2
    right = q - n * w[:, None] / 2
    c.new_sub_path()
    c.move_to(left[0, 0], left[0, 1])
    for pt in left[1:]:
        c.line_to(pt[0], pt[1])
    a1 = math.atan2(n[-1, 1], n[-1, 0])
    c.arc_negative(q[-1, 0], q[-1, 1], w[-1] / 2, a1, a1 - math.pi)
    for pt in right[::-1][1:]:
        c.line_to(pt[0], pt[1])
    a0 = math.atan2(n[0, 1], n[0, 0])
    c.arc_negative(q[0, 0], q[0, 1], w[0] / 2, a0 - math.pi, a0 - 2 * math.pi)
    c.close_path()


def framed(origin: Point, up: Point, length: float, pts: Sequence[Point]) -> Points:
    """Points given as (forward, up) in units of `length`, in a frame whose up axis is `up`
    (forward is up turned a quarter clockwise on screen)."""
    ux, uy = up
    fx, fy = -uy, ux
    ox, oy = origin
    return np.array(
        [(ox + (f * fx + h * ux) * length, oy + (f * fy + h * uy) * length) for f, h in pts]
    )
