"""A cut-out character rig: bones, forward kinematics and cel-shaded parts (profile view)."""

from __future__ import annotations

import math

import numpy as np
from engine import INK, _curve, capsule, circle, ellipse, line, part, poly

SKIN = (0.93, 0.84, 0.76)
HAIR = (0.13, 0.11, 0.11)
HOODIE = (0.33, 0.42, 0.47)
PANTS = (0.20, 0.21, 0.27)
SOCKS = (0.86, 0.86, 0.88)

BONE = dict(spine=255, neck=34, upper=150, fore=135, hand=34, thigh=205, shin=195, foot=78, R=68)

REST = dict(
    lean=0,
    neck=0,
    sh_n=8,
    el_n=12,
    wr_n=0,
    sh_f=-6,
    el_f=14,
    wr_f=0,
    hip_n=0,
    kn_n=-2,
    an_n=0,
    hip_f=0,
    kn_f=-2,
    an_f=0,
    eye=1.0,
    look=0.0,
    lookv=0.0,
    brow=0.0,
    mouth=0.0,
    blink=1.0,
    strings=0.0,
)


def d(a_deg, length):
    a = math.radians(a_deg)
    return math.sin(a) * length, math.cos(a) * length


def add(p, v):
    return p[0] + v[0], p[1] + v[1]


def fk(pose, s=1.0):
    """Joint positions in local space (pelvis at 0,0, facing +x). Angles: 0 = down, 90 = forward."""
    b = {k: v * s for k, v in BONE.items()}
    j = {"pelvis": (0.0, 0.0)}
    up = 180 - pose["lean"]
    j["chest"] = add(j["pelvis"], d(up, b["spine"]))
    j["shoulder"] = add(j["pelvis"], d(up, b["spine"] * 0.86))
    head_dir = up - pose["neck"]
    j["neck"] = add(j["chest"], d(head_dir, b["neck"]))
    j["head"] = add(add(j["neck"], d(head_dir, b["R"] * 0.82)), d(head_dir - 90, b["R"] * 0.08))
    j["head_rot"] = math.radians(pose["lean"] + pose["neck"])
    for side in ("n", "f"):
        a1 = pose[f"sh_{side}"]
        a2 = a1 + pose[f"el_{side}"]
        a3 = a2 + pose[f"wr_{side}"]
        j[f"elbow_{side}"] = add(j["shoulder"], d(a1, b["upper"]))
        j[f"wrist_{side}"] = add(j[f"elbow_{side}"], d(a2, b["fore"]))
        j[f"hand_{side}"] = add(j[f"wrist_{side}"], d(a3, b["hand"]))
        j[f"hand_a_{side}"] = a3
        h1 = pose[f"hip_{side}"]
        h2 = h1 + pose[f"kn_{side}"]
        # the hips sit a little apart, so the legs never grow from one point and cross like an X
        j[f"hip_{side}"] = (4 * s, 0.0) if side == "n" else (-5 * s, -3 * s)
        j[f"knee_{side}"] = add(j[f"hip_{side}"], d(h1, b["thigh"]))
        j[f"ankle_{side}"] = add(j[f"knee_{side}"], d(h2, b["shin"]))
        j[f"toe_{side}"] = add(j[f"ankle_{side}"], d(h2 + 90 + pose[f"an_{side}"], b["foot"]))
    return j


def leg_height(pose, s=1.0):
    """How far below the pelvis the lowest foot point is (to plant feet on a floor)."""
    j = fk(pose, s)
    return max(j["ankle_n"][1], j["ankle_f"][1], j["toe_n"][1], j["toe_f"][1]) + 20 * s


def _cr(points, samples=8):
    """Sample a Catmull-Rom curve through the points (open), returns (n, 2) and the joint index
    position of every sample (for interpolating per-joint values)."""
    p = np.asarray(points, float)
    ext = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out, where = [], []
    for i in range(len(p) - 1):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        for k in range(samples):
            t = k / samples
            t2, t3 = t * t, t * t * t
            out.append(
                0.5
                * (
                    2 * p1
                    + (p2 - p0) * t
                    + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                    + (3 * p1 - p0 - 3 * p2 + p3) * t3
                )
            )
            where.append(i + t)
    out.append(p[-1])
    where.append(len(p) - 1)
    return np.array(out), np.array(where)


def ribbon(c, joints, widths, samples=8):
    """One continuous limb through its joints (no capsule seams at the elbow or knee),
    with a full width at every joint and round ends."""
    q, where = _cr(joints, samples)
    w = np.interp(where, np.arange(len(widths)), widths)
    tang = np.gradient(q, axis=0)
    tl = np.hypot(tang[:, 0], tang[:, 1]) + 1e-9
    n = np.stack([-tang[:, 1] / tl, tang[:, 0] / tl], axis=1)
    left = q + n * w[:, None] / 2
    right = q - n * w[:, None] / 2
    c.new_sub_path()
    c.move_to(*left[0])
    for pt in left[1:]:
        c.line_to(*pt)
    a1 = math.atan2(n[-1, 1], n[-1, 0])
    c.arc_negative(q[-1, 0], q[-1, 1], w[-1] / 2, a1, a1 - math.pi)
    for pt in right[::-1][1:]:
        c.line_to(*pt)
    a0 = math.atan2(n[0, 1], n[0, 0])
    c.arc_negative(q[0, 0], q[0, 1], w[0] / 2, a0 - math.pi, a0 - 2 * math.pi)
    c.close_path()


def framed(origin, up, length, pts):
    """Points given as (forward, up) in units of length, in a frame whose up axis is `up`."""
    ux, uy = up
    fx, fy = -uy, ux
    ox, oy = origin
    return np.array(
        [(ox + (f * fx + h * ux) * length, oy + (f * fy + h * uy) * length) for f, h in pts]
    )


TORSO = [
    (-0.17, 1.02),
    (-0.27, 0.93),
    (-0.30, 0.62),
    (-0.27, 0.30),
    (-0.26, 0.02),
    (-0.20, -0.1),
    (0.18, -0.1),
    (0.25, 0.04),
    (0.29, 0.30),
    (0.27, 0.62),
    (0.22, 0.90),
    (0.10, 1.0),
]
HOOD = [(-0.04, 1.06), (-0.2, 1.13), (-0.33, 1.02), (-0.33, 0.86), (-0.2, 0.84), (-0.08, 0.94)]
HEAD = [
    (-90, 1.0),
    (-135, 1.01),
    (180, 0.99),
    (140, 0.93),
    (112, 0.86),
    (80, 0.97),
    (48, 1.06),
    (18, 1.02),
    (-20, 1.0),
    (-55, 1.0),
]
FOOT = [
    (-0.22, -0.2),
    (-0.3, 0.08),
    (-0.16, 0.32),
    (0.5, 0.36),
    (1.06, 0.18),
    (1.0, -0.16),
    (0.5, -0.3),
    (0.06, -0.36),
]


def closed_curve(c, pts):
    _curve(c, np.asarray(pts, float), True)


class Character:
    def __init__(
        self,
        hoodie=HOODIE,
        hair=HAIR,
        skin=SKIN,
        pants=PANTS,
        socks=SOCKS,
        hair_style="short",
        organic=False,
    ):
        self.hoodie, self.hair, self.skin, self.pants, self.socks = hoodie, hair, skin, pants, socks
        self.hair_style = hair_style
        self.organic = organic  # curved silhouettes and folds instead of capsules

    def draw(self, c, pose, x, y, s=1.0, facing=1, light=(7, -5), hand_item=None, silhouette=False):
        """Draw the character with its pelvis at (x, y). hand_item(c, hand_xy, angle_deg) is drawn
        in the near hand (e.g. a phone). silhouette: plain fills only (for cast shadows)."""
        j = fk(pose, s)
        lt = (light[0] * facing, light[1])
        c.save()
        c.translate(x, y)
        c.scale(facing, 1)
        ow = 0 if silhouette else 4.5 * s

        def P(path, rgb, shade=0.6, ink=INK, lw=None):
            if silhouette:
                c.new_path()
                path(c)
                c.fill()
            else:
                part(c, path, rgb, lt, ow if lw is None else lw, shade, ink)

        far = 0.72  # the far limbs are a step darker

        def arm(side, k):
            sh, el, wr, hd = (
                j["shoulder"],
                j[f"elbow_{side}"],
                j[f"wrist_{side}"],
                j[f"hand_{side}"],
            )
            if self.organic:
                cuff = (wr[0] + (el[0] - wr[0]) * 0.12, wr[1] + (el[1] - wr[1]) * 0.12)
                P(lambda c: capsule(c, wr, 13 * s, hd, 17 * s), tuple(v * k for v in self.skin))
                P(
                    lambda c: ribbon(c, [sh, el, cuff], [54 * s, 44 * s, 42 * s]),
                    tuple(v * k for v in self.hoodie),
                )
                if not silhouette:  # cuff seam and a crease inside the elbow
                    dx, dy = el[0] - wr[0], el[1] - wr[1]
                    ln = math.hypot(dx, dy) or 1.0
                    nx, ny = -dy / ln * 19 * s, dx / ln * 19 * s
                    cx_, cy_ = cuff[0] + dx / ln * 12 * s, cuff[1] + dy / ln * 12 * s
                    line(c, [(cx_ + nx, cy_ + ny), (cx_ - nx, cy_ - ny)], 2.6 * s, INK, 0.75)
                    bend = pose[f"el_{side}"]
                    if bend > 35:
                        for f in (0.55, 0.85):
                            q0 = (el[0] + nx * f * 0.6, el[1] + ny * f * 0.6)
                            line(
                                c,
                                [q0, (q0[0] - dx / ln * 14 * s, q0[1] - dy / ln * 14 * s)],
                                2.2 * s,
                                INK,
                                0.55,
                            )
            else:
                P(
                    lambda c: capsule(c, sh, 25 * s, el, 21 * s),
                    tuple(v * k for v in self.hoodie),
                )
                P(
                    lambda c: capsule(c, el, 21 * s, wr, 19 * s),
                    tuple(v * k for v in self.hoodie),
                )
                P(lambda c: capsule(c, wr, 14 * s, hd, 17 * s), tuple(v * k for v in self.skin))
            a = j[f"hand_a_{side}"]
            th = add(wr, d(a + 55, 22 * s))
            P(
                lambda c: capsule(c, add(wr, d(a + 30, 8 * s)), 8 * s, th, 7 * s),
                tuple(v * k for v in self.skin),
            )

        def leg(side, k):
            pv, kn, an, to = (
                j[f"hip_{side}"],
                j[f"knee_{side}"],
                j[f"ankle_{side}"],
                j[f"toe_{side}"],
            )
            if self.organic:
                fl = math.hypot(to[0] - an[0], to[1] - an[1]) or 1.0
                ux, uy = (to[0] - an[0]) / fl, (to[1] - an[1]) / fl  # heel -> toe
                vx, vy = -uy, ux  # towards the sole
                foot = [
                    (an[0] + (f * ux + h * vx) * fl, an[1] + (f * uy + h * vy) * fl)
                    for f, h in FOOT
                ]
                P(lambda c: closed_curve(c, foot), tuple(v * k for v in self.socks))
                hem = (an[0] + (kn[0] - an[0]) * 0.1, an[1] + (kn[1] - an[1]) * 0.1)
                P(
                    lambda c: ribbon(c, [pv, kn, hem], [74 * s, 58 * s, 50 * s]),
                    tuple(v * k for v in self.pants),
                )
            else:
                P(lambda c: capsule(c, pv, 36 * s, kn, 29 * s), tuple(v * k for v in self.pants))
                P(lambda c: capsule(c, kn, 29 * s, an, 22 * s), tuple(v * k for v in self.pants))
                P(lambda c: capsule(c, an, 20 * s, to, 17 * s), tuple(v * k for v in self.socks))

        arm("f", far)
        leg("f", far)
        # torso: the hoodie, with the hood bunched behind the neck
        up = 180 - pose["lean"]
        hood = add(j["chest"], d(up - 90, -34 * s))
        if self.organic:
            ux, uy = d(up, 1.0)
            L = BONE["spine"] * s
            P(lambda c: closed_curve(c, framed(j["pelvis"], (ux, uy), L, HOOD)), self.hoodie)
            P(lambda c: closed_curve(c, framed(j["pelvis"], (ux, uy), L, TORSO)), self.hoodie)
            if not silhouette:  # the rib at the hem, and folds where the body bends
                hem = framed(j["pelvis"], (ux, uy), L, [(-0.24, 0.03), (0.0, 0.0), (0.22, 0.05)])
                line(c, list(map(tuple, hem)), 2.6 * s, INK, 0.7)
                if pose["lean"] > 8:
                    for f0, h0 in ((0.27, 0.36), (0.25, 0.22)):
                        fold = framed(j["pelvis"], (ux, uy), L, [(f0, h0), (f0 - 0.09, h0 + 0.01)])
                        line(c, list(map(tuple, fold)), 2.2 * s, INK, 0.55)
        else:
            P(
                lambda c: ellipse(
                    c, hood[0], hood[1] + 6 * s, 44 * s, 30 * s, math.radians(pose["lean"])
                ),
                self.hoodie,
            )
            P(lambda c: capsule(c, j["pelvis"], 60 * s, j["chest"], 64 * s), self.hoodie)
        if not silhouette:
            # pocket seam and the drawstrings (they swing: secondary motion)
            pk0 = add(j["pelvis"], d(up, 40 * s))
            pk0 = add(pk0, d(up - 90, 52 * s))
            pk1 = add(pk0, d(up - 90, -46 * s))
            line(c, [pk0, pk1], 3 * s, INK, 0.7)
            nb = add(j["chest"], d(up - 90, 30 * s))
            for k in (0, 1):
                top = add(nb, d(up - 90, -k * 10 * s))
                line(
                    c,
                    [top, add(top, d(pose["strings"] + k * 3, 62 * s))],
                    3.2 * s,
                    (0.92, 0.92, 0.9),
                )
        leg("n", 1.0)
        self.head(c, j, pose, s, lt, silhouette)
        if hand_item and not silhouette:
            hand_item(c, j["hand_n"], j["hand_a_n"])
        arm("n", 1.0)
        c.restore()
        return j

    def head(self, c, j, pose, s, lt, silhouette):
        R = BONE["R"] * s
        hx, hy = j["head"]
        c.save()
        c.translate(hx, hy)
        c.rotate(j["head_rot"])
        # neck
        nk = (-0.1 * R, 0.9 * R)
        if silhouette:
            circle(c, 0, 0, R)
            capsule(c, (0, 0), 0.3 * R, nk, 0.32 * R)
            c.fill()
            c.restore()
            return
        part(
            c,
            lambda c: capsule(c, (0, 0.2 * R), 0.3 * R, nk, 0.34 * R),
            self.skin,
            lt,
            4.5 * s,
            0.55,
        )
        # back hair mass behind the head
        if self.hair_style == "bob":
            part(
                c,
                lambda c: ellipse(c, -0.25 * R, 0.25 * R, 0.95 * R, 1.05 * R),
                self.hair,
                lt,
                4.5 * s,
                0.7,
            )
        if self.organic:
            head = [
                (math.cos(math.radians(a)) * R * r, math.sin(math.radians(a)) * R * r)
                for a, r in HEAD
            ]
            part(c, lambda c: closed_curve(c, head), self.skin, lt, 4.5 * s, 0.62)
        else:
            part(c, lambda c: circle(c, 0, 0, R), self.skin, lt, 4.5 * s, 0.62)
        # nose bump (covers the head outline where it sits)
        nx, ny, nr = 0.95 * R, 0.1 * R, 0.15 * R
        c.new_path()
        c.arc(nx, ny, nr, -math.pi / 2, math.pi / 2)
        c.close_path()
        c.set_source_rgb(*self.skin)
        c.fill()
        c.new_path()
        c.arc(nx, ny, nr, -math.pi / 2 + 0.2, math.pi / 2 - 0.1)
        c.set_source_rgb(*INK)
        c.set_line_width(4.5 * s * 2 * 0.5)
        c.stroke()
        # ear
        part(
            c,
            lambda c: ellipse(c, -0.2 * R, 0.16 * R, 0.12 * R, 0.18 * R),
            self.skin,
            lt,
            2.5 * s,
            0.6,
        )
        c.new_path()
        c.arc(-0.19 * R, 0.16 * R, 0.07 * R, math.radians(-80), math.radians(110))
        c.set_source_rgba(*INK, 0.55)
        c.set_line_width(2.2 * s)
        c.stroke()

        # hair cap with a fringe
        def hair(c):
            c.new_sub_path()
            c.arc(0, 0, R * 1.06, math.radians(128), math.radians(322))
            c.line_to(0.66 * R, -0.28 * R)
            c.line_to(0.38 * R, -0.42 * R)
            c.line_to(0.18 * R, -0.3 * R)
            c.line_to(-0.08 * R, -0.42 * R)
            c.line_to(-0.3 * R, -0.05 * R)
            c.line_to(-0.48 * R, 0.55 * R)
            c.close_path()

        part(c, hair, self.hair, lt, 4.5 * s, 0.7)
        # face: brow, eye, mouth
        open_ = pose["eye"] * pose["blink"]
        ex, ey = 0.55 * R, -0.02 * R
        if pose["eye"] > 1.05:  # wide with fear: white of the eye shows
            k = min(1.0, (pose["eye"] - 1.0) * 2.5)
            ellipse(c, ex, ey, (0.09 + 0.05 * k) * R, (0.12 + 0.06 * k) * R * pose["blink"])
            c.set_source_rgb(0.97, 0.97, 0.95)
            c.fill_preserve()
            c.set_source_rgb(*INK)
            c.set_line_width(3 * s)
            c.stroke()
            ellipse(
                c,
                ex + 0.04 * R * pose["look"],
                ey + 0.03 * R * pose["lookv"],
                0.045 * R,
                0.05 * R * pose["blink"],
            )
            c.fill()
        else:
            ellipse(
                c,
                ex + 0.03 * R * pose["look"],
                ey + 0.02 * R * pose["lookv"],
                0.065 * R,
                max(0.012, 0.1 * open_) * R,
            )
            c.set_source_rgb(*INK)
            c.fill()
        b = pose["brow"]
        line(
            c,
            [
                (ex - 0.16 * R, ey - 0.22 * R - 0.05 * R * b),
                (ex + 0.14 * R, ey - 0.25 * R + 0.07 * R * b),
            ],
            5 * s,
            INK,
        )
        mx, my = 0.74 * R, 0.5 * R
        if pose["mouth"] > 0.15:
            ellipse(c, mx, my, 0.06 * R * (0.6 + pose["mouth"]), 0.09 * R * pose["mouth"])
            c.set_source_rgb(0.12, 0.05, 0.06)
            c.fill()
        else:
            line(c, [(mx - 0.1 * R, my), (mx + 0.08 * R, my - 0.02 * R)], 4 * s, INK)
        c.restore()


def walk_pose(phase, amp, base=None):
    """A cautious walk cycle. phase in radians; near-leg heel strike at phase = pi/2."""
    p = dict(base or REST)
    sp = math.sin(phase)
    cp = math.cos(phase)
    a = 17.5 * amp
    p["hip_n"] = a * sp
    p["hip_f"] = -a * sp
    # The knee bends while the leg swings forward, peaking a little before the legs pass, so the
    # swinging foot travels under the body instead of kicking back behind it. During the swing
    # the toes lift (no pointed feet); at the end of the stance they push off.
    flex_n = max(0.0, math.cos(phase - 0.45)) ** 1.4
    flex_f = max(0.0, -math.cos(phase - 0.45)) ** 1.4
    p["kn_n"] = -(4 + 30 * flex_n) * amp - 2
    p["kn_f"] = -(4 + 30 * flex_f) * amp - 2
    p["an_n"] = (16 * flex_n - 8 * max(0.0, -cp) * (1 - flex_n)) * amp
    p["an_f"] = (16 * flex_f - 8 * max(0.0, cp) * (1 - flex_f)) * amp
    p["sh_n"] = 6 - 16 * sp * amp
    p["sh_f"] = 6 + 16 * sp * amp
    p["el_n"] = 18 + 10 * max(0.0, -sp) * amp
    p["el_f"] = 18 + 10 * max(0.0, sp) * amp
    return p


def bob(phase, amp):
    """Pelvis height change over the walk: highest as the legs pass each other."""
    return -7 * amp * math.cos(2 * phase) - 0 * amp


def silhouette_poly(c, pts):
    poly(c, pts)
