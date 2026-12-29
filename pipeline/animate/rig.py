"""A cut-out character in profile: bones, forward kinematics, a pose vocabulary, a walk.

Angles are degrees in the character's own frame, facing +x: 0 points down, 90 forward.
The near limbs (n) face the camera and are drawn last; the far limbs (f) a step darker.
Elbows bend forward (positive), knees backward (negative); `an` lifts the toes.
"""

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from pipeline.animate.canvas import INK, RGB, Ctx, Point
from pipeline.animate.ink import Ink
from pipeline.animate.shapes import PathFn, capsule, closed_curve, ellipse, framed, ribbon
from pipeline.animate.timing import Pose, clamp

SKIN: RGB = (0.93, 0.84, 0.76)
HAIR: RGB = (0.13, 0.11, 0.11)
HOODIE: RGB = (0.33, 0.42, 0.47)
PANTS: RGB = (0.20, 0.21, 0.27)
SOCKS: RGB = (0.86, 0.86, 0.88)

BONE = {"spine": 255.0, "neck": 34.0, "upper": 150.0, "fore": 135.0, "hand": 34.0,
        "thigh": 205.0, "shin": 195.0, "foot": 78.0, "R": 68.0}  # fmt: skip
LEG_LENGTH = BONE["thigh"] + BONE["shin"]

REST: Pose = {
    "lean": 0, "neck": 0,
    "sh_n": 8, "el_n": 12, "wr_n": 0, "sh_f": -6, "el_f": 14, "wr_f": 0,
    "hip_n": 0, "kn_n": -2, "an_n": 0, "hip_f": 0, "kn_f": -2, "an_f": 0,
    "eye": 1.0, "look": 0.0, "lookv": 0.0, "brow": 0.0, "mouth": 0.0, "blink": 1.0,
    "strings": 0.0,
}  # fmt: skip

# Outlines, as (forward, up) in units of the spine (torso, hood) or the foot, and the head as
# (angle, radius) around its centre: curves, not capsules.
TORSO = [
    (-0.17, 1.02), (-0.27, 0.93), (-0.30, 0.62), (-0.27, 0.30), (-0.26, 0.02), (-0.20, -0.1),
    (0.18, -0.1), (0.25, 0.04), (0.29, 0.30), (0.27, 0.62), (0.22, 0.90), (0.10, 1.0),
]  # fmt: skip
HOOD = [(-0.04, 1.06), (-0.2, 1.13), (-0.33, 1.02), (-0.33, 0.86), (-0.2, 0.84), (-0.08, 0.94)]
HEAD = [(-90, 1.0), (-135, 1.01), (180, 0.99), (140, 0.93), (112, 0.86), (80, 0.97), (48, 1.06),
        (18, 1.02), (-20, 1.0), (-55, 1.0)]  # fmt: skip
# (along heel->toe, towards the sole), in units of the foot
FOOT = [(-0.22, -0.2), (-0.3, 0.08), (-0.16, 0.32), (0.5, 0.36), (1.06, 0.18), (1.0, -0.16),
        (0.5, -0.3), (0.06, -0.36)]  # fmt: skip

Joints = dict[str, Point]
HandItem = Callable[[Ctx, Point, float], None]


def d(angle_deg: float, length: float) -> Point:
    a = math.radians(angle_deg)
    return math.sin(a) * length, math.cos(a) * length


def add(p: Point, v: Point) -> Point:
    return p[0] + v[0], p[1] + v[1]


@dataclass(frozen=True, slots=True)
class Skeleton:
    joints: Joints
    head_rot: float  # radians
    hand_angle: dict[str, float]  # degrees, per side


def fk(pose: Mapping[str, float], s: float = 1.0) -> Skeleton:
    """Joint positions with the pelvis at (0, 0), facing +x."""
    b = {k: v * s for k, v in BONE.items()}
    j: Joints = {"pelvis": (0.0, 0.0)}
    up = 180 - pose["lean"]
    j["chest"] = d(up, b["spine"])
    j["shoulder"] = d(up, b["spine"] * 0.86)
    head_dir = up - pose["neck"]
    j["neck"] = add(j["chest"], d(head_dir, b["neck"]))
    j["head"] = add(add(j["neck"], d(head_dir, b["R"] * 0.82)), d(head_dir - 90, b["R"] * 0.08))
    hands: dict[str, float] = {}
    for side in ("n", "f"):
        a1 = pose[f"sh_{side}"]
        a2 = a1 + pose[f"el_{side}"]
        a3 = a2 + pose[f"wr_{side}"]
        j[f"elbow_{side}"] = add(j["shoulder"], d(a1, b["upper"]))
        j[f"wrist_{side}"] = add(j[f"elbow_{side}"], d(a2, b["fore"]))
        j[f"hand_{side}"] = add(j[f"wrist_{side}"], d(a3, b["hand"]))
        hands[side] = a3
        h1 = pose[f"hip_{side}"]
        h2 = h1 + pose[f"kn_{side}"]
        # the hips sit a little apart, so the legs never grow from one point and cross like an X
        j[f"hip_{side}"] = (4 * s, 0.0) if side == "n" else (-5 * s, -3 * s)
        j[f"knee_{side}"] = add(j[f"hip_{side}"], d(h1, b["thigh"]))
        j[f"ankle_{side}"] = add(j[f"knee_{side}"], d(h2, b["shin"]))
        j[f"toe_{side}"] = add(j[f"ankle_{side}"], d(h2 + 90 + pose[f"an_{side}"], b["foot"]))
    return Skeleton(j, math.radians(pose["lean"] + pose["neck"]), hands)


def ik_arm(shoulder: Point, target: Point, upper: float, fore: float) -> tuple[float, float]:
    """Two-bone IK: (shoulder angle, elbow bend) that put the wrist on target (or as close as
    the arm reaches). The elbow bends forward."""
    vx, vy = target[0] - shoulder[0], target[1] - shoulder[1]
    dist = clamp(math.hypot(vx, vy), abs(upper - fore) + 1, upper + fore - 1)
    av = math.degrees(math.atan2(vx, vy))
    a = math.degrees(math.acos(clamp((upper**2 + dist**2 - fore**2) / (2 * upper * dist), -1, 1)))
    b = math.degrees(math.acos(clamp((fore**2 + dist**2 - upper**2) / (2 * fore * dist), -1, 1)))
    return av - a, a + b


def walk_pose(phase: float, amp: float, base: Mapping[str, float] | None = None) -> Pose:
    """A cautious walk. phase in radians, the near heel strikes at pi/2; amp 0..1 eases in/out.

    The knee bends while the leg swings forward, peaking a little before the legs pass, so the
    swinging foot travels under the body instead of kicking back; during the swing the toes
    lift, at the end of the stance they push off.
    """
    p = dict(base or REST)
    sp, cp = math.sin(phase), math.cos(phase)
    a = 17.5 * amp
    p["hip_n"], p["hip_f"] = a * sp, -a * sp
    flex_n = max(0.0, math.cos(phase - 0.45)) ** 1.4
    flex_f = max(0.0, -math.cos(phase - 0.45)) ** 1.4
    p["kn_n"] = -(4 + 30 * flex_n) * amp - 2
    p["kn_f"] = -(4 + 30 * flex_f) * amp - 2
    p["an_n"] = (16 * flex_n - 8 * max(0.0, -cp) * (1 - flex_n)) * amp
    p["an_f"] = (16 * flex_f - 8 * max(0.0, cp) * (1 - flex_f)) * amp
    p["sh_n"], p["sh_f"] = 6 - 16 * sp * amp, 6 + 16 * sp * amp
    p["el_n"] = 18 + 10 * max(0.0, -sp) * amp
    p["el_f"] = 18 + 10 * max(0.0, sp) * amp
    return p


def bob(phase: float, amp: float) -> float:
    """The pelvis's height change in a walk: highest as the legs pass each other."""
    return -7 * amp * math.cos(2 * phase)


def foot_outline(ankle: Point, toe: Point) -> list[Point]:
    """The sock: heel behind the ankle, toes ahead of it, the sole on the ground side."""
    fl = math.hypot(toe[0] - ankle[0], toe[1] - ankle[1]) or 1.0
    ux, uy = (toe[0] - ankle[0]) / fl, (toe[1] - ankle[1]) / fl  # heel -> toe
    vx, vy = -uy, ux  # towards the sole
    return [(ankle[0] + (f * ux + h * vx) * fl, ankle[1] + (f * uy + h * vy) * fl) for f, h in FOOT]


def standing_pelvis(feet_y: float, s: float = 1.0) -> float:
    """The pelvis height that puts a character standing at rest with its soles on feet_y."""
    return feet_y - _STAND * s


def _stand_height() -> float:
    j = fk(REST).joints
    soles = [y for side in "nf" for _, y in foot_outline(j[f"ankle_{side}"], j[f"toe_{side}"])]
    return max(soles)


_STAND = _stand_height()


@dataclass
class Character:
    hoodie: RGB = HOODIE
    hair: RGB = HAIR
    skin: RGB = SKIN
    pants: RGB = PANTS
    socks: RGB = SOCKS

    def draw(
        self,
        c: Ctx,
        ink: Ink,
        pose: Mapping[str, float],
        x: float,
        y: float,
        s: float = 1.0,
        facing: float = 1,
        light: Point = (7, -5),
        hand_item: HandItem | None = None,
        silhouette: bool = False,
    ) -> Skeleton:
        """Draw with the pelvis at (x, y). hand_item(c, hand, angle) draws what the near hand
        holds (a phone). silhouette: plain fills, for cast shadows."""
        sk = fk(pose, s)
        j = sk.joints
        lt = (light[0] * facing, light[1])
        ow = 0.0 if silhouette else 4.5 * s
        c.save()
        c.translate(x, y)
        c.scale(facing, 1)

        def part(path: PathFn, rgb: RGB, shade: float = 0.6) -> None:
            if silhouette:
                c.new_path()
                path(c)
                c.fill()
            else:
                ink.part(c, path, rgb, lt, ow, shade)

        def tone(rgb: RGB, k: float) -> RGB:
            return (rgb[0] * k, rgb[1] * k, rgb[2] * k)

        def arm(side: str, k: float) -> None:
            sh, el, wr, hd = (
                j["shoulder"],
                j[f"elbow_{side}"],
                j[f"wrist_{side}"],
                j[f"hand_{side}"],
            )
            cuff = (wr[0] + (el[0] - wr[0]) * 0.12, wr[1] + (el[1] - wr[1]) * 0.12)
            part(lambda c: capsule(c, wr, 13 * s, hd, 17 * s), tone(self.skin, k))
            a = sk.hand_angle[side]
            th = add(wr, d(a + 55, 22 * s))
            base = add(wr, d(a + 30, 8 * s))
            part(lambda c: capsule(c, base, 8 * s, th, 7 * s), tone(self.skin, k))
            part(
                lambda c: ribbon(c, [sh, el, cuff], [54 * s, 44 * s, 42 * s]), tone(self.hoodie, k)
            )
            if silhouette:
                return
            dx, dy = el[0] - wr[0], el[1] - wr[1]
            ln = math.hypot(dx, dy) or 1.0
            nx, ny = -dy / ln * 19 * s, dx / ln * 19 * s
            cx, cy = cuff[0] + dx / ln * 12 * s, cuff[1] + dy / ln * 12 * s
            ink.line(c, [(cx + nx, cy + ny), (cx - nx, cy - ny)], 2.6 * s, INK, 0.75)  # cuff seam
            if pose[f"el_{side}"] > 35:  # creases inside a bent elbow
                for f in (0.55, 0.85):
                    q0 = (el[0] + nx * f * 0.6, el[1] + ny * f * 0.6)
                    q1 = (q0[0] - dx / ln * 14 * s, q0[1] - dy / ln * 14 * s)
                    ink.line(c, [q0, q1], 2.2 * s, INK, 0.55)

        def leg(side: str, k: float) -> None:
            hp, kn, an, to = (
                j[f"hip_{side}"],
                j[f"knee_{side}"],
                j[f"ankle_{side}"],
                j[f"toe_{side}"],
            )
            foot = foot_outline(an, to)
            part(lambda c: closed_curve(c, foot), tone(self.socks, k))
            hem = (an[0] + (kn[0] - an[0]) * 0.1, an[1] + (kn[1] - an[1]) * 0.1)
            part(lambda c: ribbon(c, [hp, kn, hem], [74 * s, 58 * s, 50 * s]), tone(self.pants, k))

        far = 0.72
        arm("f", far)
        leg("f", far)
        up = 180 - pose["lean"]
        ux, uy = d(up, 1.0)
        spine = BONE["spine"] * s
        part(lambda c: closed_curve(c, framed(j["pelvis"], (ux, uy), spine, HOOD)), self.hoodie)
        part(lambda c: closed_curve(c, framed(j["pelvis"], (ux, uy), spine, TORSO)), self.hoodie)
        if not silhouette:
            hem = framed(j["pelvis"], (ux, uy), spine, [(-0.24, 0.03), (0.0, 0.0), (0.22, 0.05)])
            ink.line(c, [(float(p[0]), float(p[1])) for p in hem], 2.6 * s, INK, 0.7)
            if pose["lean"] > 8:  # folds where the body bends forward
                for f0, h0 in ((0.27, 0.36), (0.25, 0.22)):
                    fold = framed(j["pelvis"], (ux, uy), spine, [(f0, h0), (f0 - 0.09, h0 + 0.01)])
                    ink.line(c, [(float(p[0]), float(p[1])) for p in fold], 2.2 * s, INK, 0.55)
            # the drawstrings swing: secondary motion
            nb = add(j["chest"], d(up - 90, 30 * s))
            for k in (0, 1):
                top = add(nb, d(up - 90, -k * 10 * s))
                tip = add(top, d(pose["strings"] + k * 3, 62 * s))
                ink.line(c, [top, tip], 3.2 * s, (0.92, 0.92, 0.9))
        leg("n", 1.0)
        self._head(c, ink, sk, pose, s, lt, silhouette)
        if hand_item is not None and not silhouette:
            hand_item(c, j["hand_n"], sk.hand_angle["n"])
        arm("n", 1.0)
        c.restore()
        return sk

    def _head(
        self,
        c: Ctx,
        ink: Ink,
        sk: Skeleton,
        pose: Mapping[str, float],
        s: float,
        lt: Point,
        silhouette: bool,
    ) -> None:
        r = BONE["R"] * s
        hx, hy = sk.joints["head"]
        c.save()
        c.translate(hx, hy)
        c.rotate(sk.head_rot)
        neck = (-0.1 * r, 0.9 * r)
        outline = [(math.cos(math.radians(a)) * r * k, math.sin(math.radians(a)) * r * k)
                   for a, k in HEAD]  # fmt: skip
        if silhouette:
            closed_curve(c, outline)
            capsule(c, (0, 0), 0.3 * r, neck, 0.32 * r)
            c.fill()
            c.restore()
            return
        ink.part(c, lambda c: capsule(c, (0, 0.2 * r), 0.3 * r, neck, 0.34 * r), self.skin, lt,
                 4.5 * s, 0.55)  # fmt: skip
        ink.part(c, lambda c: closed_curve(c, outline), self.skin, lt, 4.5 * s, 0.62)
        # nose: a bump that covers the head's outline where it sits
        nx, ny, nr = 0.95 * r, 0.1 * r, 0.15 * r
        c.new_path()
        c.arc(nx, ny, nr, -math.pi / 2, math.pi / 2)
        c.close_path()
        c.set_source_rgb(*self.skin)
        c.fill()
        c.new_path()
        c.arc(nx, ny, nr, -math.pi / 2 + 0.2, math.pi / 2 - 0.1)
        c.set_source_rgb(*INK)
        c.set_line_width(4.5 * s)
        c.stroke()
        ink.part(c, lambda c: ellipse(c, -0.2 * r, 0.16 * r, 0.12 * r, 0.18 * r), self.skin, lt,
                 2.5 * s, 0.6)  # fmt: skip
        c.new_path()
        c.arc(-0.19 * r, 0.16 * r, 0.07 * r, math.radians(-80), math.radians(110))
        c.set_source_rgba(*INK, 0.55)
        c.set_line_width(2.2 * s)
        c.stroke()

        def hair(c: Ctx) -> None:
            c.new_sub_path()
            c.arc(0, 0, r * 1.06, math.radians(128), math.radians(322))
            for px, py in ((0.66, -0.28), (0.38, -0.42), (0.18, -0.3), (-0.08, -0.42),
                           (-0.3, -0.05), (-0.48, 0.55)):  # fmt: skip
                c.line_to(px * r, py * r)
            c.close_path()

        ink.part(c, hair, self.hair, lt, 4.5 * s, 0.7)
        self._face(c, ink, pose, r, s)
        c.restore()

    @staticmethod
    def _face(c: Ctx, ink: Ink, pose: Mapping[str, float], r: float, s: float) -> None:
        blink = pose["blink"]
        ex, ey = 0.55 * r, -0.02 * r
        if pose["eye"] > 1.05:  # wide with fear: the white of the eye shows
            k = min(1.0, (pose["eye"] - 1.0) * 2.5)
            ellipse(c, ex, ey, (0.09 + 0.05 * k) * r, (0.12 + 0.06 * k) * r * blink)
            c.set_source_rgb(0.97, 0.97, 0.95)
            c.fill_preserve()
            c.set_source_rgb(*INK)
            c.set_line_width(3 * s)
            c.stroke()
            ellipse(c, ex + 0.04 * r * pose["look"], ey + 0.03 * r * pose["lookv"], 0.045 * r,
                    0.05 * r * blink)  # fmt: skip
            c.fill()
        else:
            ellipse(c, ex + 0.03 * r * pose["look"], ey + 0.02 * r * pose["lookv"], 0.065 * r,
                    max(0.012, 0.1 * pose["eye"] * blink) * r)  # fmt: skip
            c.set_source_rgb(*INK)
            c.fill()
        b = pose["brow"]
        ink.line(c, [(ex - 0.16 * r, ey - 0.22 * r - 0.05 * r * b),
                     (ex + 0.14 * r, ey - 0.25 * r + 0.07 * r * b)], 5 * s, INK)  # fmt: skip
        mx, my = 0.74 * r, 0.5 * r
        if pose["mouth"] > 0.15:
            ellipse(c, mx, my, 0.06 * r * (0.6 + pose["mouth"]), 0.09 * r * pose["mouth"])
            c.set_source_rgb(0.12, 0.05, 0.06)
            c.fill()
        else:
            ink.line(c, [(mx - 0.1 * r, my), (mx + 0.08 * r, my - 0.02 * r)], 4 * s, INK)
