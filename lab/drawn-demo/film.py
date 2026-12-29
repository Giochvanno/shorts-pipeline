"""'Don't open it' — a 29 s minimalist animated horror short, drawn entirely in code."""

from __future__ import annotations

import itertools
import math
import os
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from engine import (
    FPS,
    INK,
    H,
    LightMap,
    Post,
    W,
    back_out,
    begin_frame,
    cairo,
    capsule,
    circle,
    clamp,
    contact,
    decay_osc,
    ease_in,
    ease_out,
    ellipse,
    encode,
    font,
    glow,
    keyed,
    lerp,
    line,
    new_canvas,
    part,
    poly,
    put_text,
    rrect,
    seg,
    smooth,
    soft_shadow,
    to_bgr,
    vgrad,
    wobble,
)
from rig import REST, SKIN, Character, bob, fk, walk_pose

# The hand-drawn look (the default), with contact shadows and captions in the Shorts safe
# area. LOOK=clean renders the first demo exactly as it was.
NEW_LOOK = os.environ.get("LOOK", "sketch") != "clean"
SAFE_TOP = 250  # the Shorts header covers the top ~11.5% of the frame

DUR = 29.0
HERE = Path(__file__).resolve().parent
OUT = HERE / "out"

TYPE = font("type", 74)
TYPE_S = font("type", 60)
WHISPER = font("type", 58)
SANS = font("sans", 36)
SANS_S = font("sans", 27)
SANS_XS = font("sans", 23)
SANS_B = font("sans_b", 34)
CLOCK = font("light", 190)

MUSTARD = (0.80, 0.60, 0.20)
JESS_HAIR = (0.28, 0.17, 0.12)
WHITE_T = (236, 236, 238)
RED_T = (225, 60, 55)
GREY_T = (175, 178, 188)

hero = Character(organic=NEW_LOOK)


def cam(c, z, cx, cy, rot=0.0, shake=(0.0, 0.0)):
    c.translate(W / 2 + shake[0], H / 2 + shake[1])
    c.rotate(rot)
    c.scale(z, z)
    c.translate(-cx, -cy)


def knock_shake(t, times, amp=14.0):
    x = y = 0.0
    for k in times:
        o = decay_osc(t, k, 9.0, 9.0)
        x += o * amp
        y += decay_osc(t, k + 0.01, 7.0, 9.0) * amp * 0.7
    return x, y


def typed(t, start, cps=16.0):
    return (t - start) * cps if t >= start else -1


def ik_arm(shoulder, target, l1, l2):
    """Two-bone IK in rig angles (0 = down, 90 = forward); elbow bends forward."""
    vx, vy = target[0] - shoulder[0], target[1] - shoulder[1]
    dist = clamp(math.hypot(vx, vy), abs(l1 - l2) + 1, l1 + l2 - 1)
    av = math.degrees(math.atan2(vx, vy))
    a = math.degrees(math.acos(clamp((l1 * l1 + dist * dist - l2 * l2) / (2 * l1 * dist), -1, 1)))
    b = math.degrees(math.acos(clamp((l2 * l2 + dist * dist - l1 * l1) / (2 * l2 * dist), -1, 1)))
    return av - a, a + b


# =====================================================================================
# Shot 1 — the living room, 0.0-4.0
# =====================================================================================

S1_PELVIS = (330, 1162)
TABLE_Y = 1196
SIT = dict(
    REST,
    lean=-5,
    neck=-10,
    sh_n=32,
    el_n=48,
    wr_n=10,
    sh_f=26,
    el_f=52,
    wr_f=10,
    hip_n=86,
    kn_n=-76,
    an_n=-4,
    hip_f=82,
    kn_f=-72,
    an_f=-4,
    eye=0.45,
    brow=0.2,
)


def _s1_reach():
    p = dict(SIT, lean=36, neck=24, eye=1.15, brow=-0.6, look=0.5, lookv=1.0)
    j = fk(p)
    sx, sy = j["shoulder"]
    target = (650 - S1_PELVIS[0] - 30, TABLE_Y - 18 - S1_PELVIS[1])
    a1, el = ik_arm((sx, sy), target, 150, 135)
    p.update(sh_n=a1, el_n=el, wr_n=20)
    jj = fk(p)
    phone = (S1_PELVIS[0] + jj["hand_n"][0], TABLE_Y - 8)
    return p, phone


S1_REACH, S1_PHONE_REST = _s1_reach()
S1_KEYS = [
    (0.0, SIT),
    (1.30, SIT),
    (1.40, dict(SIT, lean=-7, neck=-16, eye=1.2, brow=-0.5)),  # startle
    (1.62, dict(SIT, lean=8, neck=30, eye=1.1, brow=-0.5, look=0.6, lookv=1.0)),  # looks down
    (2.08, S1_REACH),  # reaches
    (2.18, S1_REACH),
    (
        2.80,
        dict(
            SIT,
            lean=15,
            neck=26,
            sh_n=34,
            el_n=120,
            wr_n=-8,
            sh_f=40,
            el_f=96,
            wr_f=-4,
            hip_n=88,
            kn_n=-80,
            eye=1.0,
            brow=-0.4,
            look=0.6,
            lookv=0.3,
        ),
    ),  # reads
    (
        4.0,
        dict(
            SIT,
            lean=18,
            neck=28,
            sh_n=36,
            el_n=118,
            wr_n=-6,
            sh_f=42,
            el_f=94,
            wr_f=-4,
            hip_n=88,
            kn_n=-80,
            eye=1.05,
            brow=-0.7,
            look=0.7,
            lookv=0.3,
        ),
    ),
]


def s1_pose(t):
    p = keyed(S1_KEYS, t)
    # overlap: the forearm and hand trail the shoulder a little
    lag = keyed(S1_KEYS, t - 0.06)
    p["el_n"], p["wr_n"] = lag["el_n"], keyed(S1_KEYS, t - 0.1)["wr_n"]
    p["blink"] = 0.1 if (t % 3.1) < 0.1 and t < 1.2 else 1.0
    p["lean"] += math.sin(t * 2.2) * 0.8  # breathing
    p["strings"] = (
        -p["lean"] * 0.6 + decay_osc(t, 1.4, 2.2, 3.0) * 12 + decay_osc(t, 2.2, 2.0, 3.0) * 10
    )
    return p


def phone_side(c, lit, glowing=True):
    """A phone seen edge-on, centred at the origin, long axis vertical, screen facing -x."""
    rrect(c, -8, -46, 16, 92, 6)
    c.set_source_rgb(0.08, 0.08, 0.1)
    c.fill()
    if lit > 0:
        line(c, [(-8, -40), (-8, 40)], 4, (0.75, 0.88, 1.0), lit)
        if glowing:
            glow(c, -30, 0, 90, (0.55, 0.75, 1.0), 0.35 * lit)


def s1_phone_lit(t):
    if t < 1.2:
        return 0.0
    buzz = 1.0 if (1.2 <= t < 1.45 or 1.6 <= t < 1.85) else 0.0
    return 0.8 + 0.2 * buzz


def draw_living_room(c, t):
    # ceiling and wall
    vgrad(c, 0, 0, W, 340, (0.10, 0.10, 0.13), (0.17, 0.17, 0.21))
    c.set_source_rgb(0.44, 0.45, 0.53)
    c.rectangle(0, 330, W, 1030)
    c.fill()
    for x in range(-10, W, 64):  # wallpaper stripes
        c.set_source_rgba(0.30, 0.30, 0.38, 0.22)
        c.rectangle(x, 330, 18, 1030)
        c.fill()
    c.set_source_rgb(0.26, 0.26, 0.31)
    c.rectangle(0, 322, W, 16)
    c.fill()
    c.rectangle(0, 1318, W, 36)
    c.fill()
    # floor with planks receding
    vgrad(c, 0, 1352, W, H - 1352, (0.30, 0.25, 0.22), (0.40, 0.33, 0.28))
    y, gap = 1352, 18
    while y < H:
        line(c, [(0, y), (W, y)], 2, (0.18, 0.14, 0.12), 0.6)
        y += gap
        gap *= 1.32
    if NEW_LOOK:  # contact shadows ground the furniture
        contact(c, 387, 1360, 250, 18, 0.6)
        contact(c, 765, 1344, 170, 12, 0.5)
        contact(c, 90, 1347, 62, 9, 0.55)
    # window with the moon and a bare branch
    c.set_source_rgb(0.22, 0.22, 0.26)
    rrect(c, 70, 488, 270, 400, 6)
    c.fill()
    vgrad(c, 88, 506, 234, 364, (0.42, 0.52, 0.74), (0.62, 0.70, 0.86))
    c.set_source_rgb(0.95, 0.96, 0.9)
    circle(c, 268, 580, 34)
    c.fill()
    c.set_source_rgb(0.46, 0.55, 0.76)
    circle(c, 254, 570, 30)
    c.fill()
    line(c, [(88, 760), (170, 720), (230, 650), (300, 610)], 7, (0.12, 0.12, 0.15))
    line(c, [(170, 720), (205, 760), (240, 770)], 4, (0.12, 0.12, 0.15))
    line(c, [(230, 650), (250, 690)], 3, (0.12, 0.12, 0.15))
    c.set_source_rgb(0.22, 0.22, 0.26)
    c.rectangle(201, 506, 8, 364)
    c.rectangle(88, 684, 234, 8)
    c.fill()
    for x0, x1 in ((40, 108), (302, 370)):  # curtains with folds
        sway = math.sin(t * 0.9 + x0) * 4
        poly(c, [(x0, 470), (x1, 470), (x1 + sway, 930), (x0 + sway * 0.5, 930)])
        c.set_source_rgb(0.36, 0.22, 0.26)
        c.fill()
        for k in range(3):
            fx = x0 + (x1 - x0) * (k + 1) / 4
            line(c, [(fx, 475), (fx + sway * 0.7, 925)], 4, (0.22, 0.12, 0.15), 0.7)
    line(c, [(30, 470), (380, 470)], 8, (0.16, 0.16, 0.18))
    # picture and clock
    c.set_source_rgb(0.16, 0.14, 0.13)
    rrect(c, 418, 520, 170, 210, 4)
    c.fill()
    vgrad(c, 432, 534, 142, 182, (0.46, 0.50, 0.56), (0.36, 0.40, 0.38))
    poly(c, [(432, 690), (480, 630), (520, 660), (574, 600), (574, 716), (432, 716)])
    c.set_source_rgb(0.26, 0.30, 0.28)
    c.fill()
    cx, cy, r = 740, 640, 62
    part(c, lambda c: circle(c, cx, cy, r), (0.86, 0.85, 0.80), (0, 0), 4, 0.8)
    for k in range(12):
        a = k * math.pi / 6
        line(
            c,
            [
                (cx + math.sin(a) * r * 0.78, cy - math.cos(a) * r * 0.78),
                (cx + math.sin(a) * r * 0.9, cy - math.cos(a) * r * 0.9),
            ],
            3,
            INK,
        )
    for ang, ln, wd in (
        (math.radians((2 + 14 / 60) * 30), 0.48, 6),
        (math.radians(14 * 6), 0.72, 4),
    ):
        line(c, [(cx, cy), (cx + math.sin(ang) * r * ln, cy - math.cos(ang) * r * ln)], wd, INK)
    sec = math.radians(6 * (31 + int(t)))
    line(
        c,
        [(cx, cy), (cx + math.sin(sec) * r * 0.8, cy - math.cos(sec) * r * 0.8)],
        2,
        (0.7, 0.15, 0.15),
    )
    # doorway to the hall, the front door far away with light under it
    c.set_source_rgb(0.24, 0.24, 0.28)
    c.rectangle(930, 520, 160, 840)
    c.fill()
    c.set_source_rgb(0.035, 0.035, 0.05)
    c.rectangle(950, 540, 140, 812)
    c.fill()
    c.set_source_rgb(0.10, 0.09, 0.10)
    c.rectangle(985, 860, 70, 330)
    c.fill()
    c.set_source_rgb(1.0, 0.72, 0.38)
    c.rectangle(985, 1188, 70, 5)
    c.fill()
    # plant
    for k, (dx, h, rot) in enumerate(
        ((0, 150, -0.35), (20, 190, 0.05), (40, 140, 0.4), (10, 120, -0.6))
    ):
        leaf = (75 + dx + math.sin(rot) * h * 0.5, 1230 - h * 0.5, 26, h * 0.5, rot)
        if NEW_LOOK:
            part(c, lambda c, lf=leaf: ellipse(c, *lf), (0.22 + k * 0.02, 0.34, 0.26), (4, -3), 2.5)
        else:
            ellipse(c, *leaf)
            c.set_source_rgb(0.16 + k * 0.02, 0.26, 0.20)
            c.fill()
    part(
        c,
        lambda c: poly(c, [(40, 1240), (140, 1240), (128, 1345), (52, 1345)]),
        (0.42, 0.28, 0.22),
        (4, -3),
        3,
    )
    # couch
    part(c, lambda c: rrect(c, 160, 930, 110, 330, 42), (0.46, 0.27, 0.30), (6, -4), 4)
    part(c, lambda c: ellipse(c, 268, 1100, 48, 70, -0.25), (0.62, 0.56, 0.40), (6, -4), 4)
    part(c, lambda c: rrect(c, 182, 1226, 410, 96, 20), (0.36, 0.20, 0.23), (6, -4), 4)
    part(c, lambda c: rrect(c, 196, 1154, 390, 94, 30), (0.50, 0.30, 0.33), (6, -4), 4)
    for lx in (210, 560):
        c.set_source_rgb(0.12, 0.09, 0.08)
        c.rectangle(lx, 1320, 16, 40)
        c.fill()
    # coffee table, mug and remote
    part(c, lambda c: rrect(c, 612, TABLE_Y, 300, 22, 6), (0.34, 0.24, 0.18), (4, -3), 4)
    for lx in (632, 880):
        c.set_source_rgb(0.20, 0.14, 0.11)
        c.rectangle(lx, TABLE_Y + 20, 14, 1340 - TABLE_Y - 20)
        c.fill()
    part(c, lambda c: rrect(c, 830, TABLE_Y - 58, 50, 58, 8), (0.80, 0.78, 0.74), (4, -3), 4)
    line(c, [(880, TABLE_Y - 44), (896, TABLE_Y - 36), (880, TABLE_Y - 22)], 6, INK)
    part(c, lambda c: rrect(c, 730, TABLE_Y - 12, 70, 12, 4), (0.16, 0.16, 0.18), (2, -2), 3)


def s1_light(t, lm, phone_xy, lit):
    lm.point(205, 690, 620, (0.40, 0.48, 0.72), 1.0)
    lm.shape(lambda c: rrect(c, 88, 506, 234, 364, 4), (1.2, 1.25, 1.3), 1.0)
    lm.shape(
        lambda c: poly(c, [(110, 1352), (330, 1352), (560, 1640), (250, 1640)]),
        (0.55, 0.62, 0.85),
        1.0,
    )
    lm.point(1020, 1190, 170, (1.0, 0.62, 0.32), 1.3)
    if lit > 0:
        lm.point(phone_xy[0], phone_xy[1], 430, (0.60, 0.78, 1.15), 1.45 * lit)
        lm.point(
            phone_xy[0] - 160,
            phone_xy[1] - 220,
            760,
            (0.45, 0.58, 0.9),
            0.9 * lit * seg(t, 2.2, 2.9),
        )
        lm.point(phone_xy[0], phone_xy[1], 110, (0.8, 0.9, 1.2), 1.2 * lit)


def s1_frame(t):
    s, c = new_canvas()
    z = 1.0 + 0.10 * smooth(t / 4.0)
    cx, cy = lerp(540, 470, smooth(t / 4.0)), lerp(960, 1010, smooth(t / 4.0))
    sh = (wobble(t, 1.0, 0.6) * 3, wobble(t, 2.0, 0.6) * 3)
    cam(c, z, cx, cy, 0, sh)
    draw_living_room(c, t)
    p = s1_pose(t)
    j = fk(p)
    hand = (S1_PELVIS[0] + j["hand_n"][0], S1_PELVIS[1] + j["hand_n"][1])
    lit = s1_phone_lit(t)
    grabbed = t >= 2.12
    lift = seg(t, 2.15, 2.75)
    if grabbed:
        phone_xy = hand
        rot = lerp(math.pi / 2, 0.32, lift)
    else:
        jitter = math.sin(t * 160) * 3 if lit > 0.95 else 0.0
        phone_xy = (S1_PHONE_REST[0] + jitter, S1_PHONE_REST[1])
        rot = math.pi / 2
    # the phone light throws a big shadow of the head and shoulders up the wall behind
    if lift > 0:

        def shadow_tf(k):
            k.translate(W / 2 + sh[0], H / 2 + sh[1])
            k.scale(z, z)
            k.translate(-cx, -cy)
            k.rectangle(0, 330, W, 990)
            k.clip()
            k.translate(phone_xy[0], phone_xy[1])
            k.translate(-30, 40)
            k.scale(2.7, 2.7)
            k.translate(-phone_xy[0], -phone_xy[1])

        soft_shadow(
            c, lambda k: hero.draw(k, p, *S1_PELVIS, silhouette=True), 0.72 * lift, 6, shadow_tf
        )
    if not grabbed:
        c.save()
        c.translate(*phone_xy)
        c.rotate(rot)
        phone_side(c, lit)
        c.restore()

    def item(k, hxy, a):
        k.save()
        k.translate(hxy[0] + 6, hxy[1] - 8)
        k.rotate(rot)
        phone_side(k, lit)
        k.restore()

    if NEW_LOOK:
        for side in ("n", "f"):
            fx = S1_PELVIS[0] + (j[f"ankle_{side}"][0] + j[f"toe_{side}"][0]) / 2
            contact(c, fx, 1350, 62, 10, 0.5)
    hero.draw(
        c,
        p,
        *S1_PELVIS,
        light=(-6, -6) if lift > 0.5 else (8, -5),
        hand_item=item if grabbed else None,
    )
    frame = to_bgr(s)
    lm = LightMap((0.22, 0.24, 0.32))
    cam(lm.c, z, cx, cy, 0, sh)
    s1_light(t, lm, (phone_xy[0] - 30, phone_xy[1]), lit)
    frame = lm.apply(frame)
    cap_y = SAFE_TOP + 40 if NEW_LOOK else 210
    put_text(frame, "2:14 AM.", TYPE, WHITE_T, W / 2, cap_y, shown=typed(t, 0.4, 14))
    return frame, {}


# =====================================================================================
# Shot 2 — the phone, 4.0-7.5
# =====================================================================================

PX0, PY0, PX1, PY1 = 190, 250, 890, 1690
SX0, SY0, SX1, SY1 = PX0 + 20, PY0 + 20, PX1 - 20, PY1 - 20
MSGS = [  # (appear time, text, incoming)
    (4.40, "locked out lol", True),
    (5.30, "can u open the door", True),
    (6.50, "im right outside", True),
]
BUBBLE_Y = [860, 958, 1056]


def bubble_w(text):
    return SANS.getlength(text) + 56


def draw_hands_back(c, t, light):
    """Sleeves, palms and fingertips behind the phone (they peek out past its edges)."""
    sleeve = (0.30, 0.38, 0.43)
    part(c, lambda c: capsule(c, (40, 2150), 130, (200, 1700), 100), sleeve, light, 5)
    part(c, lambda c: capsule(c, (1040, 2150), 130, (880, 1700), 100), sleeve, light, 5)
    part(c, lambda c: ellipse(c, 225, 1600, 120, 150, 0.45), SKIN, light, 5, 0.62)
    part(c, lambda c: ellipse(c, 855, 1600, 120, 150, -0.45), SKIN, light, 5, 0.62)
    for k in range(3):
        y = 1250 + k * 78
        part(c, lambda c: capsule(c, (240, y + 10), 30, (172, y - 4), 27), SKIN, light, 5, 0.62)
        part(c, lambda c: capsule(c, (840, y + 10), 30, (908, y - 4), 27), SKIN, light, 5, 0.62)


def thumb(c, base, tip, light, r0=46, r1=33):
    """A thumb with a nail, so it reads as a thumb and not a stick."""
    part(c, lambda c: capsule(c, base, r0, tip, r1), SKIN, light, 5, 0.62)
    ang = math.atan2(tip[1] - base[1], tip[0] - base[0])
    nx, ny = tip[0] - math.cos(ang) * r1 * 0.45, tip[1] - math.sin(ang) * r1 * 0.45
    part(
        c,
        lambda c: ellipse(c, nx, ny, r1 * 0.62, r1 * 0.48, ang),
        (0.97, 0.9, 0.86),
        light,
        2.2,
        0.8,
        hatch=False,
    )


def draw_thumbs(c, t, light):
    tw = math.sin(t * 11) * 2 * seg(t, 6.9, 7.0)
    if NEW_LOOK:
        thumb(c, (250, 1660), (334 + tw, 1500), light, 50, 36)
        thumb(c, (830, 1660), (748 - tw, 1510), light, 50, 36)
        return
    part(c, lambda c: capsule(c, (250, 1640), 46, (352 + tw, 1452), 33), SKIN, light, 5, 0.62)
    part(c, lambda c: capsule(c, (830, 1640), 46, (735 - tw, 1470), 33), SKIN, light, 5, 0.62)
    for x0, y0, x1, y1 in ((352 + tw, 1452, 330, 1478), (735 - tw, 1470, 757, 1494)):
        line(c, [(x0 - 14, y0 + 2), (x1, y1 + 4)], 3, INK, 0.35)


def s2_frame(t):
    s, c = new_canvas()
    knocks = (6.9, 7.1, 7.3)
    kx, ky = knock_shake(t, knocks, 16)
    z = 1.0 + 0.05 * smooth((t - 4.0) / 3.5)
    rot = math.radians(wobble(t, 4.0, 0.7) * 0.7) + decay_osc(t, 6.9, 3.0, 4.0) * 0.02
    sh = (wobble(t, 5.0, 0.8) * 7 + kx, wobble(t, 6.0, 0.8) * 7 + ky)
    # out-of-focus room behind
    c.set_source_rgb(0.05, 0.05, 0.07)
    c.paint()
    glow(c, 160, 360, 420, (0.35, 0.42, 0.62), 0.35)
    glow(c, 960, 1500, 380, (0.5, 0.32, 0.3), 0.12)
    cam(c, z, 540, 960, rot, sh)
    lit_light = (8, -6)
    draw_hands_back(c, t, lit_light)
    # phone body and screen
    part(
        c,
        lambda c: rrect(c, PX0, PY0, PX1 - PX0, PY1 - PY0, 92),
        (0.10, 0.10, 0.12),
        (6, -6),
        4,
        0.7,
    )
    c.set_source_rgb(0.035, 0.035, 0.045)
    rrect(c, SX0, SY0, SX1 - SX0, SY1 - SY0, 74)
    c.fill()
    c.set_source_rgb(0.0, 0.0, 0.0)
    rrect(c, 470, SY0 + 16, 140, 36, 18)
    c.fill()
    # header
    c.set_source_rgb(0.08, 0.08, 0.09)
    c.rectangle(SX0, 330, SX1 - SX0, 190)
    c.fill()
    line(c, [(SX0, 520), (SX1, 520)], 2, (0.2, 0.2, 0.22))
    line(c, [(270, 390), (248, 412), (270, 434)], 6, (0.35, 0.55, 1.0))
    part(c, lambda c: circle(c, 540, 400, 44), MUSTARD, (0, 0), 0, 0.85)
    # old messages
    rrect(c, 872 - 30 - bubble_w("can u grab milk"), 600, bubble_w("can u grab milk"), 70, 34)
    c.set_source_rgb(0.16, 0.40, 0.92)
    c.fill()
    rrect(c, 240, 690, bubble_w("ok"), 70, 34)
    c.set_source_rgb(0.20, 0.20, 0.22)
    c.fill()
    # new messages pop in
    pops = []
    for (ta, text, _), y in zip(MSGS, BUBBLE_Y, strict=False):
        if t < ta:
            continue
        k = back_out(clamp((t - ta) / 0.22))
        c.save()
        c.translate(240, y + 70)
        c.scale(0.6 + 0.4 * k, 0.6 + 0.4 * k)
        c.set_source_rgba(0.22, 0.22, 0.24, clamp((t - ta) / 0.1))
        rrect(c, 0, -70, bubble_w(text), 70, 34)
        c.fill()
        c.restore()
        pops.append((text, y, clamp((t - ta - 0.06) / 0.12)))
    if 5.85 <= t < 6.5:  # typing dots
        c.set_source_rgb(0.22, 0.22, 0.24)
        rrect(c, 240, BUBBLE_Y[2], 130, 70, 34)
        c.fill()
        for k in range(3):
            a = 0.35 + 0.65 * max(0.0, math.sin((t - 5.85) * 9 - k * 0.9))
            c.set_source_rgba(0.75, 0.75, 0.78, a)
            circle(c, 278 + k * 28, BUBBLE_Y[2] + 35, 9)
            c.fill()
    # input bar
    c.set_source_rgb(0.12, 0.12, 0.13)
    rrect(c, 300, 1560, 520, 66, 33)
    c.fill()
    c.set_source_rgb(0.20, 0.20, 0.22)
    circle(c, 252, 1593, 30)
    c.fill()
    # a faint reflection across the glass
    c.save()
    rrect(c, SX0, SY0, SX1 - SX0, SY1 - SY0, 74)
    c.clip()
    poly(c, [(SX0, 900), (SX1, 520), (SX1, 640), (SX0, 1020)])
    c.set_source_rgba(1, 1, 1, 0.025)
    c.fill()
    c.restore()
    draw_thumbs(c, t, lit_light)
    frame = to_bgr(s)
    lm = LightMap((0.30, 0.32, 0.42))
    cam(lm.c, z, 540, 960, rot, sh)
    lm.point(540, 980, 980, (0.62, 0.72, 1.0), 0.95)
    lm.shape(lambda c: rrect(c, SX0, SY0, SX1 - SX0, SY1 - SY0, 74), (1, 1, 1), 0.55)
    frame = lm.apply(frame, blur=4)
    # text sits on top (screen text is self-lit); it follows the camera roughly
    m = np.array([[1, 0], [0, 1]])
    ox = W / 2 + sh[0] - 540 * z
    oy = H / 2 + sh[1] - 960 * z

    def at(x, y):
        dx, dy = (x - 540) * z, (y - 960) * z
        cr, sr = math.cos(rot), math.sin(rot)
        return W / 2 + sh[0] + dx * cr - dy * sr, H / 2 + sh[1] + dx * sr + dy * cr

    del m, ox, oy
    put_text(frame, "2:14", SANS_B, (235, 235, 240), *at(300, 268))
    put_text(frame, "J", SANS_B, (40, 30, 10), *at(540, 380), shadow=False)
    put_text(frame, "Jess", SANS_S, (225, 225, 230), *at(540, 452), shadow=False)
    put_text(frame, "Yesterday 6:02 PM", SANS_S, (130, 130, 138), *at(540, 552), shadow=False)
    put_text(
        frame,
        "can u grab milk",
        SANS,
        (245, 245, 250),
        *at(872 - 30 - bubble_w("can u grab milk") + 28, 614),
        anchor="left",
        shadow=False,
    )
    put_text(frame, "ok", SANS, (230, 230, 235), *at(268, 704), anchor="left", shadow=False)
    put_text(frame, "Today 2:13 AM", SANS_S, (130, 130, 138), *at(540, 800), shadow=False)
    for text, y, a in pops:
        put_text(
            frame,
            text,
            SANS,
            (235, 235, 240),
            *at(268, y + 14),
            anchor="left",
            alpha=a,
            shadow=False,
        )
    put_text(frame, "Message", SANS_S, (110, 110, 118), *at(340, 1578), anchor="left", shadow=False)
    return frame, {}


# =====================================================================================
# Shot 3 — the hallway, 7.5-12.0 (tracking shot)
# =====================================================================================

FLOOR = 1430
FEET_Y = 1478
DOOR_X0, DOOR_X1 = 2050, 2330
S3_SCALE = 1.04
STEP0, STEP = 7.9, 0.45


def s3_amp(t):
    return seg(t, 7.55, STEP0) * (1 - seg(t, 10.15, 10.55))


def _s3_track():
    ts = np.arange(int(7.5 * FPS), int(12.0 * FPS) + 1) / FPS
    amps = np.array([s3_amp(t) for t in ts])
    raw = np.cumsum(amps) / FPS
    x = 300 + raw / raw[-1] * (1850 - 300)
    camx = np.empty_like(x)
    cur = x[0] + 140
    for i, v in enumerate(x):  # the camera lags behind like a person filming
        cur += (v + 150 - cur) * 0.09
        camx[i] = cur
    return ts, x, camx


S3_TS, S3_X, S3_CAM = _s3_track()


def s3_at(t, arr):
    return float(np.interp(t, S3_TS, arr))


def s3_pose(t):
    amp = s3_amp(t)
    ph = math.pi / 2 + math.pi * (t - STEP0) / STEP
    base = dict(REST, lean=6, neck=4, eye=1.0, brow=-0.3)
    p = walk_pose(ph, amp, base)
    p["lean"] = 6 + 3 * amp + math.sin(t * 2.0) * 0.6
    # at the door: lean in, then flinch at each knock
    p["lean"] += 5 * seg(t, 10.4, 10.7)
    fl = sum(max(0.0, decay_osc(t, k, 1.5, 4.0)) for k in (10.75, 10.95, 11.15))
    p["lean"] -= 12 * min(1.0, fl)
    p["neck"] = 4 - 6 * min(1.0, fl)
    if t > 10.75:
        p["eye"] = 1.35
        p["brow"] = -1.0
        p["mouth"] = 0.25
    if t > 11.4:  # the near hand starts towards the lock
        k = seg(t, 11.4, 12.0)
        p["sh_n"] = lerp(p["sh_n"], 62, k)
        p["el_n"] = lerp(p["el_n"], 40, k)
    p["strings"] = (
        10 * math.sin(ph - 0.7) * amp - p["lean"] * 0.5 + 14 * decay_osc(t, 10.75, 2.5, 3.0)
    )
    return p, ph, amp


def draw_hall(c, t, knock):
    vgrad(c, 0, 0, 2700, 440, (0.08, 0.08, 0.1), (0.15, 0.15, 0.18))
    c.set_source_rgb(0.42, 0.42, 0.48)
    c.rectangle(0, 430, 2700, 1000)
    c.fill()
    c.set_source_rgb(0.34, 0.34, 0.39)
    c.rectangle(0, 1050, 2700, 380)
    c.fill()
    for x in range(0, 2700, 150):
        line(c, [(x, 1070), (x, 1410)], 3, (0.27, 0.27, 0.31), 0.7)
    line(c, [(0, 1050), (2700, 1050)], 10, (0.28, 0.28, 0.32))
    line(c, [(0, 432), (2700, 432)], 14, (0.24, 0.24, 0.27))
    c.set_source_rgb(0.22, 0.22, 0.25)
    c.rectangle(0, FLOOR - 26, 2700, 30)
    c.fill()
    vgrad(c, 0, FLOOR, 2700, H - FLOOR, (0.28, 0.23, 0.2), (0.38, 0.31, 0.26))
    y, gap = FLOOR, 22
    while y < H:
        line(c, [(0, y), (2700, y)], 2, (0.17, 0.13, 0.11), 0.6)
        y += gap
        gap *= 1.3
    # the living-room doorway behind
    c.set_source_rgb(0.26, 0.26, 0.3)
    c.rectangle(-20, 540, 200, 890)
    c.fill()
    c.set_source_rgb(0.06, 0.06, 0.08)
    c.rectangle(-20, 560, 180, 870)
    c.fill()
    # picture
    c.set_source_rgb(0.15, 0.13, 0.12)
    rrect(c, 380, 620, 150, 190, 4)
    c.fill()
    vgrad(c, 394, 634, 122, 162, (0.5, 0.46, 0.42), (0.3, 0.3, 0.34))
    ellipse(c, 440, 700, 22, 26)
    ellipse(c, 476, 704, 20, 24)
    c.set_source_rgb(0.2, 0.2, 0.23)
    c.fill()
    # console table, keys with a yellow J tag in the bowl
    part(c, lambda c: rrect(c, 630, 1108, 210, 20, 5), (0.34, 0.25, 0.19), (5, -3), 4)
    for lx in (645, 812):
        c.set_source_rgb(0.2, 0.14, 0.11)
        c.rectangle(lx, 1126, 14, FLOOR - 1126 + 30)
        c.fill()
    part(c, lambda c: ellipse(c, 750, 1098, 56, 16), (0.62, 0.6, 0.56), (3, -3), 3)
    line(c, [(730, 1086), (748, 1080), (764, 1088)], 4, (0.7, 0.68, 0.6))
    part(c, lambda c: rrect(c, 760, 1068, 22, 28, 4), MUSTARD, (2, -2), 2.5)
    part(
        c,
        lambda c: poly(c, [(668, 1108), (700, 1108), (694, 1050), (674, 1050)]),
        (0.5, 0.48, 0.44),
        (3, -3),
        3,
    )
    part(
        c,
        lambda c: poly(c, [(650, 1052), (718, 1052), (704, 1000), (664, 1000)]),
        (0.7, 0.66, 0.58),
        (3, -3),
        3,
    )
    # light switch
    part(c, lambda c: rrect(c, 930, 930, 46, 76, 6), (0.75, 0.74, 0.7), (3, -3), 3)
    # coat hooks, coats and the shoe rack
    line(c, [(1090, 760), (1460, 760)], 12, (0.25, 0.2, 0.17))
    part(
        c,
        lambda c: poly(c, [(1150, 770), (1225, 770), (1262, 1210), (1110, 1210)]),
        (0.22, 0.24, 0.3),
        (4, -3),
        4,
    )
    part(
        c,
        lambda c: poly(c, [(1310, 770), (1372, 770), (1410, 1120), (1286, 1120)]),
        (0.40, 0.38, 0.36),
        (4, -3),
        4,
    )
    part(
        c,
        lambda c: capsule(c, (1470, 900), 12, (1430, FLOOR - 10), 14),
        (0.15, 0.15, 0.18),
        (3, -3),
        3,
    )
    part(c, lambda c: rrect(c, 1120, 1335, 300, 18, 3), (0.3, 0.22, 0.17), (3, -3), 3)
    for sx, col in (
        (1140, (0.12, 0.12, 0.14)),
        (1230, (0.55, 0.52, 0.5)),
        (1320, (0.12, 0.12, 0.14)),
    ):
        part(c, lambda c: rrect(c, sx, 1300, 78, 34, 14), col, (3, -3), 3)
    # mirror
    part(c, lambda c: circle(c, 1680, 830, 86), (0.3, 0.28, 0.24), (4, -3), 4)
    vgrad(c, 1606, 756, 148, 148, (0.2, 0.24, 0.3), (0.1, 0.12, 0.16))
    c.set_source_rgba(0, 0, 0, 0)
    line(c, [(1630, 790), (1660, 770)], 6, (0.55, 0.6, 0.7), 0.5)
    # the front door, which shakes on each knock
    kx = knock * 6
    c.set_source_rgb(0.24, 0.24, 0.27)
    c.rectangle(DOOR_X0 - 26, 520, DOOR_X1 - DOOR_X0 + 52, FLOOR - 520)
    c.fill()
    c.save()
    c.translate(kx, 0)
    part(
        c,
        lambda c: c.rectangle(DOOR_X0, 540, DOOR_X1 - DOOR_X0, FLOOR - 540 - 6),
        (0.36, 0.31, 0.29),
        (4, -3),
        3,
    )
    for py, ph in ((580, 360), (990, 380)):
        line(
            c,
            [
                (DOOR_X0 + 36, py),
                (DOOR_X1 - 36, py),
                (DOOR_X1 - 36, py + ph),
                (DOOR_X0 + 36, py + ph),
                (DOOR_X0 + 36, py),
            ],
            4,
            (0.22, 0.19, 0.18),
        )
    part(c, lambda c: circle(c, 2190, 830, 13), (0.62, 0.5, 0.3), (2, -2), 3)
    c.set_source_rgb(1.0, 0.78, 0.45)
    circle(c, 2190, 830, 5)
    c.fill()
    part(c, lambda c: rrect(c, 2080, 900, 70, 20, 4), (0.62, 0.62, 0.64), (2, -2), 2.5)
    line(c, [(DOOR_X0 - 10, 935), (2040, 960), (2072, 956), (2090, 910)], 5, (0.55, 0.55, 0.58))
    part(c, lambda c: circle(c, 2096, 1000, 18), (0.62, 0.5, 0.3), (2, -2), 3)
    part(c, lambda c: circle(c, 2096, 1070, 20), (0.62, 0.5, 0.3), (2, -2), 3)
    part(c, lambda c: rrect(c, 2096, 1062, 74, 16, 6), (0.62, 0.5, 0.3), (2, -2), 3)
    c.restore()
    # the light under the door, broken by two feet
    c.set_source_rgb(1.0, 0.75, 0.42)
    c.rectangle(DOOR_X0, FLOOR - 8, DOOR_X1 - DOOR_X0, 8)
    c.fill()
    c.set_source_rgb(0.05, 0.04, 0.04)
    for fx in (2140, 2222):
        c.rectangle(fx, FLOOR - 8, 44, 8)
        c.fill()


def s3_frame(t):
    s, c = new_canvas()
    knocks = (10.75, 10.95, 11.15)
    knock = sum(max(0.0, 1 - (t - k) / 0.12) for k in knocks if k <= t < k + 0.12)
    kx, ky = knock_shake(t, knocks, 9)
    z = 1.12
    camx = s3_at(t, S3_CAM)
    camx = clamp(camx, W / 2 / z, 2650 - W / 2 / z)
    cy = 1000 + 30 * seg(t, 10.4, 11.6)
    sh = (wobble(t, 7.0, 1.1) * 4 + kx, wobble(t, 8.0, 1.0) * 3 + ky)
    zz = z + 0.06 * seg(t, 10.6, 12.0)
    cam(c, zz, camx, cy, 0, sh)
    draw_hall(c, t, knock)
    p, ph, amp = s3_pose(t)
    x = s3_at(t, S3_X)
    pel_y = FEET_Y - 400 * S3_SCALE - 16 + bob(ph, amp)
    if NEW_LOOK:  # a contact shadow under each foot, fainter as the foot lifts
        jj = fk(p, S3_SCALE)
        for side in ("n", "f"):
            fx = x + (jj[f"ankle_{side}"][0] + jj[f"toe_{side}"][0]) / 2
            lift = FEET_Y - (pel_y + max(jj[f"ankle_{side}"][1], jj[f"toe_{side}"][1])) - 18
            contact(c, fx, FEET_Y + 4, 70, 12, 0.55 * clamp(1 - lift / 60, 0.2, 1))
    hero.draw(c, p, x, pel_y, S3_SCALE, light=(9, -4))
    # a foreground door frame slides past faster than the hall (parallax)
    c.save()
    c.identity_matrix()
    fgx = (1250 - camx) * 1.9 + W / 2 + sh[0]
    if -260 < fgx < W + 260:
        g = cairo.LinearGradient(fgx - 130, 0, fgx + 130, 0)
        g.add_color_stop_rgba(0, 0.02, 0.02, 0.03, 0)
        g.add_color_stop_rgba(0.25, 0.02, 0.02, 0.03, 1)
        g.add_color_stop_rgba(0.75, 0.02, 0.02, 0.03, 1)
        g.add_color_stop_rgba(1, 0.02, 0.02, 0.03, 0)
        c.set_source(g)
        c.rectangle(fgx - 130, 0, 260, H)
        c.fill()
    c.restore()
    frame = to_bgr(s)
    lm = LightMap((0.30, 0.31, 0.40))
    cam(lm.c, zz, camx, cy, 0, sh)
    lm.point(80, 1000, 900, (0.42, 0.5, 0.75), 1.0)
    lm.point(1680, 830, 300, (0.35, 0.4, 0.55), 0.5)
    lm.shape(
        lambda c: poly(
            c,
            [
                (DOOR_X0, FLOOR - 4),
                (DOOR_X1, FLOOR - 4),
                (DOOR_X1 + 160, 1760),
                (DOOR_X0 - 220, 1760),
            ],
        ),
        (1.0, 0.62, 0.32),
        0.55,
    )
    lm.point(2190, FLOOR, 520, (1.0, 0.62, 0.32), 1.25)
    lm.point(2190, FLOOR - 4, 120, (1.0, 0.7, 0.4), 1.5)
    lm.point(2190, 830, 60, (1.0, 0.7, 0.4), 1.6)
    for fx in (2140, 2222):
        lm.shadow(
            lambda c: poly(
                c,
                [
                    (fx, FLOOR - 6),
                    (fx + 44, FLOOR - 6),
                    (fx + 44 + (fx - 2190) * 0.6 + 60, 1800),
                    (fx + (fx - 2190) * 0.6 - 40, 1800),
                ],
            ),
            0.35,
        )
    frame = lm.apply(frame)
    if t >= 10.9:
        cap_y = SAFE_TOP + 40 if NEW_LOOK else 230
        put_text(frame, "she knocked again.", TYPE, WHITE_T, W / 2, cap_y, shown=typed(t, 10.9, 18))
    return frame, {"chroma": 3 if knock > 0 else 0}


# =====================================================================================
# Shot 4 — the hand and the chain, 12.0-15.0
# =====================================================================================

CHAIN_A = (232, 800)  # anchor on the frame
CHAIN_B = (560, 770)  # the knob in the track on the door
TOUCH = 13.2


def hand_geom(W_, ang, curls, s=1.0):
    """Back of a right hand. W_: wrist, ang: palm direction (radians, screen), curls: 4 values
    (index..pinky) 0 = straight, 1 = curled. Returns paths + fingertip of the index finger."""
    ux, uy = math.cos(ang), math.sin(ang)
    vx, vy = -uy, ux  # across the palm (towards the thumb side = +v)
    L = 150 * s
    knuck = []
    for k in range(4):
        off = (0.34 - k * 0.24) * 120 * s
        knuck.append((W_[0] + ux * L + vx * off, W_[1] + uy * L + vy * off))
    fingers = []
    lens = [(52, 34, 26), (56, 36, 28), (52, 34, 26), (42, 28, 22)]
    tip = None
    for k in range(4):
        a = ang + (0.12 - k * 0.09)
        pts = [knuck[k]]
        for seg_i, ln in enumerate(lens[k]):
            a += curls[k] * (0.55 + 0.2 * seg_i)
            last = pts[-1]
            pts.append((last[0] + math.cos(a) * ln * s, last[1] + math.sin(a) * ln * s))
        fingers.append(pts)
        if k == 0:
            tip = pts[-1]
    palm = [
        (W_[0] + vx * 52 * s, W_[1] + vy * 52 * s),
        (knuck[0][0] + vx * 20 * s, knuck[0][1] + vy * 20 * s),
        (knuck[3][0] - vx * 18 * s, knuck[3][1] - vy * 18 * s),
        (W_[0] - vx * 50 * s, W_[1] - vy * 50 * s),
    ]
    thumb = [(W_[0] + ux * 40 * s + vx * 50 * s, W_[1] + uy * 40 * s + vy * 50 * s)]
    ta = ang + 0.95
    for ln in (58, 42):
        ta -= 0.35
        last = thumb[-1]
        thumb.append((last[0] + math.cos(ta) * ln * s, last[1] + math.sin(ta) * ln * s))
    return palm, fingers, thumb, tip


def draw_hand(c, W_, ang, curls, light, s=1.0):
    palm, fingers, thumb, tip = hand_geom(W_, ang, curls, s)
    back = (W_[0] - math.cos(ang) * 700, W_[1] - math.sin(ang) * 700)
    part(
        c,
        lambda c: capsule(
            c, back, 92 * s, (W_[0] - math.cos(ang) * 20, W_[1] - math.sin(ang) * 20), 74 * s
        ),
        (0.30, 0.38, 0.43),
        light,
        5,
    )
    for k in (3, 2, 1):
        f = fingers[k]
        for a_, b_ in itertools.pairwise(f):
            part(c, lambda c: capsule(c, a_, 19 * s, b_, 17 * s), SKIN, light, 4.5, 0.6)

    def palm_path(c):
        c.new_sub_path()
        c.move_to(*palm[0])
        for q in palm[1:]:
            c.line_to(*q)
        c.close_path()

    part(c, palm_path, SKIN, light, 5, 0.6)
    for a_, b_ in itertools.pairwise(thumb):
        part(c, lambda c: capsule(c, a_, 22 * s, b_, 18 * s), SKIN, light, 4.5, 0.6)
    f = fingers[0]
    for a_, b_ in itertools.pairwise(f):
        part(c, lambda c: capsule(c, a_, 19 * s, b_, 16 * s), SKIN, light, 4.5, 0.6)
    for k in range(4):  # knuckle creases
        q = fingers[k][1]
        circle(c, q[0], q[1], 2.5)
        c.set_source_rgba(*INK, 0.5)
        c.fill()
    return tip


def chain_points(t, n=15):
    sway = decay_osc(t, TOUCH, 2.6, 2.2) * 18 + decay_osc(t, 13.6, 4.0, 3.0) * 4
    pts = []
    for k in range(n + 1):
        u = k / n
        x = lerp(CHAIN_A[0], CHAIN_B[0], u)
        y = lerp(CHAIN_A[1], CHAIN_B[1], u) + math.sin(u * math.pi) * (70 + sway * 0.6)
        x += math.sin(u * math.pi) * sway
        pts.append((x, y))
    return pts


def draw_chain(c, t):
    pts = chain_points(t)
    for k, (a_, b_) in enumerate(itertools.pairwise(pts)):
        mx, my = (a_[0] + b_[0]) / 2, (a_[1] + b_[1]) / 2
        ang = math.atan2(b_[1] - a_[1], b_[0] - a_[0])
        ellipse(c, mx, my, 16, 8 if k % 2 == 0 else 4, ang)
        c.set_source_rgb(*INK)
        c.set_line_width(9)
        c.stroke_preserve()
        c.set_source_rgb(0.66, 0.66, 0.7)
        c.set_line_width(5)
        c.stroke()


S4_TIP_OFFSET = None


def s4_hand_state(t):
    global S4_TIP_OFFSET
    final_ang = math.radians(-62)
    final_curls = (0.08, 0.75, 0.85, 0.95)
    if S4_TIP_OFFSET is None:
        _, _, _, tip = hand_geom((0, 0), final_ang, final_curls)
        S4_TIP_OFFSET = tip
    touch_pt = chain_points(TOUCH)[9]
    W_final = (touch_pt[0] - S4_TIP_OFFSET[0], touch_pt[1] - S4_TIP_OFFSET[1] + 6)
    start = (W_final[0] - 520, W_final[1] + 900)
    k = ease_out(clamp((t - 12.15) / 1.0))
    wx, wy = lerp(start[0], W_final[0], k), lerp(start[1], W_final[1], k)
    ang = lerp(math.radians(-48), final_ang, k)
    ci = lerp(0.85, final_curls[0], seg(t, 12.6, TOUCH))
    curls = [ci, *final_curls[1:]]
    if t > 13.6:  # frozen, trembling, then the fingers draw back
        tr = 2.6 * seg(t, 13.65, 13.9)
        wx += wobble(t * 9, 1.0) * tr
        wy += wobble(t * 9, 2.0) * tr
        back = seg(t, 14.2, 15.0)
        wx -= 70 * back
        wy += 50 * back
        curls[0] = lerp(curls[0], 0.55, back)
    return (wx, wy), ang, curls


def s4_frame(t):
    s, c = new_canvas()
    snap = 0.035 * ease_out(clamp((t - 13.6) / 0.12))
    z = 1.0 + 0.05 * smooth((t - 12.0) / 3.0) + snap
    sh = (wobble(t, 9.0, 0.7) * 3, wobble(t, 10.0, 0.7) * 3)
    cam(c, z, 470, 900, 0, sh)
    # wall, frame, door with grain
    c.set_source_rgb(0.36, 0.36, 0.42)
    c.rectangle(-200, -200, 400, 2400)
    c.fill()
    part(c, lambda c: c.rectangle(170, -200, 126, 2400), (0.33, 0.32, 0.36), (4, 0), 4)
    c.set_source_rgb(0.42, 0.35, 0.31)
    c.rectangle(304, -200, 1000, 2400)
    c.fill()
    for k in range(22):
        x0 = 320 + k * 40 + math.sin(k * 1.7) * 12
        pts = [(x0 + math.sin(y * 0.004 + k) * 10, y) for y in range(-200, 2300, 100)]
        line(c, pts, 2, (0.34, 0.28, 0.25), 0.55)
    line(c, [(830, 260), (830, 1700)], 6, (0.3, 0.25, 0.22))
    line(c, [(842, 260), (842, 1700)], 3, (0.5, 0.42, 0.37), 0.6)
    # hardware: peephole, chain track, deadbolt, handle
    part(c, lambda c: circle(c, 620, 380, 30), (0.64, 0.52, 0.32), (-3, -2), 4)
    c.set_source_rgb(1.0, 0.8, 0.5)
    circle(c, 620, 380, 12)
    c.fill()
    part(c, lambda c: rrect(c, 520, 744, 260, 52, 10), (0.66, 0.66, 0.69), (-3, -2), 4)
    c.set_source_rgb(0.15, 0.15, 0.17)
    rrect(c, 560, 762, 200, 14, 7)
    c.fill()
    part(c, lambda c: rrect(c, 206, 740, 54, 120, 10), (0.66, 0.66, 0.69), (-3, -2), 4)
    for yy in (760, 838):
        c.set_source_rgb(0.3, 0.3, 0.33)
        circle(c, 233, yy, 6)
        c.fill()
    draw_chain(c, t)
    part(c, lambda c: circle(c, CHAIN_B[0], CHAIN_B[1], 14), (0.72, 0.72, 0.75), (-3, -2), 4)
    part(c, lambda c: circle(c, 440, 1040, 58), (0.64, 0.52, 0.32), (-3, -2), 4)
    part(c, lambda c: rrect(c, 426, 990, 28, 100, 12), (0.7, 0.58, 0.36), (-3, -2), 4)
    part(c, lambda c: circle(c, 440, 1300, 48), (0.64, 0.52, 0.32), (-3, -2), 4)
    part(c, lambda c: rrect(c, 440, 1284, 230, 34, 14), (0.68, 0.55, 0.34), (-3, -2), 4)
    # the light leaking through the gap between door and frame
    c.set_source_rgb(1.0, 0.78, 0.45)
    c.rectangle(296, -200, 8, 2400)
    c.fill()
    wpos, ang, curls = s4_hand_state(t)
    draw_hand(c, wpos, ang, curls, (-7, -4))
    frame = to_bgr(s)
    lm = LightMap((0.20, 0.20, 0.27))
    cam(lm.c, z, 470, 900, 0, sh)
    lm.shape(lambda c: c.rectangle(290, -200, 20, 2400), (1.2, 0.85, 0.5), 1.6)
    for yy in (200, 700, 1200, 1700):
        lm.point(300, yy, 420, (1.0, 0.64, 0.34), 0.75)
    lm.point(620, 380, 170, (1.0, 0.7, 0.4), 0.9)
    frame = lm.apply(frame)
    if t >= 13.6:
        a = seg(t, 13.6, 13.75) * (1 - 0.35 * seg(t, 14.4, 15.0))
        j = (wobble(t * 3, 4.0) * 2, wobble(t * 3, 5.0) * 2)
        put_text(
            frame,
            "don't.",
            TYPE,
            GREY_T,
            120 + j[0],
            (1250 if NEW_LOOK else 1480) + j[1],
            anchor="left",
            alpha=a,
            blur=1.2,
        )
    return frame, {}


# =====================================================================================
# Shot 5 — behind them, Jess in the bedroom doorway, 15.0-19.5
# =====================================================================================

VP = (640, 860)
FAR = (520, 700, 760, 1060)  # x0, y0, x1, y1 of the far end of the corridor


def left_wall_y(x, frac):
    """y on the left wall at screen x, frac = 0 floor .. 1 ceiling (lines run to the VP)."""
    floor = FAR[3] + (FAR[0] - x) * (FAR[3] - VP[1]) / (VP[0] - FAR[0])
    ceil = FAR[1] - (FAR[0] - x) * (VP[1] - FAR[1]) / (VP[0] - FAR[0])
    return floor + (ceil - floor) * frac


def right_wall_y(x, frac):
    floor = FAR[3] + (x - FAR[2]) * (FAR[3] - VP[1]) / (FAR[2] - VP[0])
    ceil = FAR[1] - (x - FAR[2]) * (VP[1] - FAR[1]) / (FAR[2] - VP[0])
    return floor + (ceil - floor) * frac


def draw_corridor(c, t, gap_k):
    L, R_ = -400, 1500
    poly(
        c,
        [
            (L, left_wall_y(L, 1)),
            (FAR[0], FAR[1]),
            (FAR[2], FAR[1]),
            (R_, right_wall_y(R_, 1)),
            (R_, -900),
            (L, -900),
        ],
    )
    c.set_source_rgb(0.18, 0.18, 0.22)
    c.fill()
    poly(c, [(L, left_wall_y(L, 1)), (FAR[0], FAR[1]), (FAR[0], FAR[3]), (L, left_wall_y(L, 0))])
    c.set_source_rgb(0.40, 0.40, 0.46)
    c.fill()
    poly(
        c,
        [(R_, right_wall_y(R_, 1)), (FAR[2], FAR[1]), (FAR[2], FAR[3]), (R_, right_wall_y(R_, 0))],
    )
    c.set_source_rgb(0.35, 0.35, 0.41)
    c.fill()
    poly(
        c,
        [
            (L, left_wall_y(L, 0)),
            (FAR[0], FAR[3]),
            (FAR[2], FAR[3]),
            (R_, right_wall_y(R_, 0)),
            (R_, 2900),
            (L, 2900),
        ],
    )
    c.set_source_rgb(0.33, 0.28, 0.24)
    c.fill()
    for k in range(1, 12):  # floorboards run to the vanishing point
        xf = lerp(FAR[0], FAR[2], k / 12)
        xn = VP[0] + (xf - VP[0]) * (2900 - VP[1]) / (FAR[3] - VP[1])
        line(c, [(xf, FAR[3]), (xn, 2900)], 2, (0.18, 0.14, 0.12), 0.6)
    for frac, w, col in ((0.38, 7, (0.26, 0.26, 0.30)), (0.0, 12, (0.22, 0.22, 0.25))):
        line(c, [(L, left_wall_y(L, frac)), (FAR[0], left_wall_y(FAR[0], frac))], w, col)
        line(c, [(R_, right_wall_y(R_, frac)), (FAR[2], right_wall_y(FAR[2], frac))], w, col)
    c.set_source_rgb(0.045, 0.045, 0.06)  # the dark living room at the far end
    c.rectangle(FAR[0], FAR[1], FAR[2] - FAR[0], FAR[3] - FAR[1])
    c.fill()
    c.set_source_rgba(0.30, 0.36, 0.52, 0.5)
    c.rectangle(598, 790, 46, 62)
    c.fill()
    # the bedroom doorway in the left wall
    xa, xb = 110, 330
    top_a, top_b = left_wall_y(xa, 0.8), left_wall_y(xb, 0.8)
    bot_a, bot_b = left_wall_y(xa, 0.0), left_wall_y(xb, 0.0)
    poly(c, [(xa - 30, top_a - 34), (xb + 14, top_b - 18), (xb + 14, bot_b), (xa - 30, bot_a)])
    c.set_source_rgb(0.28, 0.28, 0.32)
    c.fill()
    poly(c, [(xa, top_a), (xb, top_b), (xb, bot_b), (xa, bot_a)])
    c.set_source_rgb(0.03, 0.03, 0.045)
    c.fill()
    # moonlight from the bedroom window far inside
    poly(
        c,
        [
            (xa + 40, top_a + 140),
            (xb - 70, top_b + 100),
            (xb - 70, top_b + 330),
            (xa + 40, top_a + 440),
        ],
    )
    c.set_source_rgba(0.35, 0.42, 0.6, 0.22)
    c.fill()
    # the door leaf, swung in: a sliver at the far jamb that widens as the door closes
    leaf = lerp(70, 205, gap_k)
    poly(
        c, [(xb - leaf * 0.35, top_b + 8), (xb, top_b), (xb, bot_b), (xb - leaf * 0.35, bot_b + 30)]
    )
    c.set_source_rgb(0.30, 0.26, 0.24)
    c.fill()
    return (xa, xb, top_a, top_b, bot_a, bot_b)


def draw_jess(c, t, x, y, R, dark):
    """Jess, front view, peeking: finger to her lips, eyes wide."""
    light = (-9, -3)
    look = 0.0
    if 17.5 < t < 18.3:
        look = 1.0 * seg(t, 17.5, 17.65) * (1 - seg(t, 18.1, 18.3))
    if t > 18.6:
        look = 1.0 * seg(t, 18.6, 18.8)
    hood = MUSTARD
    part(
        c, lambda c: ellipse(c, x + 0.1 * R, y + 2.2 * R, 1.55 * R, 1.25 * R), hood, light, 4, 0.55
    )
    part(c, lambda c: ellipse(c, x, y + 0.15 * R, 1.18 * R, 1.25 * R), JESS_HAIR, light, 4, 0.7)
    part(
        c,
        lambda c: capsule(c, (x, y + 0.9 * R), 0.32 * R, (x, y + 1.4 * R), 0.36 * R),
        SKIN,
        light,
        4,
        0.55,
    )
    part(c, lambda c: ellipse(c, x, y, 0.92 * R, 1.02 * R), SKIN, light, 4, 0.6)

    def fringe(c):
        c.new_sub_path()
        c.arc(x, y - 0.05 * R, 0.98 * R, math.pi * 1.0, math.pi * 2.0)
        c.line_to(x + 0.95 * R, y + 0.2 * R)
        c.line_to(x + 0.6 * R, y - 0.32 * R)
        c.line_to(x + 0.1 * R, y - 0.42 * R)
        c.line_to(x - 0.4 * R, y - 0.3 * R)
        c.line_to(x - 0.95 * R, y + 0.25 * R)
        c.close_path()

    part(c, fringe, JESS_HAIR, light, 4, 0.7)
    blink = 0.15 if 16.55 < t < 16.63 else 1.0
    for dx in (-0.34, 0.34):
        ex, ey = x + dx * R, y + 0.05 * R
        ellipse(c, ex, ey, 0.2 * R, 0.17 * R * blink)
        c.set_source_rgb(0.97, 0.97, 0.95)
        c.fill_preserve()
        c.set_source_rgb(*INK)
        c.set_line_width(3)
        c.stroke()
        ellipse(c, ex + look * 0.09 * R, ey, 0.07 * R, 0.08 * R * blink)
        c.fill()
        line(
            c,
            [
                (ex - 0.2 * R, ey - 0.3 * R + (0.06 * R if dx < 0 else -0.04 * R)),
                (ex + 0.18 * R, ey - 0.34 * R + (-0.04 * R if dx < 0 else 0.06 * R)),
            ],
            4,
            INK,
        )
    line(
        c,
        [(x - 0.02 * R, y + 0.25 * R), (x + 0.06 * R, y + 0.42 * R), (x - 0.04 * R, y + 0.44 * R)],
        3,
        INK,
        0.8,
    )
    # hand: a fist below the chin, the index finger over the lips
    part(
        c,
        lambda c: rrect(c, x - 0.3 * R, y + 0.82 * R, 0.6 * R, 0.5 * R, 0.2 * R),
        SKIN,
        light,
        4,
        0.6,
    )
    part(
        c,
        lambda c: capsule(c, (x, y + 0.86 * R), 0.11 * R, (x, y + 0.42 * R), 0.1 * R),
        SKIN,
        light,
        4,
        0.6,
    )
    line(c, [(x - 0.18 * R, y + 0.62 * R), (x - 0.11 * R, y + 0.62 * R)], 3, INK)
    line(c, [(x + 0.11 * R, y + 0.62 * R), (x + 0.18 * R, y + 0.62 * R)], 3, INK)
    if dark > 0:  # withdrawing into the dark
        c.save()
        ellipse(c, x, y + 0.6 * R, 1.8 * R, 2.4 * R)
        c.clip()
        c.set_source_rgba(0.02, 0.02, 0.03, dark)
        c.paint()
        c.restore()
        if dark > 0.5:  # the whites of her eyes stay a moment longer
            for dx in (-0.34, 0.34):
                ex, ey = x + dx * R, y + 0.05 * R
                ellipse(c, ex, ey, 0.17 * R, 0.13 * R)
                c.set_source_rgba(0.75, 0.75, 0.72, (1 - dark) * 1.6)
                c.fill()


def draw_back_head(c, t, x, y, R):
    """The hero's head in the foreground, turning from facing us to facing Jess."""
    yaw = math.radians(lerp(25, 180, back_out(clamp((t - 15.28) / 0.45), 1.2)))
    light = (10, -8)
    part(
        c,
        lambda c: ellipse(c, x + 40, y + R * 1.6, R * 1.45, R * 0.8),
        (0.30, 0.38, 0.43),
        light,
        5,
    )
    part(
        c,
        lambda c: capsule(c, (x, y + 0.6 * R), 0.3 * R, (x, y + 1.0 * R), 0.33 * R),
        SKIN,
        light,
        5,
        0.5,
    )
    part(
        c,
        lambda c: ellipse(c, x + 10, y + R * 1.12, R * 0.78, R * 0.34, -0.08),
        (0.26, 0.33, 0.38),
        light,
        5,
    )
    part(c, lambda c: circle(c, x, y, R), (0.13, 0.11, 0.11), light, 5, 0.7)
    fw = math.cos(yaw)
    fx = x - math.sin(yaw) * R * 0.5
    if fw > -0.15:  # the face, narrowing as the head turns away
        k = clamp((fw + 0.15) / 1.15)

        def face(c):
            ellipse(c, fx, y + 0.18 * R, R * 0.78 * k + 1, R * 0.8)

        c.save()
        circle(c, x, y, R - 2)
        c.clip()
        part(c, face, SKIN, light, 0, 0.6)
        if k > 0.25:
            for dx in (-0.3, 0.3):
                ex = fx + dx * R * k
                ellipse(c, ex, y + 0.12 * R, 0.13 * R * k, 0.15 * R)
                c.set_source_rgb(0.97, 0.97, 0.95)
                c.fill_preserve()
                c.set_source_rgb(*INK)
                c.set_line_width(4)
                c.stroke()
                ellipse(c, ex - 0.06 * R * k, y + 0.12 * R, 0.05 * R * k, 0.055 * R)
                c.fill()
            ellipse(c, fx, y + 0.55 * R, 0.07 * R * k, 0.1 * R)
            c.set_source_rgb(0.12, 0.05, 0.06)
            c.fill()
        c.restore()
        # fringe over the forehead
        c.save()
        circle(c, x, y, R)
        c.clip()
        ellipse(c, fx, y - 0.62 * R, R * 0.9 * k + 1, 0.5 * R)
        c.set_source_rgb(0.13, 0.11, 0.11)
        c.fill()
        c.restore()
    ear_x = (
        x
        + math.cos(yaw) * R * 0.0
        + (R * 0.95 if math.sin(yaw) > 0 else -R * 0.95) * abs(math.sin(yaw))
    )
    if abs(math.sin(yaw)) > 0.15:
        part(c, lambda c: ellipse(c, ear_x, y + 0.08 * R, 0.13 * R, 0.2 * R), SKIN, light, 4, 0.6)


def s5_frame(t):
    s, c = new_canvas()
    k = smooth((t - 15.0) / 4.5)
    z = lerp(1.0, 1.3, k)
    cx, cy = lerp(560, 330, k), lerp(960, 900, k)
    sh = (wobble(t, 11.0, 0.6) * 4, wobble(t, 12.0, 0.6) * 4)
    c.save()
    cam(c, z, cx, cy, 0, sh)
    withdraw = seg(t, 18.85, 19.45)
    geo = draw_corridor(c, t, withdraw)
    jx = lerp(205, 190, withdraw)
    jy = left_wall_y(205, 0.62)
    draw_jess(c, t, jx, jy, 64 * (1 - 0.08 * withdraw), withdraw * 0.92)
    # the doorframe's near edge stays in front of her
    xa, _xb, top_a, _top_b, bot_a, _bot_b = geo
    poly(c, [(xa - 26, top_a - 30), (xa + 8, top_a - 26), (xa + 8, bot_a), (xa - 26, bot_a)])
    c.set_source_rgb(0.28, 0.28, 0.32)
    c.fill()
    c.restore()
    # the hero in the foreground barely moves (it is close to the lens)
    c.save()
    c.translate(sh[0] * 1.6, sh[1] * 1.6)
    draw_back_head(c, t, 900, 1500, 230)
    c.restore()
    frame = to_bgr(s)
    lm = LightMap((0.15, 0.16, 0.22))
    lm.c.save()
    cam(lm.c, z, cx, cy, 0, sh)
    lm.point(205, jy, 260, (0.55, 0.65, 0.95), 1.5 * (1 - withdraw * 0.85))
    lm.point(150, jy + 240, 260, (0.4, 0.42, 0.55), 0.5)
    lm.point(640, 2100, 1300, (0.9, 0.6, 0.35), 0.55)
    lm.c.restore()
    lm.point(1080, 1500, 700, (1.0, 0.65, 0.38), 0.9)
    frame = lm.apply(frame)
    if t >= 15.7:
        a = seg(t, 15.7, 15.85)
        put_text(
            frame,
            "\u201cit's me.",
            WHISPER,
            (205, 208, 220),
            W / 2,
            SAFE_TOP + 40 if NEW_LOOK else 230,
            alpha=a,
            shown=typed(t, 15.7, 15),
            blur=0.8,
        )
    if t >= 16.8:
        a = seg(t, 16.8, 16.95)
        put_text(
            frame,
            "i've been home all night.\u201d",
            WHISPER,
            (205, 208, 220),
            W / 2,
            SAFE_TOP + 120 if NEW_LOOK else 310,
            alpha=a,
            shown=typed(t, 16.8, 17),
            blur=0.8,
        )
    return frame, {}


# =====================================================================================
# Shot 6 — the peephole, 19.5-24.5
# =====================================================================================

PH_C = (540, 930)
PH_R = 500
_maps = {}


def peephole_maps():
    if not _maps:
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        dx, dy = xx - PH_C[0], yy - PH_C[1]
        r = np.sqrt(dx * dx + dy * dy) / PH_R
        k = 0.68 + 0.32 * np.minimum(r, 1.2) ** 2  # the centre is magnified, the rim squeezed
        _maps["x"] = (PH_C[0] + dx * k).astype(np.float32)
        _maps["y"] = (PH_C[1] + dy * k).astype(np.float32)
        edge = np.clip((1.0 - r) / 0.06, 0, 1)
        dim = np.clip(1.0 - 0.55 * r**3, 0.25, 1.0)
        m = (edge * dim * 255).astype(np.uint8)
        _maps["mask"] = cv2.merge([m, m, m])
    return _maps


def draw_outside(c, t, flick):
    # the building corridor outside: sick yellow light, the opposite door
    c.set_source_rgb(0.50, 0.46, 0.30)
    c.paint()
    c.set_source_rgb(0.30, 0.18, 0.16)
    c.rectangle(0, 1380, W, 600)
    c.fill()
    line(c, [(0, 1380), (W, 1380)], 6, (0.2, 0.12, 0.1))
    part(c, lambda c: c.rectangle(20, 470, 300, 910), (0.40, 0.33, 0.25), (4, -3), 4)
    part(c, lambda c: circle(c, 290, 930, 15), (0.7, 0.6, 0.3), (2, -2), 3)
    part(c, lambda c: rrect(c, 120, 560, 90, 50, 6), (0.75, 0.72, 0.6), (2, -2), 3)
    part(c, lambda c: ellipse(c, 850, 300, 110, 32), (1.0, 0.97, 0.8), (0, 0), 4)
    for k in range(3):
        line(c, [(760 + k * 120, 1380), (760 + k * 120 + 40, 1700)], 3, (0.24, 0.14, 0.12), 0.6)


def draw_figure(c, t, down):
    """Something wearing Jess's hoodie: too tall, too still. Its head is above the view."""
    sway = math.sin(t * 0.7) * 0.012
    c.save()
    c.translate(540, 0)
    c.rotate(sway)
    light = (0, -8)
    grey = (0.62, 0.62, 0.6)
    jeans = (0.22, 0.24, 0.32)
    for sx in (-1, 1):  # legs
        part(
            c, lambda c: capsule(c, (sx * 70, 1060), 62, (sx * 84, 1500), 50), jeans, light, 5, 0.6
        )
    for sx in (-1, 1):  # arms hang far too low; long grey fingers
        part(
            c,
            lambda c: capsule(c, (sx * 150, 560), 40, (sx * 178, 1230), 33),
            MUSTARD,
            light,
            5,
            0.6,
        )
        for f in range(4):
            fx = sx * (158 + f * 12)
            part(
                c,
                lambda c: capsule(c, (fx, 1225), 8, (fx + sx * 4, 1420 + f * 10), 6),
                grey,
                light,
                3,
                0.65,
            )
    part(c, lambda c: rrect(c, -160, 480, 320, 640, 100), MUSTARD, light, 5, 0.6)
    part(c, lambda c: rrect(c, -100, 900, 200, 110, 40), darker_c(MUSTARD, 0.85), light, 4, 0.7)
    # the bottom of the hood, and a neck going up out of view (until the head comes down)
    part(c, lambda c: rrect(c, -105, 300, 210, 250, 90), MUSTARD, light, 5, 0.6)
    c.set_source_rgb(0.06, 0.05, 0.03)
    ellipse(c, 0, 400, 62, 120)
    c.fill()
    if down < 0.35:
        part(c, lambda c: capsule(c, (0, 150), 28, (0, 500), 33), (0.55, 0.55, 0.52), light, 4, 0.6)
    for sx in (-1, 1):
        line(c, [(sx * 36, 520), (sx * 42 + math.sin(t * 0.7 + sx) * 4, 700)], 6, (0.92, 0.92, 0.9))
    c.restore()


def darker_c(rgb, k):
    return tuple(v * k for v in rgb)


def draw_face(c, x, y, sc, rot):
    """Jess's face, worn wrong: the same hair and eyes, a smile far too wide."""
    c.save()
    c.translate(x, y)
    c.rotate(rot)
    c.scale(sc, sc)
    part(c, lambda c: ellipse(c, 0, 0, 230, 270), MUSTARD, (0, -8), 6, 0.55)
    c.set_source_rgb(0.06, 0.05, 0.03)
    ellipse(c, 0, 20, 180, 220)
    c.fill()
    part(c, lambda c: ellipse(c, 0, 10, 165, 205), JESS_HAIR, (0, -8), 4, 0.7)
    part(c, lambda c: ellipse(c, 0, 40, 128, 160), (0.78, 0.80, 0.74), (0, -10), 4, 0.72)

    def fringe(c):
        c.new_sub_path()
        c.arc(0, 0, 150, math.pi, 2 * math.pi)
        c.line_to(140, 20)
        c.line_to(80, -60)
        c.line_to(10, -80)
        c.line_to(-70, -60)
        c.line_to(-140, 30)
        c.close_path()

    part(c, fringe, JESS_HAIR, (0, -8), 4, 0.7)
    for dx in (-50, 50):
        ellipse(c, dx, 34, 40, 20)  # dark rings under the eyes
        c.set_source_rgba(0.35, 0.3, 0.32, 0.6)
        c.fill()
        ellipse(c, dx, 18, 38, 30)
        c.set_source_rgb(0.96, 0.96, 0.93)
        c.fill_preserve()
        c.set_source_rgb(*INK)
        c.set_line_width(4)
        c.stroke()
        circle(c, dx, 18, 4.5)
        c.fill()
        line(c, [(dx - 30, -36), (dx + 28, -40)], 4, INK)
    # a smile far too wide: past the cheeks, full of small teeth
    c.new_path()
    c.move_to(-160, 58)
    c.curve_to(-70, 118, 70, 118, 160, 58)
    c.curve_to(80, 190, -80, 190, -160, 58)
    c.close_path()
    c.set_source_rgb(0.10, 0.02, 0.03)
    c.fill_preserve()
    c.set_source_rgb(*INK)
    c.set_line_width(4)
    c.stroke()
    for k in range(-9, 10):
        u = (k + 9.5) / 19
        tx = lerp(-150, 150, u)
        ty = 58 + (1 - (tx / 160) ** 2) * 46
        poly(c, [(tx - 7, ty), (tx + 7, ty), (tx, ty + 15)])
        c.set_source_rgb(0.9, 0.88, 0.8)
        c.fill()
    c.restore()


def draw_eye(c, t):
    c.set_source_rgb(0.86, 0.82, 0.76)
    c.paint()
    rng = np.random.default_rng(4)
    for _ in range(26):  # veins
        a = rng.uniform(0, 2 * math.pi)
        r0, r1 = 560, rng.uniform(300, 420)
        pts = []
        for u in np.linspace(0, 1, 6):
            rr = lerp(r0, r1, u)
            aa = a + math.sin(u * 5 + a) * 0.06
            pts.append((PH_C[0] + math.cos(aa) * rr, PH_C[1] + math.sin(aa) * rr))
        line(c, pts, rng.uniform(2, 5), (0.7, 0.18, 0.16), 0.8)
    jit = (wobble(t * 6, 1.0) * 10, wobble(t * 6, 2.0) * 10)
    ix, iy = PH_C[0] + jit[0], PH_C[1] + jit[1]
    g = cairo.RadialGradient(ix, iy, 60, ix, iy, 300)
    g.add_color_stop_rgb(0, 0.30, 0.26, 0.18)
    g.add_color_stop_rgb(0.7, 0.20, 0.17, 0.12)
    g.add_color_stop_rgb(1, 0.06, 0.05, 0.04)
    c.set_source(g)
    circle(c, ix, iy, 300)
    c.fill()
    for k in range(40):
        a = k * math.pi / 20
        line(
            c,
            [
                (ix + math.cos(a) * 110, iy + math.sin(a) * 110),
                (ix + math.cos(a) * 280, iy + math.sin(a) * 280),
            ],
            3,
            (0.12, 0.1, 0.07),
            0.6,
        )
    pupil = lerp(170, 95, seg(t, 23.4, 23.8))
    c.set_source_rgb(0.01, 0.01, 0.01)
    circle(c, ix, iy, pupil)
    c.fill()
    c.set_source_rgba(1, 1, 1, 0.85)
    ellipse(c, ix - 70, iy - 90, 34, 22, -0.5)
    c.fill()


def s6_frame(t):
    s, c = new_canvas()
    bangs = [23.6 + k * 0.1 for k in range(8)]
    bx, by = knock_shake(t, bangs, 28)
    flick = 1.0
    for a, b in ((20.3, 20.42), (20.5, 20.56), (22.05, 22.16)):
        if a <= t < b:
            flick = 0.35
    if t >= 23.6:
        flick = 0.55 + 0.45 * abs(math.sin(t * 40))
    eye_shot = t >= 23.33
    if not eye_shot:
        draw_outside(c, t, flick)
        # the head comes down into view, sideways, then lunges at the peephole
        down = smooth((t - 21.4) / 1.6) if t < 23.0 else 1.0
        draw_figure(c, t, down)
        lunge = ease_in(clamp((t - 23.0) / 0.33))
        if down > 0:
            fy = lerp(-60, 800, down)
            fy = lerp(fy, PH_C[1], lunge)
            draw_face(
                c, 540 + 30 * math.sin(t * 0.8), fy, lerp(0.85, 4.5, lunge), lerp(1.75, 1.45, down)
            )
    else:
        draw_eye(c, t)
    img = to_bgr(s)
    if not eye_shot:
        lm = LightMap((0.32, 0.30, 0.24))
        lm.point(850, 300, 1300, (1.1, 1.0, 0.7), 1.15 * flick)
        img = lm.apply(img, blur=6)
    else:
        img = cv2.convertScaleAbs(img, alpha=0.9 * flick)
    m = peephole_maps()
    img = cv2.remap(img, m["x"], m["y"], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    img = cv2.multiply(img, m["mask"], scale=1 / 255.0)
    if bx or by:
        mat = np.float32([[1, 0, bx], [0, 1, by]])
        img = cv2.warpAffine(img, mat, (W, H))
    fx = {}
    if 23.33 <= t < 23.47:
        fx["flash"] = 0.8 * (1 - (t - 23.33) / 0.14)
    if 23.3 <= t < 23.6 or (t >= 23.6 and int(t * 30) % 3 == 0):
        fx["glitch"] = 1.0
        fx["chroma"] = 10
    elif t > 21.5:
        fx["chroma"] = 3
    return img, fx


# =====================================================================================
# Shot 7 — black; the phone wakes up, 24.5-29.0
# =====================================================================================


def s7_frame(t):
    s, c = new_canvas()
    c.set_source_rgb(0, 0, 0)
    c.paint()
    dim_at = 26.2 if NEW_LOOK else 27.0
    on = seg(t, 25.3, 25.42) * (1 - 0.6 * seg(t, dim_at, dim_at + 0.4))
    x0, y0, x1, y1 = 300, 360, 780, 1300
    if on > 0:
        # the hand holding it in the dark: sleeve and palm behind, fingertips at the far edge
        part(
            c,
            lambda c: capsule(c, (660, 2100), 130, (610, 1460), 100),
            (0.30, 0.38, 0.43),
            (0, -8),
            5,
        )
        part(c, lambda c: ellipse(c, 600, 1320, 160, 90), SKIN, (0, -8), 5, 0.6)
        for k in range(3):
            fy = 1090 + k * 70
            part(
                c, lambda c: capsule(c, (760, fy + 8), 27, (806, fy - 4), 24), SKIN, (0, -8), 5, 0.6
            )
        part(
            c,
            lambda c: rrect(c, x0 - 16, y0 - 16, x1 - x0 + 32, y1 - y0 + 32, 70),
            (0.12, 0.12, 0.14),
            (0, 0),
            3,
        )
        g = cairo.LinearGradient(0, y0, 0, y1)
        g.add_color_stop_rgb(0, 0.10 * on, 0.13 * on, 0.25 * on)
        g.add_color_stop_rgb(1, 0.03 * on, 0.03 * on, 0.08 * on)
        c.set_source(g)
        rrect(c, x0, y0, x1 - x0, y1 - y0, 56)
        c.fill()
        slide = ease_out(clamp((t - 25.45) / 0.3))
        if t >= 25.45:
            ny = lerp(640, 760, slide)
            c.set_source_rgba(0.24, 0.24, 0.27, 0.95 * on * slide)
            rrect(c, x0 + 26, ny, x1 - x0 - 52, 150, 30)
            c.fill()
            c.set_source_rgba(0.25, 0.75, 0.38, on * slide)
            rrect(c, x0 + 50, ny + 26, 54, 54, 14)
            c.fill()
        if NEW_LOOK:
            thumb(c, (334, 1345), (312, 1262), (0, -8), 34, 27)
        else:
            part(c, lambda c: capsule(c, (330, 1335), 34, (310, 1250), 28), SKIN, (0, -8), 5, 0.6)
    frame = to_bgr(s)
    lm = LightMap((0.05, 0.05, 0.07))
    if on > 0:
        lm.point(540, 830, 800, (0.5, 0.6, 1.0), 0.7 * on)
        lm.shape(lambda c: rrect(c, x0, y0, x1 - x0, y1 - y0, 56), (1, 1, 1), 1.6 * on)
    frame = lm.apply(frame)
    if on > 0:
        a = clamp(on)
        put_text(
            frame, "2:16", CLOCK, (int(235 * a), int(238 * a), int(245 * a)), 540, 430, shadow=False
        )
        put_text(
            frame,
            "Tuesday, December 29",
            SANS_S,
            (int(200 * a), int(205 * a), int(215 * a)),
            540,
            650,
            shadow=False,
        )
        if t >= 25.45:
            sl = ease_out(clamp((t - 25.45) / 0.3))
            ny = lerp(640, 760, sl)
            put_text(
                frame,
                "Jess",
                SANS_B,
                (240, 240, 245),
                x0 + 124,
                ny + 24,
                anchor="left",
                alpha=sl * a,
                shadow=False,
            )
            put_text(
                frame,
                "now",
                SANS_S,
                (150, 150, 160),
                x1 - 50,
                ny + 28,
                anchor="right",
                alpha=sl * a,
                shadow=False,
            )
            put_text(
                frame,
                "why are you whispering?",
                SANS_XS if NEW_LOOK else SANS_S,
                (230, 230, 236),
                x0 + 124,
                ny + 80,
                anchor="left",
                alpha=sl * a,
                shadow=False,
            )
    if NEW_LOOK:  # over the dimmed screen, clear of the Shorts UI, and long enough to read
        put_text(frame, "one of them", TYPE, WHITE_T, W / 2, 1010, shown=typed(t, 26.2, 14))
        put_text(frame, "is lying.", TYPE, RED_T, W / 2, 1105, shown=typed(t, 27.0, 14))
        return frame, {"fade": 1 - seg(t, 28.4, 29.0)}
    if t >= 27.0:
        put_text(frame, "one of them", TYPE, WHITE_T, W / 2, 1440, shown=typed(t, 27.0, 14))
        put_text(frame, "is lying.", TYPE, RED_T, W / 2, 1540, shown=typed(t, 27.8, 14))
    return frame, {"fade": 1 - seg(t, 28.2, 29.0)}


# =====================================================================================

SHOTS = [
    ("s1", 0.0, 4.0, s1_frame),
    ("s2", 4.0, 7.5, s2_frame),
    ("s3", 7.5, 12.0, s3_frame),
    ("s4", 12.0, 15.0, s4_frame),
    ("s5", 15.0, 19.5, s5_frame),
    ("s6", 19.5, 24.5, s6_frame),
    ("s7", 24.5, 29.0, s7_frame),
]
POST = None


def frame_at(i):
    global POST
    if POST is None:
        POST = Post()
    t = i / FPS
    begin_frame(t, NEW_LOOK)
    for _name, a, b, fn in SHOTS:
        if a <= t < b:
            img, fx = fn(t)
            return POST(img, i, **fx)
    raise ValueError(t)


def render_shot(name):
    for n, a, b, _fn in SHOTS:
        if n == name:
            path = OUT / f"{name}.mp4"
            i0, i1 = round(a * FPS), round(b * FPS)
            encode(path, (cv2.cvtColor(frame_at(i), cv2.COLOR_BGR2RGB) for i in range(i0, i1)))
            return str(path)
    raise ValueError(name)


def stills(times, scale=0.5):
    for t in times:
        img = frame_at(round(t * FPS))
        cv2.imwrite(
            str(OUT / f"still_{t:05.2f}.jpg"),
            cv2.resize(img, None, fx=scale, fy=scale),
            [cv2.IMWRITE_JPEG_QUALITY, 90],
        )


def join(final):
    """Concatenate the shot files (no re-encode), then add the soundtrack (video copied)."""
    listing = OUT / "list.txt"
    listing.write_text("".join(f"file '{(OUT / s[0]).as_posix()}.mp4'\n" for s in SHOTS))
    video = OUT / "video.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(listing),
            "-c",
            "copy",
            str(video),
        ],
        check=True,
    )
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            str(video),
            "-i",
            str(OUT / "audio.wav"),
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "256k",
            "-shortest",
            "-movflags",
            "+faststart",
            str(final),
        ],
        check=True,
    )


USAGE = """usage:
  python film.py stills 1.5 10.2 ...   key frames -> out/still_*.jpg
  python film.py shots [s1 s3 ...]     render shots (all by default) -> out/s*.mp4
  python film.py join                  shots + out/audio.wav -> out/dont-open-it.mp4"""

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "stills":
        stills([float(x) for x in sys.argv[2:]])
    elif cmd == "shots":
        names = sys.argv[2:] or [s[0] for s in SHOTS]
        with Pool(2) as pool:
            print(pool.map(render_shot, names))
    elif cmd == "join":
        join(OUT / "dont-open-it.mp4")
    else:
        print(USAGE)
