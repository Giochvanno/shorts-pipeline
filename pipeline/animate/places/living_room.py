"""The living room at night: a couch facing the camera, a window with the moon, a clock, and
a doorway to the hall with the front door far off, light showing under it."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar

from pipeline.animate.canvas import INK, RGB, SHORTS, Ctx
from pipeline.animate.ink import Ink, contact, vgrad
from pipeline.animate.light import LightMap
from pipeline.animate.places.base import Control, Place, Spot, State, path
from pipeline.animate.shapes import circle, ellipse, poly, rrect

H = SHORTS.height
TABLE_Y = 1196


@dataclass(frozen=True)
class LivingRoom(Place):
    name: ClassVar[str] = "living_room"
    stand: ClassVar[float] = 1430.0
    about: ClassVar[str] = (
        "a living room at night: a couch, a window with the moon, a wall clock, and a doorway"
        " to the hall with the front door far off"
    )
    spots: ClassVar[Mapping[str, Spot]] = {
        "couch": Spot(330, 1162, "sit", "on the couch", facing=1),
        "center": Spot(560, 1430, note="the middle of the room"),
        "table": Spot(650, TABLE_Y - 8, "thing", "the coffee table, where a phone can lie"),
        "window": Spot(205, 690, "thing", "the window with the moon and a bare branch"),
        "clock": Spot(740, 640, "thing", "the wall clock"),
        "doorway": Spot(1020, 1190, "thing", "the doorway to the hall, the front door far off"),
    }
    states: ClassVar[Mapping[str, Control]] = {
        "hall_light": Control("light under the far front door: 0 none, 1 on", default=1.0),
    }

    wall: RGB = (0.44, 0.45, 0.53)
    stripes: bool = True
    couch: RGB = (0.46, 0.27, 0.30)
    moon: bool = True
    clock_time: tuple[int, int] = (2, 14)
    plant: bool = True

    def draw(self, c: Ctx, ink: Ink, t: float, state: State) -> None:
        w = self.width
        vgrad(c, 0, 0, w, 340, (0.10, 0.10, 0.13), (0.17, 0.17, 0.21))
        c.set_source_rgb(*self.wall)
        c.rectangle(0, 330, w, 1030)
        c.fill()
        if self.stripes:
            for x in range(-10, int(w), 64):
                c.set_source_rgba(*(v * 0.7 for v in self.wall), 0.22)
                c.rectangle(x, 330, 18, 1030)
                c.fill()
        c.set_source_rgb(0.26, 0.26, 0.31)
        c.rectangle(0, 322, w, 16)
        c.fill()
        c.rectangle(0, 1318, w, 36)
        c.fill()
        vgrad(c, 0, 1352, w, H - 1352, (0.30, 0.25, 0.22), (0.40, 0.33, 0.28))
        y, gap = 1352.0, 18.0
        while y < H:  # planks receding
            ink.line(c, [(0, y), (w, y)], 2, (0.18, 0.14, 0.12), 0.6)
            y += gap
            gap *= 1.32
        contact(c, 387, 1360, 250, 18, 0.6)
        contact(c, 765, 1344, 170, 12, 0.5)
        if self.plant:
            contact(c, 90, 1347, 62, 9, 0.55)
        self._window(c, ink, t)
        self._wall_things(c, ink, t)
        self._doorway(c, self.level(state, "hall_light"))
        if self.plant:
            self._plant(c, ink)
        self._couch_and_table(c, ink)

    def _window(self, c: Ctx, ink: Ink, t: float) -> None:
        c.set_source_rgb(0.22, 0.22, 0.26)
        rrect(c, 70, 488, 270, 400, 6)
        c.fill()
        sky = ((0.42, 0.52, 0.74), (0.62, 0.70, 0.86)) if self.moon else ((0.16, 0.18, 0.26),) * 2
        vgrad(c, 88, 506, 234, 364, *sky)
        if self.moon:
            c.set_source_rgb(0.95, 0.96, 0.9)
            circle(c, 268, 580, 34)
            c.fill()
            c.set_source_rgb(*sky[0])
            circle(c, 254, 570, 30)
            c.fill()
        branch = (0.12, 0.12, 0.15)
        ink.line(c, [(88, 760), (170, 720), (230, 650), (300, 610)], 7, branch)
        ink.line(c, [(170, 720), (205, 760), (240, 770)], 4, branch)
        ink.line(c, [(230, 650), (250, 690)], 3, branch)
        c.set_source_rgb(0.22, 0.22, 0.26)
        c.rectangle(201, 506, 8, 364)
        c.rectangle(88, 684, 234, 8)
        c.fill()
        for x0, x1 in ((40, 108), (302, 370)):  # curtains with folds, swaying a little
            sway = math.sin(t * 0.9 + x0) * 4
            poly(c, [(x0, 470), (x1, 470), (x1 + sway, 930), (x0 + sway * 0.5, 930)])
            c.set_source_rgb(0.36, 0.22, 0.26)
            c.fill()
            for k in range(3):
                fx = x0 + (x1 - x0) * (k + 1) / 4
                ink.line(c, [(fx, 475), (fx + sway * 0.7, 925)], 4, (0.22, 0.12, 0.15), 0.7)
        ink.line(c, [(30, 470), (380, 470)], 8, (0.16, 0.16, 0.18))

    def _wall_things(self, c: Ctx, ink: Ink, t: float) -> None:
        c.set_source_rgb(0.16, 0.14, 0.13)  # a picture of hills
        rrect(c, 418, 520, 170, 210, 4)
        c.fill()
        vgrad(c, 432, 534, 142, 182, (0.46, 0.50, 0.56), (0.36, 0.40, 0.38))
        poly(c, [(432, 690), (480, 630), (520, 660), (574, 600), (574, 716), (432, 716)])
        c.set_source_rgb(0.26, 0.30, 0.28)
        c.fill()
        cx, cy, r = 740, 640, 62  # the clock, its second hand ticking
        ink.part(c, lambda k: circle(k, cx, cy, r), (0.86, 0.85, 0.80), (0, 0), 4, 0.8)
        for n in range(12):
            a = n * math.pi / 6
            sa, ca = math.sin(a), math.cos(a)
            tick = [
                (cx + sa * r * 0.78, cy - ca * r * 0.78),
                (cx + sa * r * 0.9, cy - ca * r * 0.9),
            ]
            ink.line(c, tick, 3, INK)
        hours, minutes = self.clock_time
        for ang, ln, wd in (
            (math.radians((hours % 12 + minutes / 60) * 30), 0.48, 6),
            (math.radians(minutes * 6), 0.72, 4),
        ):
            tip = (cx + math.sin(ang) * r * ln, cy - math.cos(ang) * r * ln)
            ink.line(c, [(cx, cy), tip], wd, INK)
        sec = math.radians(6 * (31 + int(t)))
        tip = (cx + math.sin(sec) * r * 0.8, cy - math.cos(sec) * r * 0.8)
        ink.line(c, [(cx, cy), tip], 2, (0.7, 0.15, 0.15))

    def _doorway(self, c: Ctx, hall_light: float) -> None:
        c.set_source_rgb(0.24, 0.24, 0.28)
        c.rectangle(930, 520, 160, 840)
        c.fill()
        c.set_source_rgb(0.035, 0.035, 0.05)
        c.rectangle(950, 540, 140, 812)
        c.fill()
        c.set_source_rgb(0.10, 0.09, 0.10)
        c.rectangle(985, 860, 70, 330)
        c.fill()
        if hall_light > 0:
            c.set_source_rgba(1.0, 0.72, 0.38, min(1.0, hall_light))
            c.rectangle(985, 1188, 70, 5)
            c.fill()

    def _plant(self, c: Ctx, ink: Ink) -> None:
        leaves = ((0, 150, -0.35), (20, 190, 0.05), (40, 140, 0.4), (10, 120, -0.6))
        for k, (dx, h, rot) in enumerate(leaves):
            leaf = (75 + dx + math.sin(rot) * h * 0.5, 1230 - h * 0.5, 26, h * 0.5, rot)
            ink.part(c, path(ellipse, *leaf), (0.22 + k * 0.02, 0.34, 0.26), (4, -3), 2.5)
        pot = [(40, 1240), (140, 1240), (128, 1345), (52, 1345)]
        ink.part(c, lambda q: poly(q, pot), (0.42, 0.28, 0.22), (4, -3), 3)

    def _couch_and_table(self, c: Ctx, ink: Ink) -> None:
        body = self.couch
        dark = (body[0] * 0.78, body[1] * 0.74, body[2] * 0.77)
        seat = (body[0] * 1.09, body[1] * 1.11, body[2] * 1.1)
        ink.part(c, lambda q: rrect(q, 160, 930, 110, 330, 42), body, (6, -4), 4)
        ink.part(c, lambda q: ellipse(q, 268, 1100, 48, 70, -0.25), (0.62, 0.56, 0.40), (6, -4), 4)
        ink.part(c, lambda q: rrect(q, 182, 1226, 410, 96, 20), dark, (6, -4), 4)
        ink.part(c, lambda q: rrect(q, 196, 1154, 390, 94, 30), seat, (6, -4), 4)
        for lx in (210, 560):
            c.set_source_rgb(0.12, 0.09, 0.08)
            c.rectangle(lx, 1320, 16, 40)
            c.fill()
        ink.part(c, lambda q: rrect(q, 612, TABLE_Y, 300, 22, 6), (0.34, 0.24, 0.18), (4, -3), 4)
        for lx in (632, 880):
            c.set_source_rgb(0.20, 0.14, 0.11)
            c.rectangle(lx, TABLE_Y + 20, 14, 1340 - TABLE_Y - 20)
            c.fill()
        mug = (0.80, 0.78, 0.74)
        ink.part(c, lambda q: rrect(q, 830, TABLE_Y - 58, 50, 58, 8), mug, (4, -3), 4)
        ink.line(c, [(880, TABLE_Y - 44), (896, TABLE_Y - 36), (880, TABLE_Y - 22)], 6, INK)
        remote = (0.16, 0.16, 0.18)
        ink.part(c, lambda q: rrect(q, 730, TABLE_Y - 12, 70, 12, 4), remote, (2, -2), 3)

    def ambient(self, state: State) -> RGB:
        return (0.22, 0.24, 0.32) if self.moon else (0.17, 0.18, 0.25)

    def light(self, lm: LightMap, t: float, state: State) -> None:
        moon = 1.0 if self.moon else 0.35
        lm.point(205, 690, 620, (0.40, 0.48, 0.72), moon)
        lm.shape(lambda q: rrect(q, 88, 506, 234, 364, 4), (1.2, 1.25, 1.3), moon)
        patch = [(110, 1352), (330, 1352), (560, 1640), (250, 1640)]  # the window on the floor
        lm.shape(lambda q: poly(q, patch), (0.55, 0.62, 0.85), moon)
        lm.point(1020, 1190, 170, (1.0, 0.62, 0.32), 1.3 * self.level(state, "hall_light"))
