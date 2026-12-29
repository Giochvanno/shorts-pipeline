"""The hall to the front door, wide enough to walk along: the living-room doorway at the left,
a console table with keys, coats, a mirror, and the front door at the right with light
showing under it from outside, and sometimes the shadows of feet."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar

from pipeline.animate.canvas import RGB, SHORTS, Ctx
from pipeline.animate.ink import Ink, vgrad
from pipeline.animate.light import LightMap
from pipeline.animate.places.base import Control, Place, Spot, State, path
from pipeline.animate.shapes import capsule, circle, ellipse, poly, rrect

H = SHORTS.height
WIDTH = 2700
FLOOR = 1430
DOOR_X0, DOOR_X1 = 2050, 2330
KNOB = (2190, 830)  # the peephole, lit from outside
FEET = (2140, 2222)  # the two shadows under the door


@dataclass(frozen=True)
class Hallway(Place):
    name: ClassVar[str] = "hallway"
    width: ClassVar[float] = WIDTH
    floor: ClassVar[float] = FLOOR
    stand: ClassVar[float] = 1478.0
    scale: ClassVar[float] = 1.04
    about: ClassVar[str] = (
        "a long hall to the front door, wide enough to walk along: the living-room doorway at"
        " the left, a small table with keys, coats, a mirror, the front door at the right"
    )
    spots: ClassVar[Mapping[str, Spot]] = {
        "living_doorway": Spot(300, 1478, note="the left end, by the living-room doorway"),
        "console": Spot(750, 1098, "thing", "a small table with a bowl and a lamp"),
        "keys": Spot(771, 1082, "thing", "keys with a yellow tag in the bowl"),
        "coats": Spot(1280, 980, "thing", "coats on hooks"),
        "mirror": Spot(1680, 830, "thing", "a round mirror"),
        "by_front_door": Spot(1850, 1478, note="just in front of the front door, facing it"),
        "front_door": Spot(2190, 980, "thing", "the front door itself"),
        "peephole": Spot(*KNOB, "thing", "the peephole, lit from outside"),
        "lock": Spot(2096, 1000, "thing", "the lock and the door handle"),
        "chain": Spot(2080, 910, "thing", "the door chain"),
        "under_door": Spot(2190, FLOOR, "thing", "the gap under the front door"),
    }
    states: ClassVar[Mapping[str, Control]] = {
        "knock": Control("a knock on the front door: it jumps", pulse=True),
        "outside": Control(
            "light from outside, under the door and in the peephole: 0 dark, 1 on", default=1.0
        ),
        "feet": Control(
            "two shadows of feet in the light under the door: 0 none, 1 there", small="under_door"
        ),
    }

    wall: RGB = (0.42, 0.42, 0.48)
    wainscot: RGB = (0.34, 0.34, 0.39)
    door: RGB = (0.36, 0.31, 0.29)
    coats: bool = True
    mirror: bool = True
    keys: bool = True

    def draw(self, c: Ctx, ink: Ink, t: float, state: State) -> None:
        vgrad(c, 0, 0, WIDTH, 440, (0.08, 0.08, 0.1), (0.15, 0.15, 0.18))
        c.set_source_rgb(*self.wall)
        c.rectangle(0, 430, WIDTH, 1000)
        c.fill()
        c.set_source_rgb(*self.wainscot)
        c.rectangle(0, 1050, WIDTH, 380)
        c.fill()
        panel = tuple(v * 0.8 for v in self.wainscot)
        for x in range(0, WIDTH, 150):
            ink.line(c, [(x, 1070), (x, 1410)], 3, (panel[0], panel[1], panel[2]), 0.7)
        ink.line(c, [(0, 1050), (WIDTH, 1050)], 10, (0.28, 0.28, 0.32))
        ink.line(c, [(0, 432), (WIDTH, 432)], 14, (0.24, 0.24, 0.27))
        c.set_source_rgb(0.22, 0.22, 0.25)
        c.rectangle(0, FLOOR - 26, WIDTH, 30)
        c.fill()
        vgrad(c, 0, FLOOR, WIDTH, H - FLOOR, (0.28, 0.23, 0.2), (0.38, 0.31, 0.26))
        y, gap = float(FLOOR), 22.0
        while y < H:
            ink.line(c, [(0, y), (WIDTH, y)], 2, (0.17, 0.13, 0.11), 0.6)
            y += gap
            gap *= 1.3
        c.set_source_rgb(0.26, 0.26, 0.3)  # the living-room doorway behind
        c.rectangle(-20, 540, 200, 890)
        c.fill()
        c.set_source_rgb(0.06, 0.06, 0.08)
        c.rectangle(-20, 560, 180, 870)
        c.fill()
        c.set_source_rgb(0.15, 0.13, 0.12)  # a photo of two people
        rrect(c, 380, 620, 150, 190, 4)
        c.fill()
        vgrad(c, 394, 634, 122, 162, (0.5, 0.46, 0.42), (0.3, 0.3, 0.34))
        ellipse(c, 440, 700, 22, 26)
        ellipse(c, 476, 704, 20, 24)
        c.set_source_rgb(0.2, 0.2, 0.23)
        c.fill()
        self._console(c, ink)
        ink.part(c, lambda q: rrect(q, 930, 930, 46, 76, 6), (0.75, 0.74, 0.7), (3, -3), 3)
        if self.coats:
            self._coats(c, ink)
        if self.mirror:
            ink.part(c, lambda q: circle(q, 1680, 830, 86), (0.3, 0.28, 0.24), (4, -3), 4)
            vgrad(c, 1606, 756, 148, 148, (0.2, 0.24, 0.3), (0.1, 0.12, 0.16))
            ink.line(c, [(1630, 790), (1660, 770)], 6, (0.55, 0.6, 0.7), 0.5)
        self._door(c, ink, self.level(state, "knock"), self.level(state, "outside"))
        feet = self.level(state, "feet")
        if feet > 0:  # something stands outside: two gaps in the light
            c.set_source_rgba(0.05, 0.04, 0.04, min(1.0, feet))
            for fx in FEET:
                c.rectangle(fx, FLOOR - 8, 44, 8)
                c.fill()

    def _console(self, c: Ctx, ink: Ink) -> None:
        ink.part(c, lambda q: rrect(q, 630, 1108, 210, 20, 5), (0.34, 0.25, 0.19), (5, -3), 4)
        for lx in (645, 812):
            c.set_source_rgb(0.2, 0.14, 0.11)
            c.rectangle(lx, 1126, 14, FLOOR - 1126 + 30)
            c.fill()
        ink.part(c, lambda q: ellipse(q, 750, 1098, 56, 16), (0.62, 0.6, 0.56), (3, -3), 3)
        if self.keys:  # with a yellow tag
            ink.line(c, [(730, 1086), (748, 1080), (764, 1088)], 4, (0.7, 0.68, 0.6))
            ink.part(c, lambda q: rrect(q, 760, 1068, 22, 28, 4), (0.80, 0.60, 0.20), (2, -2), 2.5)
        base = [(668, 1108), (700, 1108), (694, 1050), (674, 1050)]  # a little lamp, off
        shade = [(650, 1052), (718, 1052), (704, 1000), (664, 1000)]
        ink.part(c, lambda q: poly(q, base), (0.5, 0.48, 0.44), (3, -3), 3)
        ink.part(c, lambda q: poly(q, shade), (0.7, 0.66, 0.58), (3, -3), 3)

    def _coats(self, c: Ctx, ink: Ink) -> None:
        ink.line(c, [(1090, 760), (1460, 760)], 12, (0.25, 0.2, 0.17))
        dark = [(1150, 770), (1225, 770), (1262, 1210), (1110, 1210)]
        grey = [(1310, 770), (1372, 770), (1410, 1120), (1286, 1120)]
        ink.part(c, lambda q: poly(q, dark), (0.22, 0.24, 0.3), (4, -3), 4)
        ink.part(c, lambda q: poly(q, grey), (0.40, 0.38, 0.36), (4, -3), 4)
        umbrella = (0.15, 0.15, 0.18)
        ink.part(
            c, lambda q: capsule(q, (1470, 900), 12, (1430, FLOOR - 10), 14), umbrella, (3, -3), 3
        )
        ink.part(c, lambda q: rrect(q, 1120, 1335, 300, 18, 3), (0.3, 0.22, 0.17), (3, -3), 3)
        for sx, col in (
            (1140, (0.12, 0.12, 0.14)),
            (1230, (0.55, 0.52, 0.5)),
            (1320, (0.12, 0.12, 0.14)),
        ):
            ink.part(c, path(rrect, sx, 1300, 78, 34, 14), col, (3, -3), 3)

    def _door(self, c: Ctx, ink: Ink, knock: float, outside: float) -> None:
        c.set_source_rgb(0.24, 0.24, 0.27)
        c.rectangle(DOOR_X0 - 26, 520, DOOR_X1 - DOOR_X0 + 52, FLOOR - 520)
        c.fill()
        c.save()
        c.translate(knock * 6, 0)  # it jumps on each knock
        slab = (DOOR_X0, 540, DOOR_X1 - DOOR_X0, FLOOR - 540 - 6)
        ink.part(c, lambda q: q.rectangle(*slab), self.door, (4, -3), 3)
        line = tuple(v * 0.6 for v in self.door)
        for py, ph in ((580, 360), (990, 380)):
            x0, x1 = DOOR_X0 + 36, DOOR_X1 - 36
            box = [(x0, py), (x1, py), (x1, py + ph), (x0, py + ph), (x0, py)]
            ink.line(c, box, 4, (line[0], line[1], line[2]))
        brass = (0.62, 0.5, 0.3)
        ink.part(c, lambda q: circle(q, *KNOB, 13), brass, (2, -2), 3)
        c.set_source_rgba(1.0, 0.78, 0.45, min(1.0, outside))
        circle(c, *KNOB, 5)
        c.fill()
        ink.part(c, lambda q: rrect(q, 2080, 900, 70, 20, 4), (0.62, 0.62, 0.64), (2, -2), 2.5)
        chain = [(DOOR_X0 - 10, 935), (2040, 960), (2072, 956), (2090, 910)]
        ink.line(c, chain, 5, (0.55, 0.55, 0.58))
        ink.part(c, lambda q: circle(q, 2096, 1000, 18), brass, (2, -2), 3)
        ink.part(c, lambda q: circle(q, 2096, 1070, 20), brass, (2, -2), 3)
        ink.part(c, lambda q: rrect(q, 2096, 1062, 74, 16, 6), brass, (2, -2), 3)
        c.restore()
        if outside > 0:
            c.set_source_rgba(1.0, 0.75, 0.42, min(1.0, outside))
            c.rectangle(DOOR_X0, FLOOR - 8, DOOR_X1 - DOOR_X0, 8)
            c.fill()

    def unseen(self, key: str, state: State) -> str | None:
        if key == "feet" and self.level(state, "outside") < 0.3:
            return "feet only show against the light under the door: turn outside up first"
        return None

    def ambient(self, state: State) -> RGB:
        return (0.30, 0.31, 0.40)

    def light(self, lm: LightMap, t: float, state: State) -> None:
        outside = self.level(state, "outside")
        lm.point(80, 1000, 900, (0.42, 0.5, 0.75), 1.0)  # from the living room
        if self.mirror:
            lm.point(1680, 830, 300, (0.35, 0.4, 0.55), 0.5)
        if outside <= 0:
            return
        spill = [
            (DOOR_X0, FLOOR - 4),
            (DOOR_X1, FLOOR - 4),
            (DOOR_X1 + 160, 1760),
            (DOOR_X0 - 220, 1760),
        ]
        warm = (1.0, 0.62, 0.32)
        lm.shape(lambda q: poly(q, spill), warm, 0.55 * outside)
        lm.point(2190, FLOOR, 520, warm, 1.25 * outside)
        lm.point(2190, FLOOR - 4, 120, (1.0, 0.7, 0.4), 1.5 * outside)
        lm.point(*KNOB, 60, (1.0, 0.7, 0.4), 1.6 * outside)
        feet = self.level(state, "feet")
        if feet > 0:
            for fx in FEET:
                lean = (fx - 2190) * 0.6
                shadow = [
                    (fx, FLOOR - 6),
                    (fx + 44, FLOOR - 6),
                    (fx + 104 + lean, 1800),
                    (fx - 40 + lean, 1800),
                ]
                lm.shadow(path(poly, shadow), 1 - 0.65 * min(1.0, feet))
