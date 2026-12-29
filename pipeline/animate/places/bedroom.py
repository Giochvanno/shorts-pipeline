"""A bedroom at night: the door to the hall at the left, a nightstand with a lamp and a phone,
the bed under the window, and a wardrobe at the right whose door can creep open.

It is wider than the frame, so the camera can drift from the bed to the wardrobe. The
horror lives in the state: the door ajar with the hall light behind it, the wardrobe gap
widening, two eyes in it, the lamp flickering, the phone lighting up in the dark.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar, Literal

from pipeline.animate.canvas import RGB, SHORTS, Ctx, darker
from pipeline.animate.ink import Ink, contact, glow, vgrad
from pipeline.animate.light import LightMap
from pipeline.animate.places.base import Control, Place, Spot, State, path
from pipeline.animate.shapes import circle, closed_curve, ellipse, poly, rrect

H = SHORTS.height
WIDTH = 1300
DOOR_X0, DOOR_X1, DOOR_TOP = 50, 290, 560
WINDOW = (606, 486, 278, 358)  # the glass: x, y, w, h
GAP_X = 1172  # where the wardrobe's doors meet
LAMP = (395, 1035)
FEET = (118, 188)  # the two shadows under the bedroom door
EYES_GAP = 0.35  # the wardrobe gap, as a state, wide enough to show the eyes
PHONE = (448, 1142)
Wallpaper = Literal["plain", "stripes", "dots"]


@dataclass(frozen=True)
class Bedroom(Place):
    name: ClassVar[str] = "bedroom"
    width: ClassVar[float] = WIDTH
    about: ClassVar[str] = (
        "a bedroom at night: the door to the hall, a nightstand with a lamp and a phone, the bed"
        " under the window, a tall wardrobe"
    )
    spots: ClassVar[Mapping[str, Spot]] = {
        "bed": Spot(880, 1160, "sit", "on the end of the bed", facing=1),
        "by_door": Spot(170, 1440, note="standing by the bedroom door"),
        "center": Spot(700, 1440, note="the middle of the room"),
        "by_closet": Spot(930, 1440, note="in front of the wardrobe, facing it"),
        "door": Spot(170, 950, "thing", "the bedroom door itself"),
        "door_gap": Spot(272, 950, "thing", "where the door opens: the crack at its edge"),
        "under_door": Spot(170, 1352, "thing", "the gap under the bedroom door"),
        "closet": Spot(1175, 960, "thing", "the tall wardrobe itself"),
        "pillow": Spot(600, 1150, "thing", "the pillow"),
        "lamp": Spot(*LAMP, "thing", "the bedside lamp"),
        "nightstand": Spot(*PHONE, "thing", "the nightstand, where the phone lies"),
        "window": Spot(745, 665, "thing", "the window: rooftops, the moon, one lit window"),
        "closet_gap": Spot(GAP_X + 20, 900, "thing", "the gap between the wardrobe doors"),
        "under_bed": Spot(775, 1310, "thing", "the dark under the bed"),
        "picture": Spot(390, 720, "thing", "an old portrait on the wall"),
    }
    states: ClassVar[Mapping[str, Control]] = {
        "lamp": Control("the lamp, when it is on: 1 full, lower dims it", default=1.0),
        "door": Control("the bedroom door: 0 shut, 1 wide open, the hall light comes in"),
        "closet": Control("the wardrobe doors: 0 shut, 1 a wide dark gap"),
        "eyes": Control("two pale eyes in the wardrobe gap: 0 none, 1 there", small="closet_gap"),
        "feet": Control(
            "two shadows of feet in the hall light under the door: 0 none, 1 there",
            small="under_door",
        ),
        "phone": Control("the phone on the nightstand lights up: 0 dark, 1 lit"),
    }

    wall: RGB = (0.36, 0.40, 0.47)
    wallpaper: Wallpaper = "dots"
    blanket: RGB = (0.34, 0.40, 0.56)
    wood: RGB = (0.38, 0.27, 0.22)
    door_colour: RGB = (0.40, 0.36, 0.34)
    moon: bool = True
    lamp: bool = False  # on or off; the "lamp" state then flickers it
    phone: bool = True
    rug: bool = True
    lump: bool = False  # something under the blanket
    picture: bool = True
    hall_light: bool = True  # a light on in the hall: under the door, and in it as it opens

    def draw(self, c: Ctx, ink: Ink, t: float, state: State) -> None:
        self._room(c, ink)
        self._door(c, ink, self.level(state, "door"), self.level(state, "feet"))
        if self.picture:
            self._picture(c, ink)
        self._window(c, ink, t)
        contact(c, 395, 1352, 90, 10, 0.6)
        contact(c, 775, 1350, 290, 16, 0.6)
        contact(c, 1175, 1350, 140, 14, 0.6)
        self._nightstand(c, ink, self._lamp_level(state), self.level(state, "phone"))
        self._bed(c, ink)
        self._wardrobe(c, ink, self.level(state, "closet"), self.level(state, "eyes"))

    def _lamp_level(self, state: State) -> float:
        return self.level(state, "lamp") if self.lamp else 0.0

    def unseen(self, key: str, state: State) -> str | None:
        if key == "lamp" and not self.lamp:
            return "the lamp is off in this video (options: lamp true)"
        if key == "phone" and not self.phone:
            return "there is no phone on the nightstand in this video (options: phone true)"
        if key == "feet" and not self.hall_light:
            return "feet only show against the hall light under the door (options: hall_light true)"
        if key == "eyes" and self.level(state, "closet") < EYES_GAP:
            return (
                f"the eyes only show in an open wardrobe: open closet to {EYES_GAP} or more first"
            )
        return None

    def _room(self, c: Ctx, ink: Ink) -> None:
        vgrad(c, 0, 0, WIDTH, 400, (0.09, 0.09, 0.12), (0.15, 0.15, 0.19))
        c.set_source_rgb(*self.wall)
        c.rectangle(0, 392, WIDTH, 960)
        c.fill()
        pattern = darker(self.wall, 0.75)
        if self.wallpaper == "stripes":
            for x in range(-10, WIDTH, 64):
                c.set_source_rgba(*pattern, 0.3)
                c.rectangle(x, 392, 18, 960)
                c.fill()
        elif self.wallpaper == "dots":
            for row, wy in enumerate(range(440, 1320, 90)):
                for x in range(36 * (row % 2), WIDTH, 72):
                    poly(c, [(x, wy - 7), (x + 6, wy), (x, wy + 7), (x - 6, wy)])
                    c.set_source_rgba(*pattern, 0.45)
                    c.fill()
        ink.line(c, [(0, 396), (WIDTH, 396)], 14, (0.22, 0.23, 0.27))
        c.set_source_rgb(0.24, 0.24, 0.29)
        c.rectangle(0, 1322, WIDTH, 34)
        c.fill()
        vgrad(c, 0, 1352, WIDTH, H - 1352, (0.30, 0.25, 0.23), (0.38, 0.32, 0.28))
        y, gap = 1352.0, 18.0
        while y < H:
            ink.line(c, [(0, y), (WIDTH, y)], 2, (0.18, 0.14, 0.12), 0.6)
            y += gap
            gap *= 1.32
        if self.rug:
            ink.part(c, lambda q: ellipse(q, 760, 1530, 330, 64), (0.42, 0.22, 0.24), (4, -3), 3)
            ink.line(c, _ellipse_pts(760, 1530, 290, 46), 3, (0.62, 0.42, 0.34), 0.8)

    def _door(self, c: Ctx, ink: Ink, opening: float, feet: float) -> None:
        c.set_source_rgb(0.25, 0.25, 0.29)
        c.rectangle(DOOR_X0 - 16, DOOR_TOP - 20, DOOR_X1 - DOOR_X0 + 32, 1352 - DOOR_TOP + 20)
        c.fill()
        if self.hall_light:  # the hall behind it, dim until the light map brings it up
            vgrad(c, DOOR_X0, DOOR_TOP, DOOR_X1 - DOOR_X0, 1352 - DOOR_TOP, (0.34, 0.28, 0.22),
                  (0.26, 0.21, 0.17))  # fmt: skip
        else:
            c.set_source_rgb(0.03, 0.03, 0.045)
            c.rectangle(DOOR_X0, DOOR_TOP, DOOR_X1 - DOOR_X0, 1352 - DOOR_TOP)
            c.fill()
        # it swings away from us on its left hinge, so it narrows as it opens
        opening = min(max(opening, 0.0), 1.0)
        slab_w = (DOOR_X1 - DOOR_X0) * (1 - 0.72 * opening)
        rgb = darker(self.door_colour, 1 - 0.3 * opening)
        ink.part(
            c,
            lambda q: q.rectangle(DOOR_X0, DOOR_TOP, slab_w, 1352 - DOOR_TOP - 4),
            rgb,
            (4, -3),
            3,
        )
        inset = 26 * (1 - 0.6 * opening)
        for py, ph in ((DOOR_TOP + 40, 300), (DOOR_TOP + 400, 330)):
            x0, x1 = DOOR_X0 + inset, DOOR_X0 + slab_w - inset
            box = [(x0, py), (x1, py), (x1, py + ph), (x0, py + ph), (x0, py)]
            ink.line(c, box, 3, darker(rgb, 0.65))
        knob = (DOOR_X0 + slab_w - 30 * (1 - 0.5 * opening), 980)
        ink.part(c, lambda q: circle(q, *knob, 12), (0.62, 0.5, 0.3), (2, -2), 3)
        edge = DOOR_X0 + slab_w
        if opening > 0:  # the edge of the slab catches the room's light: the crack reads
            ink.line(c, [(edge - 3, DOOR_TOP + 6), (edge - 3, 1344)], 4, (0.72, 0.66, 0.58), 0.8)
        if self.hall_light:  # the light under the door, broken by whatever stands outside
            c.set_source_rgb(1.0, 0.75, 0.42)
            c.rectangle(DOOR_X0 + 6, 1344, DOOR_X1 - DOOR_X0 - 12, 8)
            c.fill()
            if feet > 0:
                c.set_source_rgba(0.05, 0.04, 0.04, min(1.0, feet))
                for fx in FEET:
                    c.rectangle(fx, 1344, 40, 8)
                    c.fill()

    def _picture(self, c: Ctx, ink: Ink) -> None:
        ink.part(c, lambda q: rrect(q, 330, 640, 120, 160, 4), (0.16, 0.14, 0.13), (3, -3), 3)
        vgrad(c, 342, 652, 96, 136, (0.40, 0.38, 0.40), (0.26, 0.25, 0.28))
        c.set_source_rgb(0.14, 0.13, 0.15)  # an old portrait: a head and shoulders
        ellipse(c, 390, 705, 20, 25)
        c.fill()
        poly(c, [(352, 788), (360, 752), (390, 736), (420, 752), (428, 788)])
        c.fill()

    def _window(self, c: Ctx, ink: Ink, t: float) -> None:
        x, y, w, h = WINDOW
        c.set_source_rgb(0.22, 0.22, 0.26)
        rrect(c, x - 16, y - 16, w + 32, h + 32, 6)
        c.fill()
        sky = ((0.38, 0.48, 0.72), (0.58, 0.66, 0.84)) if self.moon else ((0.14, 0.16, 0.24),) * 2
        vgrad(c, x, y, w, h, *sky)
        if self.moon:
            c.set_source_rgb(0.95, 0.96, 0.9)
            circle(c, 820, 556, 30)
            c.fill()
            c.set_source_rgb(*sky[0])
            circle(c, 808, 548, 26)
            c.fill()
        roofs = [(x, y + h), (x, 760), (650, 728), (690, 760), (690, 742), (770, 742), (770, 712),
                 (812, 690), (852, 712), (852, 770), (x + w, 770), (x + w, y + h)]  # fmt: skip
        poly(c, roofs)
        c.set_source_rgb(0.10, 0.11, 0.15)
        c.fill()
        c.set_source_rgb(1.0, 0.78, 0.45)  # a neighbour still awake
        c.rectangle(724, 758, 18, 22)
        c.fill()
        c.set_source_rgb(0.22, 0.22, 0.26)
        c.rectangle(x + w / 2 - 4, y, 8, h)
        c.rectangle(x, y + h / 2 - 4, w, 8)
        c.fill()
        for x0, x1 in ((560, 622), (868, 930)):
            sway = math.sin(t * 0.8 + x0) * 4
            poly(c, [(x0, 455), (x1, 455), (x1 + sway, 900), (x0 + sway * 0.5, 900)])
            c.set_source_rgb(0.30, 0.25, 0.36)
            c.fill()
            for k in range(3):
                fx = x0 + (x1 - x0) * (k + 1) / 4
                ink.line(c, [(fx, 460), (fx + sway * 0.7, 895)], 4, (0.19, 0.15, 0.24), 0.7)
        ink.line(c, [(545, 455), (945, 455)], 8, (0.16, 0.16, 0.18))

    def _nightstand(self, c: Ctx, ink: Ink, lamp: float, phone: float) -> None:
        top, body = self.wood, darker(self.wood, 0.8)
        ink.part(c, lambda q: rrect(q, 330, 1172, 130, 158, 6), body, (4, -3), 3.5)
        ink.line(c, [(342, 1240), (448, 1240)], 3, darker(body, 0.6))
        ink.part(c, lambda q: circle(q, 395, 1206, 7), (0.62, 0.5, 0.3), (2, -2), 2.5)
        ink.part(c, lambda q: rrect(q, 320, 1150, 150, 26, 6), top, (4, -3), 3.5)
        for lx in (338, 438):
            c.set_source_rgb(*darker(self.wood, 0.45))
            c.rectangle(lx, 1328, 14, 24)
            c.fill()
        lx, ly = LAMP
        ink.part(c, lambda q: ellipse(q, lx, 1146, 34, 9), (0.5, 0.46, 0.42), (2, -2), 3)
        ink.line(c, [(lx, 1146), (lx, 1068)], 6, (0.42, 0.40, 0.38))
        shade = [(lx - 50, 1072), (lx + 50, 1072), (lx + 30, 996), (lx - 30, 996)]
        cold, warm = (0.62, 0.58, 0.5), (1.0, 0.88, 0.62)
        shade_rgb = tuple(a + (b - a) * min(lamp, 1.0) for a, b in zip(cold, warm, strict=True))
        ink.part(
            c, lambda q: poly(q, shade), (shade_rgb[0], shade_rgb[1], shade_rgb[2]), (3, -3), 3
        )
        if lamp > 0:
            glow(c, lx, ly, 150, (1.0, 0.8, 0.5), 0.3 * min(lamp, 1.0))
        if self.phone:
            px, py = PHONE
            ink.part(
                c, lambda q: rrect(q, px - 20, py - 4, 40, 9, 3), (0.12, 0.12, 0.14), (2, -2), 2.5
            )
            if phone > 0:
                c.set_source_rgba(0.7, 0.85, 1.0, min(phone, 1.0))
                c.rectangle(px - 16, py - 4, 32, 3)
                c.fill()
                glow(c, px, py - 6, 70, (0.6, 0.78, 1.0), 0.35 * min(phone, 1.0))

    def _bed(self, c: Ctx, ink: Ink) -> None:
        c.set_source_rgb(0.025, 0.025, 0.035)  # under the bed, the darkest place in the room
        c.rectangle(530, 1268, 490, 80)
        c.fill()
        wood = self.wood
        ink.part(c, lambda q: rrect(q, 490, 1010, 46, 336, 18), wood, (4, -3), 4)
        for lx in (544, 996):
            c.set_source_rgb(*darker(wood, 0.5))
            c.rectangle(lx, 1270, 16, 80)
            c.fill()
        ink.part(c, lambda q: rrect(q, 520, 1238, 510, 40, 8), darker(wood, 0.85), (4, -3), 4)
        ink.part(c, lambda q: rrect(q, 525, 1166, 500, 86, 14), (0.78, 0.78, 0.82), (4, -3), 4)
        ink.part(c, lambda q: ellipse(q, 600, 1150, 66, 30, -0.08), (0.86, 0.86, 0.9), (4, -3), 4)
        if self.lump:
            top = [(720, 1158), (770, 1128), (810, 1090), (860, 1088), (905, 1136), (960, 1160)]
        else:
            top = [(720, 1158), (820, 1162), (920, 1158)]
        blanket = [
            (640, 1256),
            (634, 1196),
            (650, 1166),
            *top,
            (1012, 1164),
            (1036, 1200),
            (1036, 1256),
        ]
        ink.part(c, lambda q: closed_curve(q, blanket), self.blanket, (5, -4), 4)
        ink.line(c, [(650, 1176), (700, 1196), (760, 1192)], 3, darker(self.blanket, 0.6), 0.8)

    def _wardrobe(self, c: Ctx, ink: Ink, opening: float, eyes: float) -> None:
        wood = darker(self.wood, 0.8)
        ink.part(c, lambda q: rrect(q, 1060, 590, 230, 756, 6), wood, (4, -3), 4)
        ink.part(c, lambda q: rrect(q, 1048, 566, 254, 34, 4), darker(wood, 0.9), (4, -3), 4)
        gap = 70 * min(max(opening, 0.0), 1.0)
        ink.part(c, lambda q: q.rectangle(1078, 612, GAP_X - 1078, 706), wood, (4, -3), 3)
        if gap > 0:
            c.set_source_rgb(0.012, 0.012, 0.018)
            c.rectangle(GAP_X, 612, gap, 706)
            c.fill()
        right = darker(wood, 1 - 0.25 * opening)
        ink.part(
            c, lambda q: q.rectangle(GAP_X + gap, 612, 1272 - GAP_X - gap, 706), right, (4, -3), 3
        )
        brass = (0.62, 0.5, 0.3)
        ink.part(c, lambda q: circle(q, GAP_X - 14, 960, 8), brass, (2, -2), 2.5)
        ink.part(c, lambda q: circle(q, GAP_X + gap + 14, 960, 8), brass, (2, -2), 2.5)
        if eyes > 0 and opening >= EYES_GAP:
            for ex in self._eyes(gap):
                c.set_source_rgba(0.92, 0.92, 0.84, min(eyes, 1.0))
                ellipse(c, ex, 880, 6, 4)
                c.fill()

    @staticmethod
    def _eyes(gap: float) -> tuple[float, float]:
        mid = GAP_X + gap / 2
        return mid - 10, mid + 10

    def ambient(self, state: State) -> RGB:
        lamp = self._lamp_level(state)
        base = (0.18, 0.20, 0.29) if self.moon else (0.14, 0.15, 0.22)
        return (base[0] + 0.12 * lamp, base[1] + 0.08 * lamp, base[2] + 0.02 * lamp)

    def light(self, lm: LightMap, t: float, state: State) -> None:
        x, y, w, h = WINDOW
        moon = 1.0 if self.moon else 0.3
        lm.point(745, 660, 640, (0.40, 0.48, 0.74), moon)
        lm.shape(lambda q: rrect(q, x, y, w, h, 4), (1.2, 1.25, 1.3), moon)
        patch = [(620, 1160), (880, 1160), (1060, 1600), (760, 1600)]
        lm.shape(lambda q: poly(q, patch), (0.5, 0.58, 0.82), 0.8 * moon)
        lamp = self._lamp_level(state)
        if lamp > 0:
            lm.point(*LAMP, 700, (1.0, 0.70, 0.42), 1.25 * lamp)
            lm.point(*LAMP, 160, (1.0, 0.8, 0.55), 1.4 * lamp)
        if self.hall_light:  # the strip under the door, and what it throws on the floor
            under = [
                (DOOR_X0 + 6, 1348),
                (DOOR_X1 - 6, 1348),
                (DOOR_X1 + 40, 1470),
                (DOOR_X0 - 30, 1470),
            ]
            lm.shape(lambda q: poly(q, under), (1.0, 0.66, 0.36), 0.55)
            lm.point(170, 1350, 120, (1.0, 0.7, 0.4), 0.9)
            feet = self.level(state, "feet")
            if feet > 0:
                for fx in FEET:
                    shadow = [(fx, 1348), (fx + 40, 1348), (fx + 50, 1470), (fx - 10, 1470)]
                    lm.shadow(path(poly, shadow), 1 - 0.6 * min(1.0, feet))
        opening = self.level(state, "door")
        if opening > 0 and self.hall_light:  # even a crack of light reads, so it comes up fast
            gx = DOOR_X0 + (DOOR_X1 - DOOR_X0) * (1 - 0.72 * opening)
            warm, k = (1.0, 0.66, 0.36), min(1.0, opening * 3)
            lm.shape(
                lambda q: q.rectangle(gx, DOOR_TOP, DOOR_X1 - gx, 1352 - DOOR_TOP), warm, 1.4 * k
            )
            wedge = [(gx, 1352), (DOOR_X1, 1352), (DOOR_X1 + 160, 1720), (gx + 40, 1720)]
            lm.shape(lambda q: poly(q, wedge), warm, 0.8 * k)
        phone = self.level(state, "phone")
        if phone > 0 and self.phone:
            lm.point(PHONE[0], PHONE[1] - 10, 260, (0.6, 0.78, 1.15), 1.3 * phone)
        gap = 70 * min(max(self.level(state, "closet"), 0.0), 1.0)
        if gap > 0:
            lm.shadow(lambda q: q.rectangle(GAP_X, 612, gap, 706), 0.4)
        eyes = self.level(state, "eyes")
        if eyes > 0 and self.level(state, "closet") >= EYES_GAP:  # they catch the little light
            for ex in self._eyes(gap):
                lm.point(ex, 880, 22, (1.3, 1.3, 1.2), 1.8 * eyes)


def _ellipse_pts(
    cx: float, cy: float, rx: float, ry: float, n: int = 48
) -> list[tuple[float, float]]:
    return [
        (cx + rx * math.cos(2 * math.pi * k / n), cy + ry * math.sin(2 * math.pi * k / n))
        for k in range(n + 1)
    ]
