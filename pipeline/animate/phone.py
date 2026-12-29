"""The phone shot: the screen fills the frame, held in two hands, a chat with one contact.

Ported from the second shot of the first drawn short. Messages pop in at their times; an
incoming one is typed first (three dots). The screen lights the hands and nothing else in
a dark room. Text is drawn last, on top of the light: a screen gives off its own.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

from pipeline.animate.canvas import RGB, SHORTS, Ctx, Frame, camera, new_canvas, to_bgr
from pipeline.animate.ink import Ink, glow
from pipeline.animate.light import LightMap
from pipeline.animate.places.base import path
from pipeline.animate.shapes import capsule, circle, ellipse, rrect
from pipeline.animate.text import Font, font, put_text
from pipeline.animate.timing import back_out, clamp, lerp, smooth, wobble

PX0, PY0, PX1, PY1 = 190, 250, 890, 1690  # the phone, in a 1080 x 1920 frame
SX0, SY0, SX1, SY1 = PX0 + 20, PY0 + 20, PX1 - 20, PY1 - 20  # its screen
BOTTOM_Y, LINE_H, GAP = 1220, 52, 34  # the chat ends above the captions; a line; a gap
TEXT_W = 520  # the widest a bubble's text gets before it wraps
TYPING_S = 0.7  # the dots show this long before an incoming message


@dataclass(frozen=True, slots=True)
class Bubble:
    text: str
    mine: bool
    at_s: float  # when it pops in


class Chat:
    def __init__(self, contact: str, clock: str, bubbles: Sequence[Bubble]) -> None:
        self.contact, self.clock, self.bubbles = contact, clock, list(bubbles)
        self.text = font("sans", 36)
        self.small = font("sans", 27)
        self.bold = font("sans_bold", 34)
        self.lines = [_wrap(b.text, self.text, TEXT_W) for b in self.bubbles]
        self.heights = [len(lines) * LINE_H + 22 for lines in self.lines]

    def _layout(self, t: float) -> list[float]:
        """Each bubble's top at time t: the newest sits just above the message bar and the
        older ones slide up as it comes in, as in any chat."""
        shown = [h for b, h in zip(self.bubbles, self.heights, strict=True) if b.at_s <= t]
        typing = any(
            b.at_s - TYPING_S <= t < b.at_s and not b.mine
            for b in self.bubbles[len(shown) : len(shown) + 1]
        )
        tops, y = [], 0.0
        for h in self.heights:
            tops.append(y)
            y += h + GAP
        total = (tops[len(shown) - 1] + shown[-1] if shown else 0.0) + (GAP + 70 if typing else 0.0)
        if shown:  # ease the slide over the pop
            newest = self.bubbles[len(shown) - 1]
            before = tops[len(shown) - 2] + shown[-2] if len(shown) > 1 else 0.0
            total = lerp(
                before + (GAP + 70 if typing else 0.0),
                total,
                smooth(clamp((t - newest.at_s) / 0.22)),
            )
        return [BOTTOM_Y - total + top for top in tops]

    def frame(
        self, ink: Ink, t: float, skin: RGB, sleeve: RGB, shake: tuple[float, float] = (0, 0)
    ) -> Frame:
        ink.begin(t)
        surface, c = new_canvas(SHORTS)
        c.set_source_rgb(0.05, 0.05, 0.07)
        c.paint()
        glow(c, 160, 360, 420, (0.35, 0.42, 0.62), 0.35)  # the room behind, out of focus
        glow(c, 960, 1500, 380, (0.5, 0.32, 0.3), 0.12)
        sh = (wobble(t, 5.0, 0.8) * 7 + shake[0], wobble(t, 6.0, 0.8) * 7 + shake[1])
        zoom = 1.0 + 0.02 * math.sin(t * 0.4)
        camera(c, SHORTS, zoom, (540, 960), math.radians(wobble(t, 4.0, 0.7) * 0.7), sh)
        light = (8, -6)
        self._hands(c, ink, skin, sleeve, light)
        ink.part(c, lambda q: rrect(q, PX0, PY0, PX1 - PX0, PY1 - PY0, 92), (0.10, 0.10, 0.12),
                 (6, -6), 4, 0.7)  # fmt: skip
        c.set_source_rgb(0.035, 0.035, 0.045)
        rrect(c, SX0, SY0, SX1 - SX0, SY1 - SY0, 74)
        c.fill()
        c.set_source_rgb(0, 0, 0)
        rrect(c, 470, SY0 + 16, 140, 36, 18)
        c.fill()
        c.set_source_rgb(0.08, 0.08, 0.09)  # the header
        c.rectangle(SX0, 330, SX1 - SX0, 190)
        c.fill()
        ink.line(c, [(SX0, 520), (SX1, 520)], 2, (0.2, 0.2, 0.22))
        ink.line(c, [(270, 390), (248, 412), (270, 434)], 6, (0.35, 0.55, 1.0))
        ink.part(c, lambda q: circle(q, 540, 400, 44), (0.80, 0.60, 0.20), (0, 0), 0, 0.85)
        tops = self._layout(t)
        c.save()
        c.rectangle(SX0, 520, SX1 - SX0, 1540 - 520)  # bubbles scroll under the header
        c.clip()
        shown = self._bubbles(c, t, tops)
        c.restore()
        c.set_source_rgb(0.12, 0.12, 0.13)  # the message bar
        rrect(c, 300, 1560, 520, 66, 33)
        c.fill()
        self._thumbs(c, ink, t, skin, light)
        frame = to_bgr(surface)
        lm = LightMap((0.30, 0.32, 0.42), SHORTS)
        camera(lm.c, SHORTS, zoom, (540, 960), math.radians(wobble(t, 4.0, 0.7) * 0.7), sh)
        lm.point(540, 980, 980, (0.62, 0.72, 1.0), 0.95)
        lm.shape(lambda q: rrect(q, SX0, SY0, SX1 - SX0, SY1 - SY0, 74), (1, 1, 1), 0.55)
        frame = lm.apply(frame, blur=4)
        self._text(frame, shown, tops, sh, zoom)
        return frame

    def _bubbles(self, c: Ctx, t: float, tops: list[float]) -> list[tuple[int, float]]:
        """Draw the bubbles that are in; return (index, how far its text is in) for each."""
        shown = []
        for k, bubble in enumerate(self.bubbles):
            lines, top = self.lines[k], tops[k]
            w = max(self.text.getlength(line) for line in lines) + 56
            h = len(lines) * LINE_H + 22
            x = SX1 - 30 - w if bubble.mine else 240
            colour = (0.16, 0.40, 0.92) if bubble.mine else (0.22, 0.22, 0.24)
            if t < bubble.at_s:
                if not bubble.mine and bubble.at_s - TYPING_S <= t:
                    self._dots(c, t - (bubble.at_s - TYPING_S), BOTTOM_Y - 70)
                break  # later bubbles wait for this one
            pop = back_out(clamp((t - bubble.at_s) / 0.22))
            c.save()
            c.translate(x if not bubble.mine else x + w, top + h)
            c.scale(0.6 + 0.4 * pop, 0.6 + 0.4 * pop)
            rrect(c, 0 if not bubble.mine else -w, -h, w, h, 34)
            c.set_source_rgba(*colour, clamp((t - bubble.at_s) / 0.1))
            c.fill()
            c.restore()
            shown.append((k, clamp((t - bubble.at_s - 0.06) / 0.12)))
        return shown

    @staticmethod
    def _dots(c: Ctx, since: float, top: float) -> None:
        c.set_source_rgb(0.22, 0.22, 0.24)
        rrect(c, 240, top, 130, 70, 34)
        c.fill()
        for k in range(3):
            a = 0.35 + 0.65 * max(0.0, math.sin(since * 9 - k * 0.9))
            c.set_source_rgba(0.75, 0.75, 0.78, a)
            circle(c, 278 + k * 28, top + 35, 9)
            c.fill()

    def _text(
        self,
        frame: Frame,
        shown: list[tuple[int, float]],
        tops: list[float],
        sh: tuple[float, float],
        zoom: float,
    ) -> None:
        def at(x: float, y: float) -> tuple[float, float]:
            return SHORTS.width / 2 + sh[0] + (x - 540) * zoom, SHORTS.height / 2 + sh[1] + (
                y - 960
            ) * zoom

        put_text(frame, self.clock, self.bold, (235, 235, 240), *at(300, 268))
        put_text(
            frame, self.contact[:1].upper(), self.bold, (40, 30, 10), *at(540, 380), shadow=False
        )
        put_text(frame, self.contact, self.small, (225, 225, 230), *at(540, 452), shadow=False)
        put_text(
            frame,
            f"Today {self.clock}",
            self.small,
            (130, 130, 138),
            *at(540, 552),
            shadow=False,
        )
        for k, alpha in shown:
            bubble, lines, top = self.bubbles[k], self.lines[k], tops[k]
            w = max(self.text.getlength(line) for line in lines) + 56
            x = (SX1 - 30 - w if bubble.mine else 240) + 28
            colour = (245, 245, 250) if bubble.mine else (235, 235, 240)
            for n, line in enumerate(lines):
                y = top + 14 + n * LINE_H
                if y < 530:  # scrolled up under the header
                    continue
                put_text(frame, line, self.text, colour, *at(x, y), anchor="left", alpha=alpha,
                         shadow=False)  # fmt: skip
        put_text(
            frame,
            "Message",
            self.small,
            (110, 110, 118),
            *at(340, 1578),
            anchor="left",
            shadow=False,
        )

    @staticmethod
    def _hands(c: Ctx, ink: Ink, skin: RGB, sleeve: RGB, light: tuple[float, float]) -> None:
        """Sleeves, palms and fingers behind the phone, peeking out past its edges."""
        ink.part(c, lambda q: capsule(q, (40, 2150), 130, (200, 1700), 100), sleeve, light, 5)
        ink.part(c, lambda q: capsule(q, (1040, 2150), 130, (880, 1700), 100), sleeve, light, 5)
        ink.part(c, lambda q: ellipse(q, 225, 1600, 120, 150, 0.45), skin, light, 5, 0.62)
        ink.part(c, lambda q: ellipse(q, 855, 1600, 120, 150, -0.45), skin, light, 5, 0.62)
        for k in range(3):
            y = 1250 + k * 78
            ink.part(c, path(capsule, (240, y + 10), 30, (172, y - 4), 27), skin, light, 5, 0.62)
            ink.part(c, path(capsule, (840, y + 10), 30, (908, y - 4), 27), skin, light, 5, 0.62)

    @staticmethod
    def _thumbs(c: Ctx, ink: Ink, t: float, skin: RGB, light: tuple[float, float]) -> None:
        for base, tip in (((250, 1660), (334, 1500)), ((830, 1660), (748, 1510))):
            ink.part(c, path(capsule, base, 50, tip, 36), skin, light, 5, 0.62)
            ang = math.atan2(tip[1] - base[1], tip[0] - base[0])
            nx, ny = tip[0] - math.cos(ang) * 16, tip[1] - math.sin(ang) * 16
            nail = path(ellipse, nx, ny, 22, 17, ang)
            ink.part(c, nail, (0.97, 0.9, 0.86), light, 2.2, 0.8, hatch=False)


def _wrap(text: str, fnt: Font, width: float) -> list[str]:
    lines: list[str] = []
    for word in text.split():
        if lines and fnt.getlength(f"{lines[-1]} {word}") <= width:
            lines[-1] = f"{lines[-1]} {word}"
        else:
            lines.append(word)
    return lines or [""]
