"""Light maps: the scene is drawn in its full colours, then multiplied by how lit each spot is.

The map is drawn with cairo at quarter size (it is soft anyway), blurred, scaled up and
multiplied in. 128 means 1.0, so a light may brighten up to 2x.
"""

import math

import cv2

from pipeline.animate.canvas import RGB, Ctx, Frame, Size, cairo, to_bgr, u8
from pipeline.animate.shapes import PathFn

QUARTER = 4
UNIT = 128.0  # the map value that leaves a pixel as it is


class LightMap:
    def __init__(self, ambient: RGB, size: Size) -> None:
        self.size = size
        self.surface = cairo.ImageSurface(
            cairo.FORMAT_RGB24, size.width // QUARTER, size.height // QUARTER
        )
        self.c: Ctx = cairo.Context(self.surface)
        self.c.scale(1 / QUARTER, 1 / QUARTER)
        self.c.set_source_rgb(*_level(ambient, 1.0))
        self.c.paint()
        self.c.set_operator(cairo.OPERATOR_ADD)

    def point(self, x: float, y: float, r: float, rgb: RGB, k: float = 1.0) -> None:
        """A round light fading out to radius r."""
        g = cairo.RadialGradient(x, y, 0, x, y, r)
        g.add_color_stop_rgb(0, *_level(rgb, k))
        g.add_color_stop_rgb(0.35, *_level(rgb, k * 0.45))
        g.add_color_stop_rgb(1, 0, 0, 0)
        self.c.set_source(g)
        self.c.arc(x, y, r, 0, 2 * math.pi)
        self.c.fill()

    def shape(self, path: PathFn, rgb: RGB, k: float = 1.0) -> None:
        """Light in a shape: a window's patch on the floor, a lit screen."""
        self.c.new_path()
        path(self.c)
        self.c.set_source_rgb(*_level(rgb, k))
        self.c.fill()

    def shadow(self, path: PathFn, k: float = 0.5) -> None:
        """Multiply the light inside the path by k: something stands in the light."""
        self.c.save()
        self.c.set_operator(cairo.OPERATOR_OVER)
        self.c.new_path()
        path(self.c)
        self.c.clip()
        self.c.set_source_rgba(0, 0, 0, 1 - k)
        self.c.paint()
        self.c.restore()

    def apply(self, frame: Frame, blur: float = 9) -> Frame:
        lm = to_bgr(self.surface)
        if blur:
            lm = u8(cv2.GaussianBlur(lm, (0, 0), blur))
        size = (self.size.width, self.size.height)
        lm = u8(cv2.resize(lm, size, interpolation=cv2.INTER_LINEAR))
        return u8(cv2.multiply(frame, lm, scale=1 / UNIT))


def _level(rgb: RGB, k: float) -> RGB:
    """A light level (1.0 = unchanged) as a cairo colour on the half scale (0.5 = 1.0)."""
    return (rgb[0] * 0.5 * k, rgb[1] * 0.5 * k, rgb[2] * 0.5 * k)
