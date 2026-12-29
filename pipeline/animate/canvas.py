"""The drawing surface: cairo, from whichever package this machine has, and frames as arrays."""

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

try:  # pycairo: Windows wheels with cairo inside
    import cairo as cairo
except ImportError:  # cairocffi: the same API over the system's libcairo (Linux)
    import cairocffi as cairo

Ctx = Any  # a cairo.Context; both packages are untyped for mypy
Surface = Any
Frame = npt.NDArray[np.uint8]  # H x W x 3, BGR (OpenCV order) until it goes to FFmpeg
Point = tuple[float, float]
RGB = tuple[float, float, float]

INK: RGB = (0.045, 0.045, 0.06)


@dataclass(frozen=True, slots=True)
class Size:
    width: int = 1080
    height: int = 1920


SHORTS = Size()


def new_canvas(size: Size = SHORTS) -> tuple[Surface, Ctx]:
    surface = cairo.ImageSurface(cairo.FORMAT_RGB24, size.width, size.height)
    return surface, cairo.Context(surface)


def to_bgr(surface: Surface) -> Frame:
    """A cairo RGB24 surface as a BGR frame (cairo keeps pixels as BGRx in memory)."""
    surface.flush()
    width, height = surface.get_width(), surface.get_height()
    stride = surface.get_stride()
    data = np.ndarray((height, stride // 4, 4), np.uint8, surface.get_data())[:, :width]
    return u8(cv2.cvtColor(data, cv2.COLOR_BGRA2BGR))


def u8(image: object) -> Frame:
    """An OpenCV result as a typed uint8 frame (OpenCV's own types are looser)."""
    return np.asarray(image, dtype=np.uint8)


def darker(rgb: RGB, k: float) -> RGB:
    return (rgb[0] * k, rgb[1] * k, rgb[2] * k)


def camera(
    c: Ctx,
    size: Size,
    zoom: float,
    centre: Point,
    rotation: float = 0.0,
    shake: Point = (0.0, 0.0),
) -> None:
    """Look at `centre` of the scene, zoomed, rotated and shaken, from the middle of the frame."""
    c.translate(size.width / 2 + shake[0], size.height / 2 + shake[1])
    c.rotate(rotation)
    c.scale(zoom, zoom)
    c.translate(-centre[0], -centre[1])
