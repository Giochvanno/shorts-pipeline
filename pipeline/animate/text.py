"""Text in frames (captions, screen text) and the part of a Short the platform UI leaves free.

Text is rendered with Pillow into a small patch, cached, and blended into the frame, so a
caption typing in letter by letter costs almost nothing per frame.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import numpy.typing as npt
from PIL import Image, ImageDraw, ImageFont

from pipeline.animate.canvas import Frame, Size, u8

FONTS_DIR = Path(__file__).resolve().parents[2] / "assets" / "fonts"
REPO_FONTS = {
    "type": "Special-Elite.ttf",  # typewriter: captions
    "anton": "Anton.ttf",
    "bold": "Montserrat-ExtraBold.ttf",
}
# Phone screens use the platform's own sans. System fonts are only read at runtime, never
# copied into the repo.
SYSTEM_FONTS = {
    "sans": (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ),
    "sans_bold": (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "C:/Windows/Fonts/segoeuib.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    ),
    "sans_light": (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-ExtraLight.ttf",
        "C:/Windows/Fonts/segoeuil.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ),
}
Font = ImageFont.FreeTypeFont
Anchor = Literal["left", "center", "right"]
_CACHE_LIMIT = 512


def font(name: str, size: int) -> Font:
    """A repo font by short name, or a system sans; falls back to a repo font."""
    if name in REPO_FONTS:
        return ImageFont.truetype(str(FONTS_DIR / REPO_FONTS[name]), size)
    for path in SYSTEM_FONTS.get(name, ()):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.truetype(str(FONTS_DIR / REPO_FONTS["bold"]), size)


@dataclass(frozen=True, slots=True)
class SafeArea:
    """Where text and faces stay visible in a Short: the header covers the top ~11.5%, the
    title, channel and audio the bottom ~22%, the buttons ~140 px on the right."""

    top: int
    bottom: int
    left: int
    right: int

    @classmethod
    def shorts(cls, size: Size) -> "SafeArea":
        scale = size.width / 1080
        return cls(
            top=round(size.height * 0.115),
            bottom=round(size.height * 0.78),
            left=round(40 * scale),
            right=size.width - round(140 * scale),
        )

    def contains(self, x0: float, y0: float, x1: float, y1: float) -> bool:
        return self.left <= x0 and x1 <= self.right and self.top <= y0 and y1 <= self.bottom


@dataclass(frozen=True, slots=True)
class _Patch:
    bgr: npt.NDArray[np.uint8]
    alpha: npt.NDArray[np.uint8]
    dx: int
    dy: int


_cache: dict[tuple[str, int, tuple[int, int, int], bool], _Patch] = {}


def _patch(text: str, fnt: Font, rgb: tuple[int, int, int], shadow: bool) -> _Patch:
    key = (text, id(fnt), rgb, shadow)
    hit = _cache.get(key)
    if hit is not None:
        return hit
    if len(_cache) > _CACHE_LIMIT:
        _cache.clear()
    x0, y0, x1, y1 = (int(v) for v in fnt.getbbox(text))
    pad = 12
    img = Image.new("RGBA", (x1 - x0 + pad * 2, y1 - y0 + pad * 2), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    if shadow:
        d.text((pad - x0 + 3, pad - y0 + 4), text, font=fnt, fill=(0, 0, 0, 170))
    d.text((pad - x0, pad - y0), text, font=fnt, fill=(*rgb, 255))
    arr = np.asarray(img)
    patch = _Patch(
        bgr=u8(cv2.cvtColor(np.ascontiguousarray(arr[:, :, :3]), cv2.COLOR_RGB2BGR)),
        alpha=np.ascontiguousarray(arr[:, :, 3]),
        dx=x0 - pad,
        dy=y0 - pad,
    )
    _cache[key] = patch
    return patch


def text_box(
    text: str, fnt: Font, x: float, y: float, anchor: Anchor = "center"
) -> tuple[float, float, float, float]:
    """Where put_text would put the text (x0, y0, x1, y1), for layout checks."""
    width = fnt.getlength(text)
    x0 = x - width / 2 if anchor == "center" else (x - width if anchor == "right" else x)
    bx0, by0, bx1, by1 = fnt.getbbox(text)
    return x0 + bx0, y + by0, x0 + bx0 + (bx1 - bx0), y + by1


def put_text(
    frame: Frame,
    text: str,
    fnt: Font,
    rgb: tuple[int, int, int],
    x: float,
    y: float,
    anchor: Anchor = "center",
    alpha: float = 1.0,
    shown: float | None = None,
    shadow: bool = True,
    blur: float = 0,
) -> None:
    """Draw text onto a BGR frame in place. y is the top of the line box.

    shown: how many characters have typed in so far; the layout stays that of the whole
    line, so the letters do not slide while it types.
    """
    full = text
    if shown is not None:
        text = text[: max(0, int(shown))]
    if not text or alpha <= 0:
        return
    patch = _patch(text, fnt, rgb, shadow)
    width = fnt.getlength(full)
    left = x - width / 2 if anchor == "center" else (x - width if anchor == "right" else x)
    px, py = round(left + patch.dx), round(y + patch.dy)
    h, w = patch.alpha.shape
    fh, fw = frame.shape[:2]
    fx0, fy0, fx1, fy1 = max(0, px), max(0, py), min(fw, px + w), min(fh, py + h)
    if fx1 <= fx0 or fy1 <= fy0:
        return
    a = patch.alpha[fy0 - py : fy1 - py, fx0 - px : fx1 - px]
    colour = patch.bgr[fy0 - py : fy1 - py, fx0 - px : fx1 - px]
    if blur:
        a = u8(cv2.GaussianBlur(a, (0, 0), blur))
    k = (a.astype(np.float32) * (alpha / 255.0))[..., None]
    roi = frame[fy0:fy1, fx0:fx1].astype(np.float32)
    frame[fy0:fy1, fx0:fx1] = (roi * (1 - k) + colour.astype(np.float32) * k).astype(np.uint8)
