"""Ken Burns motion: every still moves slowly, so no scene sits frozen ($0).

Each scene is seen through a window that zooms and drifts over its still. Even scenes
push in, odd ones pull out, and the drift changes side every two scenes, so cuts
alternate. The zoom runs geometrically from 1.0 (the whole picture) to ZOOM, which
keeps the move even from start to end.

The window never leaves the picture: it drifts by a share of the slack the zoom leaves
on each side, so no edge or border can show. The drift also rises a little, towards the
upper two thirds where frames keep their subject. Frames are sampled with sub-pixel
accuracy (OpenCV warpAffine), which keeps the move smooth where FFmpeg's zoompan jitters.

Pure functions plus a frame generator: the render step pipes the frames into FFmpeg.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from pipeline.media import MediaError

ZOOM = 1.10  # the window at its closest: 10 % in from the whole picture
SIDE_DRIFT = 0.8  # sideways drift at the closest, as a share of the slack on each side
UP_DRIFT = 0.6  # upward drift at the closest, as a share of the slack above and below

Image = NDArray[np.uint8]  # H x W x 3, RGB


@dataclass(frozen=True, slots=True)
class Move:
    push_in: bool  # False: the scene starts close and pulls out to the whole picture
    side: int  # +1 drifts right, -1 left


@dataclass(frozen=True, slots=True)
class Window:
    """The part of the picture (fitted to the output size) that fills the screen."""

    x: float
    y: float
    width: float
    height: float


def move_for(scene: int) -> Move:
    """In right, out right, in left, out left, then again: neighbouring cuts differ."""
    return Move(push_in=scene % 2 == 0, side=1 if scene // 2 % 2 == 0 else -1)


def window(move: Move, t: float, width: int, height: int) -> Window:
    """The window at time t in [0, 1] of the scene."""
    closeness = t if move.push_in else 1.0 - t
    zoom = ZOOM**closeness
    w, h = width / zoom, height / zoom
    slack_x, slack_y = (width - w) / 2, (height - h) / 2
    cx = width / 2 + move.side * SIDE_DRIFT * slack_x
    cy = height / 2 - UP_DRIFT * slack_y
    return Window(cx - w / 2, cy - h / 2, w, h)


def affine(
    still_size: tuple[int, int], view: Window, out_size: tuple[int, int]
) -> NDArray[np.float64]:
    """Still pixel -> output pixel: cover-fit the still to the output, then show `view`.

    Pixel centres sit at +0.5 in continuous coordinates, so the fit is exact at any scale.
    """
    still_w, still_h = still_size
    out_w, out_h = out_size
    fit = max(out_w / still_w, out_h / still_h)
    off_x, off_y = (still_w * fit - out_w) / 2, (still_h * fit - out_h) / 2
    zoom = out_w / view.width
    scale = fit * zoom
    return np.array(
        [
            [scale, 0.0, (0.5 * fit - off_x - view.x) * zoom - 0.5],
            [0.0, scale, (0.5 * fit - off_y - view.y) * zoom - 0.5],
        ],
        dtype=np.float64,
    )


def load_still(path: Path) -> Image:
    """A frame as RGB. Read as bytes: OpenCV cannot open non-ASCII paths on Windows."""
    decoded = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if decoded is None:
        raise MediaError(f"{path.name} is not a readable image")
    return np.ascontiguousarray(cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB), dtype=np.uint8)


def _fit(still: Image, width: int, height: int) -> Image:
    """The still scaled once to cover the output: area averaging to shrink, bicubic to
    enlarge. Each frame then needs only a small, cheap bilinear step from it (about
    8 ms instead of 28 for bicubic from the original; the two differ by 45 dB PSNR)."""
    fit = max(width / still.shape[1], height / still.shape[0])
    size = (max(width, round(still.shape[1] * fit)), max(height, round(still.shape[0] * fit)))
    method = cv2.INTER_AREA if fit < 1.0 else cv2.INTER_CUBIC
    return np.asarray(cv2.resize(still, size, interpolation=method), dtype=np.uint8)


def scene_frames(still: Image, move: Move, count: int, width: int, height: int) -> Iterator[Image]:
    """The scene's `count` frames, width x height RGB, first to last."""
    source = _fit(still, width, height)
    size = (source.shape[1], source.shape[0])
    for n in range(count):
        view = window(move, n / max(count - 1, 1), width, height)
        frame = cv2.warpAffine(
            source,
            affine(size, view, (width, height)),
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,  # never reached: the window stays inside
        )
        yield np.asarray(frame, dtype=np.uint8)
