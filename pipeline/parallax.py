"""2.5D parallax from a still: free motion for the scenes a video model does not animate.

A depth model guesses how near each pixel is (Depth Anything V2 Small: Apache-2.0, about
25M parameters, ONNX on the CPU, a second or two per frame). Each output frame then
samples the still through a pixel map: the camera pushes in slowly and drifts a little
sideways, and near pixels move more than far ones, so the foreground slides against the
background. Nothing is painted in: at a depth edge the map stretches pixels instead of
opening a hole, which is why the moves stay small.

The model file is downloaded once into .models/ (ignored by git); its address is in
config/channel.yaml (`models.depth`). Tests use GradientDepth, which needs no model.
"""

import subprocess
import tempfile
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
from numpy.typing import NDArray

from pipeline.media import MediaError, find_tool

WIDTH, HEIGHT, FPS = 720, 1280, 24
PUSH = 0.08  # the camera's push-in over the clip: near pixels scale up to 8 % more
SWAY = 0.03  # sideways drift, as a share of the width, near against far
_BASE_SCALE = 1.04  # a little crop, so the drift never shows the frame's edge
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)  # ImageNet, as the model learnt
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_SIDE = 518  # the model's input: the shorter side, a multiple of its 14-pixel patches

Image = NDArray[np.uint8]  # H x W x 3, BGR (OpenCV's order)
Depth = NDArray[np.float32]  # H x W in [0, 1], 1 = nearest


class DepthEstimator(Protocol):
    def depth(self, image: Image) -> Depth: ...


class GradientDepth:
    """No model: the bottom of the frame is near, the top far. Tests and a last resort."""

    def depth(self, image: Image) -> Depth:
        height, width = image.shape[:2]
        column = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
        return np.repeat(column, width, axis=1)


def _multiple_of_14(value: float) -> int:
    return max(14, round(value / 14) * 14)


class OnnxDepth:
    """Depth Anything V2 Small through onnxruntime. Relative depth: larger = nearer."""

    def __init__(self, model: Path | None = None, *, session: Any = None) -> None:
        if session is None:
            import onnxruntime  # imported here: tests and fake runs never load it

            assert model is not None
            options = onnxruntime.SessionOptions()
            options.log_severity_level = 3  # quiet
            session = onnxruntime.InferenceSession(
                str(model), options, providers=["CPUExecutionProvider"]
            )
        self._session = session
        self._input = session.get_inputs()[0].name

    def depth(self, image: Image) -> Depth:
        height, width = image.shape[:2]
        scale = _SIDE / min(height, width)
        size = (_multiple_of_14(width * scale), _multiple_of_14(height * scale))
        rgb = cv2.cvtColor(
            cv2.resize(image, size, interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB
        )
        pixels = (rgb.astype(np.float32) / 255.0 - _MEAN) / _STD
        batch = np.ascontiguousarray(pixels.transpose(2, 0, 1)[None])
        (raw, *_) = self._session.run(None, {self._input: batch})
        predicted = np.asarray(raw, dtype=np.float32).reshape(raw.shape[-2:])
        resized = cv2.resize(predicted, (width, height), interpolation=cv2.INTER_LINEAR)
        low, high = float(resized.min()), float(resized.max())
        if high - low < 1e-6:
            return np.zeros((height, width), dtype=np.float32)
        return ((resized - low) / (high - low)).astype(np.float32)


def ensure_model(path: Path, url: str, *, fetch: Callable[[str, Path], None] | None = None) -> Path:
    """The depth model on disk, downloaded once. A partial download never counts."""
    if path.exists() and path.stat().st_size > 1_000_000:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    (fetch or _download)(url, partial)
    if partial.stat().st_size <= 1_000_000:
        partial.unlink()
        raise MediaError(f"the depth model from {url} is too small: not a model")
    partial.replace(path)
    return path


def _download(url: str, target: Path) -> None:
    with urllib.request.urlopen(url, timeout=120) as response, target.open("wb") as out:
        while chunk := response.read(1 << 20):
            out.write(chunk)


def fit(image: Image, width: int = WIDTH, height: int = HEIGHT) -> Image:
    """Scale to cover width x height and crop the middle, like the render does."""
    scale = max(width / image.shape[1], height / image.shape[0])
    size = (round(image.shape[1] * scale), round(image.shape[0] * scale))
    resized = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    top, left = (resized.shape[0] - height) // 2, (resized.shape[1] - width) // 2
    return np.ascontiguousarray(resized[top : top + height, left : left + width])


def _smooth(depth: Depth) -> Depth:
    """Soft depth edges stretch less: blurred at quarter size, then scaled back."""
    height, width = depth.shape
    small = cv2.resize(depth, (width // 4, height // 4), interpolation=cv2.INTER_AREA)
    blurred = cv2.GaussianBlur(small, (0, 0), sigmaX=3)
    return np.asarray(
        cv2.resize(blurred, (width, height), interpolation=cv2.INTER_LINEAR), dtype=np.float32
    )


Map = NDArray[np.float32]


def pixel_maps(near: Depth, t: float, grid: tuple[Map, Map] | None = None) -> tuple[Map, Map]:
    """Where each output pixel samples the still at time t in [0, 1]."""
    height, width = near.shape
    ys, xs = grid if grid is not None else _grid(height, width)
    cx, cy = (width - 1) / 2, (height - 1) / 2
    ease = t * t * (3 - 2 * t)  # starts and ends gently
    zoom = _BASE_SCALE * (1 + PUSH * ease * (0.35 + 0.65 * near))
    drift = SWAY * width * (ease - 0.5) * (near - 0.5) * 2
    map_x = cx + (xs - cx) / zoom - drift
    map_y = cy + (ys - cy) / zoom
    return map_x.astype(np.float32), map_y.astype(np.float32)


def _grid(height: int, width: int) -> tuple[Map, Map]:
    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    return ys, xs


def frames(still: Image, depth: Depth, count: int) -> list[Image]:
    """The clip's frames: a slow push-in and a drift, near moving more than far."""
    near = _smooth(depth)
    grid = _grid(*near.shape)
    out: list[Image] = []
    for n in range(count):
        map_x, map_y = pixel_maps(near, n / max(count - 1, 1), grid)
        moved = cv2.remap(still, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        out.append(np.asarray(moved, dtype=np.uint8))
    return out


def parallax_clip(frame: bytes, depth: DepthEstimator, duration_s: float) -> bytes:
    """An mp4 of `duration_s` seconds moving through the still, 720x1280 at 24 fps."""
    decoded = cv2.imdecode(np.frombuffer(frame, dtype=np.uint8), cv2.IMREAD_COLOR)
    if decoded is None:
        raise MediaError("the frame is not an image OpenCV can read")
    still = fit(np.asarray(decoded, dtype=np.uint8))
    images = frames(still, depth.depth(still), max(2, round(duration_s * FPS)))
    return _encode(images)


def _encode(images: list[Image]) -> bytes:
    with tempfile.TemporaryDirectory() as scratch:
        clip = Path(scratch) / "parallax.mp4"
        command = [
            find_tool("ffmpeg"), "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS),
            "-i", "-",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(clip),
        ]  # fmt: skip
        raw = b"".join(image.tobytes() for image in images)
        try:
            done = subprocess.run(command, input=raw, capture_output=True, timeout=300, check=False)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise MediaError(f"ffmpeg could not encode the parallax: {e}") from e
        if done.returncode != 0 or not clip.exists():
            tail = done.stderr.decode(errors="replace")[-300:]
            raise MediaError(f"ffmpeg could not encode the parallax: {tail}")
        return clip.read_bytes()
