"""Frames to an H.264 file. One file per shot; shots are joined later without re-encoding."""

from collections.abc import Iterable, Iterator
from pathlib import Path

import cv2

from pipeline.animate.canvas import Frame, Size
from pipeline.media import run_ffmpeg

FPS = 30
CRF = 18  # near-transparent: the grain survives, and YouTube re-encodes anyway
PRESET = "veryfast"


def encode(path: Path, frames: Iterable[Frame], size: Size, fps: int = FPS) -> Path:
    """Write BGR frames to path. A temporary name first, renamed only once FFmpeg succeeds,
    so a stopped render never leaves a short file that plays."""
    tmp = path.with_name(path.stem + ".part" + path.suffix)

    def raw() -> Iterator[bytes]:
        for frame in frames:
            if frame.shape[:2] != (size.height, size.width):
                raise ValueError(f"frame is {frame.shape[1]}x{frame.shape[0]}, not {size}")
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).tobytes()

    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        run_ffmpeg(
            [
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size.width}x{size.height}",
                "-r", str(fps), "-i", "-",
                "-c:v", "libx264", "-preset", PRESET, "-crf", str(CRF), "-pix_fmt", "yuv420p",
                "-r", str(fps), str(tmp),
            ],
            feed=raw(),
        )  # fmt: skip
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(path)
    return path
