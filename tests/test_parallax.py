"""The free 2.5D parallax: a real clip, near moving more than far, a gentle start and end."""

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from pipeline import parallax
from pipeline.media import MediaError, probe


def _checkerboard(width: int = 768, height: int = 1376, cell: int = 32) -> bytes:
    ys, xs = np.mgrid[0:height, 0:width]
    board = (((xs // cell) + (ys // cell)) % 2 * 200 + 30).astype(np.uint8)
    image = np.stack([board, np.roll(board, cell // 2, axis=1), 255 - board], axis=2)
    ok, png = cv2.imencode(".png", image)
    assert ok
    return png.tobytes()


STILL = parallax.fit(
    np.asarray(cv2.imdecode(np.frombuffer(_checkerboard(), np.uint8), cv2.IMREAD_COLOR), np.uint8)
)


def _change(a: parallax.Image, b: parallax.Image, rows: slice) -> float:
    return float(np.abs(a[rows].astype(np.int16) - b[rows].astype(np.int16)).mean())


@pytest.mark.usefixtures("ffmpeg")
def test_a_parallax_clip_is_a_vertical_video_of_the_asked_length(tmp_path: Path) -> None:
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(parallax.parallax_clip(_checkerboard(), parallax.GradientDepth(), 2.0))

    info = probe(clip)

    assert (info.width, info.height) == (720, 1280)
    assert info.duration_s == pytest.approx(2.0, abs=0.05)
    assert info.fps == pytest.approx(24)


DEPTH = parallax.GradientDepth().depth(STILL)  # bottom near, top far


def test_near_and_far_slide_against_each_other() -> None:
    x0, _ = parallax.pixel_maps(DEPTH, 0.0)
    x1, _ = parallax.pixel_maps(DEPTH, 1.0)
    shift = x1 - x0

    # The middle column, where the push-in moves nothing sideways: far above, near below.
    far, near = float(shift[300, 360]), float(shift[980, 360])

    assert far * near < 0  # opposite ways: the foreground slides against the background
    assert abs(near - far) < 0.1 * 720  # a small move: stretched edges stay unseen


def test_near_grows_more_than_far(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(parallax, "SWAY", 0.0)  # the push-in alone
    x0, y0 = parallax.pixel_maps(DEPTH, 0.0)
    x1, y1 = parallax.pixel_maps(DEPTH, 1.0)
    travel = np.hypot(x1 - x0, y1 - y0)

    # Same distance from the centre: far above it, near below it.
    assert float(travel[980, 100]) > 1.5 * float(travel[300, 100])


def test_the_move_starts_and_ends_gently() -> None:
    images = parallax.frames(STILL, parallax.GradientDepth().depth(STILL), 48)
    middle = len(images) // 2
    whole = slice(0, 1280)

    start = _change(images[0], images[1], whole)
    pace = _change(images[middle], images[middle + 1], whole)
    end = _change(images[-2], images[-1], whole)

    assert start < pace and end < pace


def test_a_flat_depth_is_a_plain_push_in() -> None:
    flat = np.full(STILL.shape[:2], 0.5, dtype=np.float32)
    first, *_, last = parallax.frames(STILL, flat, 12)

    # No depth, no drift: the left and right halves change alike.
    left, right = last[:, :360], last[:, 360:]
    assert (
        abs(
            _change(first[:, :360], left, slice(0, 1280))
            - _change(first[:, 360:], right, slice(0, 1280))
        )
        < 2
    )


def test_a_broken_frame_is_refused() -> None:
    with pytest.raises(MediaError, match="not an image"):
        parallax.parallax_clip(b"not a png", parallax.GradientDepth(), 1.0)


# --- the depth model --------------------------------------------------------------------


class FakeSession:
    """onnxruntime's InferenceSession, answering "the lower half is near"."""

    def __init__(self) -> None:
        self.fed: list[Any] = []

    def get_inputs(self) -> list[Any]:
        return [type("Input", (), {"name": "pixel_values"})()]

    def run(self, _outputs: None, feed: dict[str, Any]) -> list[Any]:
        batch = feed["pixel_values"]
        self.fed.append(batch)
        height, width = batch.shape[2:]
        out = np.zeros((1, height, width), dtype=np.float32)
        out[:, height // 2 :, :] = 7.0  # relative inverse depth: larger is nearer
        return [out]


def test_the_model_gets_imagenet_pixels_in_14_pixel_patches() -> None:
    session = FakeSession()

    depth = parallax.OnnxDepth(session=session).depth(STILL)

    (batch,) = session.fed
    assert batch.shape[:2] == (1, 3)
    height, width = batch.shape[2:]
    assert height % 14 == 0 and width % 14 == 0
    assert min(height, width) == pytest.approx(518, abs=7)
    assert batch.dtype == np.float32 and -3 < batch.min() < 0 < batch.max() < 3
    assert depth.shape == STILL.shape[:2]
    assert float(depth.min()) == 0.0 and float(depth.max()) == 1.0
    assert depth[1200].mean() > depth[100].mean()  # nearer stays larger


def test_the_model_is_downloaded_once(tmp_path: Path) -> None:
    fetched: list[str] = []

    def fetch(url: str, target: Path) -> None:
        fetched.append(url)
        target.write_bytes(b"x" * 2_000_000)

    model = tmp_path / "models" / "depth.onnx"
    for _ in range(2):
        assert parallax.ensure_model(model, "https://example.org/depth.onnx", fetch=fetch) == model

    assert fetched == ["https://example.org/depth.onnx"]
    assert not list(model.parent.glob("*.partial"))


def test_a_download_that_is_not_a_model_leaves_nothing(tmp_path: Path) -> None:
    def fetch(_url: str, target: Path) -> None:
        target.write_bytes(b"<html>Sign in</html>")

    model = tmp_path / "depth.onnx"
    with pytest.raises(MediaError, match="not a model"):
        parallax.ensure_model(model, "https://example.org/depth.onnx", fetch=fetch)

    assert list(tmp_path.iterdir()) == []
