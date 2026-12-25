"""Ken Burns motion: the window stays inside the picture, moves smoothly, alternates."""

from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np
import pytest

from pipeline import motion
from pipeline.media import MediaError

W, H = 1080, 1920
EPS = 1e-6


def _inside(view: motion.Window) -> bool:
    return (
        view.x >= -EPS
        and view.y >= -EPS
        and view.x + view.width <= W + EPS
        and view.y + view.height <= H + EPS
    )


def _soft_still(width: int = 720, height: int = 1280, seed: int = 7) -> motion.Image:
    """Smooth random colour: detail at every scale, no hard edges to alias."""
    noise = np.random.default_rng(seed).integers(0, 256, (height, width, 3), dtype=np.uint8)
    return np.asarray(cv2.GaussianBlur(noise, (0, 0), 4), dtype=np.uint8)


@pytest.mark.parametrize("scene", range(4))
def test_the_window_never_leaves_the_picture(scene: int) -> None:
    move = motion.move_for(scene)

    assert all(_inside(motion.window(move, t, W, H)) for t in np.linspace(0, 1, 101))


def test_push_in_starts_on_the_whole_picture_and_pull_out_ends_there() -> None:
    whole = motion.Window(0.0, 0.0, W, H)

    assert motion.window(motion.move_for(0), 0.0, W, H) == whole
    assert motion.window(motion.move_for(1), 1.0, W, H) == whole


def test_the_closest_window_is_zoomed_by_ZOOM() -> None:
    close = motion.window(motion.move_for(0), 1.0, W, H)

    assert close.width == pytest.approx(W / motion.ZOOM)
    assert close.height == pytest.approx(H / motion.ZOOM)


def test_neighbouring_scenes_move_differently() -> None:
    moves = [motion.move_for(scene) for scene in range(4)]

    assert [m.push_in for m in moves] == [True, False, True, False]
    assert len(set(moves)) == 4
    assert motion.move_for(4) == moves[0]


@pytest.mark.parametrize("scene", [0, 2])
def test_the_drift_rises_and_goes_to_the_scenes_side(scene: int) -> None:
    move = motion.move_for(scene)
    close = motion.window(move, 1.0, W, H)
    centre_x, centre_y = close.x + close.width / 2, close.y + close.height / 2

    assert centre_y < H / 2  # towards the upper two thirds, where the subject is
    assert (centre_x - W / 2) * move.side > 0


@pytest.mark.parametrize("scene", range(4))
def test_the_move_is_smooth_and_never_stops(scene: int) -> None:
    move, count = motion.move_for(scene), 150  # a 5 s scene at 30 fps
    views = [motion.window(move, n / (count - 1), W, H) for n in range(count)]
    steps = [
        max(abs(b.x - a.x), abs(b.y - a.y), abs(b.width - a.width)) for a, b in pairwise(views)
    ]

    assert max(steps) < 1.5  # px per frame: no jumps
    assert min(steps) > 0.1  # the picture is always moving


def test_frames_have_the_output_size_and_count() -> None:
    frames = list(motion.scene_frames(_soft_still(), motion.move_for(0), 5, W, H))

    assert len(frames) == 5
    assert all(f.shape == (H, W, 3) and f.dtype == np.uint8 for f in frames)


@pytest.mark.parametrize(("width", "height"), [(720, 1280), (900, 1280), (720, 1400)])
def test_a_push_in_starts_on_the_still_fitted_like_before(width: int, height: int) -> None:
    """At the start the frame is the still scaled to cover 1080x1920, middle kept."""
    still = _soft_still(width, height)
    first = next(motion.scene_frames(still, motion.move_for(0), 2, W, H))
    fit = max(W / width, H / height)
    size = (round(width * fit), round(height * fit))
    big = cv2.resize(still, size, interpolation=cv2.INTER_CUBIC)
    top, left = (big.shape[0] - H) // 2, (big.shape[1] - W) // 2
    expected = big[top : top + H, left : left + W]

    assert np.abs(first.astype(int) - expected.astype(int)).mean() < 2.0


def test_a_push_in_ends_inside_the_picture() -> None:
    """A thin red rim around the still: on screen at the start, cropped away at the end
    (the side the window drifts away from keeps the least margin: about 10 px)."""
    still = np.full((1280, 720, 3), 128, dtype=np.uint8)
    for rim in (still[:3], still[-3:], still[:, :3], still[:, -3:]):
        rim[...] = (255, 0, 0)
    first, *_, last = motion.scene_frames(still, motion.move_for(0), 30, W, H)

    def red(frame: motion.Image) -> int:
        return int(((frame[..., 0] > 200) & (frame[..., 1] < 60)).sum())

    assert red(first) > 10_000
    assert red(last) == 0


def test_a_still_larger_than_the_screen_is_shrunk_by_area_averaging() -> None:
    still = _soft_still(2160, 3840)
    first = next(motion.scene_frames(still, motion.move_for(0), 2, W, H))
    expected = cv2.resize(still, (W, H), interpolation=cv2.INTER_AREA)

    assert np.abs(first.astype(int) - expected.astype(int)).mean() < 2.0


def test_stills_load_as_rgb_even_from_a_cyrillic_path(tmp_path: Path) -> None:
    still = np.zeros((16, 9, 3), dtype=np.uint8)
    still[..., 2] = 255  # blue in RGB
    path = tmp_path / "кадр.png"
    ok, png = cv2.imencode(".png", cv2.cvtColor(still, cv2.COLOR_RGB2BGR))
    assert ok
    path.write_bytes(png.tobytes())

    loaded = motion.load_still(path)

    assert loaded.shape == (16, 9, 3)
    assert loaded[0, 0].tolist() == [0, 0, 255]


def test_an_unreadable_still_is_a_media_error(tmp_path: Path) -> None:
    path = tmp_path / "scene_03.png"
    path.write_bytes(b"not an image")

    with pytest.raises(MediaError, match=r"scene_03\.png is not a readable image"):
        motion.load_still(path)
