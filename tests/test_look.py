"""The vhs look: per-video settings, glitch timing, the frame filter and the static."""

from itertools import pairwise

import numpy as np
import pytest

from pipeline import look
from pipeline.config import SafeZone

W, H, FPS = 1080, 1920, 30
ZONE = SafeZone(top=240, bottom=480, left=60, right=192)


def _vhs(
    seed: int = 7, windows: list[tuple[int, int]] | None = None, osd_from: int = 0
) -> look.Vhs:
    return look.Vhs(
        look.vhs_settings(seed, H),
        width=W,
        height=H,
        fps=FPS,
        zone=ZONE,
        windows=windows or [],
        seed=seed,
        osd=True,
        osd_from_frame=osd_from,
    )


def _still(value: int = 110) -> look.Image:
    rng = np.random.default_rng(0)
    base = np.full((H, W, 3), value, dtype=np.int16) + rng.integers(-40, 40, (H, W, 3))
    return np.asarray(np.clip(base, 0, 255), dtype=np.uint8)


# --- settings ---------------------------------------------------------------------


def test_the_same_video_always_gets_the_same_look() -> None:
    assert look.vhs_settings(42, H) == look.vhs_settings(42, H)
    assert look.video_seed("analog-horror", 3) == look.video_seed("analog-horror", 3)


def test_videos_get_different_looks() -> None:
    looks = [look.vhs_settings(look.video_seed("analog-horror", v), H) for v in range(1, 13)]

    assert len({s.date for s in looks}) == 12
    assert len({(s.tint, s.label) for s in looks}) >= 4
    assert len({round(s.grain, 2) for s in looks}) == 12


def test_the_tracking_band_runs_low_in_the_frame() -> None:
    for seed in range(20):
        s = look.vhs_settings(seed, H)
        assert s.band_top >= H - 300 and s.band_top + s.band_height <= H - 120


# --- glitch timing ------------------------------------------------------------------


def test_glitches_can_be_turned_off() -> None:
    assert look.glitch_windows([60, 60, 60], FPS, 1, "off") == []


def test_every_cut_glitches() -> None:
    windows = look.glitch_windows([60, 90, 45], FPS, 1, "cuts")

    assert len(windows) == 2
    for (start, end), cut in zip(windows, (60, 150), strict=True):
        assert start <= cut < end
        assert 4 <= end - start < 9


def test_long_videos_also_glitch_between_cuts_but_never_on_the_hook() -> None:
    counts = [300, 300, 300, 300]  # 40 s, three cuts
    windows = look.glitch_windows(counts, FPS, 5, "cuts_and_random")

    assert len(windows) > 3
    assert windows == sorted(windows)
    assert all(1 <= a < b <= sum(counts) for a, b in windows)


# --- the frame filter ----------------------------------------------------------------


def test_frames_keep_their_size_and_change_visibly() -> None:
    frame = _still()
    out = _vhs()(frame, 10)

    assert out.shape == frame.shape and out.dtype == np.uint8
    assert np.abs(out.astype(int) - frame.astype(int)).mean() > 8


def test_the_filter_is_deterministic() -> None:
    frames = [_still(v) for v in (60, 120, 180)]
    first_filter, again_filter = _vhs(3), _vhs(3)
    first = [first_filter(f, n) for n, f in enumerate(frames)]
    again = [again_filter(f, n) for n, f in enumerate(frames)]

    assert all(np.array_equal(a, b) for a, b in zip(first, again, strict=True))


def test_glitch_frames_jump_far_more_than_ordinary_ones() -> None:
    vhs = _vhs(windows=[(5, 8)])
    frames = [vhs(_still(), n) for n in range(10)]
    jumps = [np.abs(b.astype(int) - a.astype(int)).mean() for a, b in pairwise(frames)]

    assert max(jumps[4:7]) > 2 * max(jumps[:3])


def _bright(frame: look.Image) -> np.ndarray:
    return np.asarray(frame.min(axis=2) > 200)


def test_the_camcorder_text_waits_for_the_hook_and_stays_in_the_safe_zone() -> None:
    dark = np.zeros((H, W, 3), dtype=np.uint8)
    vhs = _vhs(osd_from=30)

    before, after = _bright(vhs(dark, 29)), _bright(vhs(dark, 30))
    above_band = slice(0, look.vhs_settings(7, H).band_top)

    assert before[above_band].sum() == 0
    assert after[above_band].sum() > 200  # label, clock, date
    assert after[: ZONE.top].sum() == 0
    assert after[above_band, : ZONE.left].sum() == 0
    assert after[above_band, W - ZONE.right :].sum() == 0


# --- the static -------------------------------------------------------------------------


def test_static_plays_only_on_glitches_softly_faded() -> None:
    windows = [(30, 36), (90, 95)]
    sound = look.glitch_sound(windows, FPS, 120, seed=1)
    sr = look.SAMPLE_RATE

    assert len(sound) == 4 * sr
    assert np.abs(sound[:sr]).max() == 0  # nothing before the first glitch
    burst = sound[sr : int(1.2 * sr)]
    assert np.abs(burst).max() > 0.3
    assert abs(burst[0]) < 0.01 and abs(sound[int(1.2 * sr) - 1]) < 0.01  # no clicks


def test_static_has_no_harsh_highs() -> None:
    sound = look.glitch_sound([(0, 30)], FPS, 30, seed=2)
    spectrum = np.abs(np.fft.rfft(sound)) ** 2
    freqs = np.fft.rfftfreq(len(sound), 1 / look.SAMPLE_RATE)

    assert spectrum[freqs > 6000].sum() < 0.02 * spectrum.sum()


@pytest.mark.parametrize("seed", [1, 2])
def test_static_differs_between_videos(seed: int) -> None:
    a = look.glitch_sound([(0, 10)], FPS, 10, seed=seed)
    b = look.glitch_sound([(0, 10)], FPS, 10, seed=seed + 10)

    assert not np.allclose(a, b)
