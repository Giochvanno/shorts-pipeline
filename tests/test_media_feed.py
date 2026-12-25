"""FFmpeg fed through stdin, and loudness measurement, with real FFmpeg."""

import subprocess
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from pipeline.media import MediaError, measure_loudness, probe, run_ffmpeg

pytestmark = pytest.mark.usefixtures("ffmpeg")

W, H, FPS = 64, 32, 10
RAW = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-framerate", str(FPS)]


def _frames(count: int) -> Iterator[bytes]:
    for n in range(count):
        yield bytes([n * 8 % 256]) * (W * H * 3)


def test_fed_frames_become_a_video_of_exactly_that_length(tmp_path: Path) -> None:
    out = tmp_path / "out.mp4"

    run_ffmpeg([*RAW, "-i", "-", "-pix_fmt", "yuv420p", str(out)], feed=_frames(25))

    assert probe(out).duration_s == pytest.approx(2.5, abs=0.05)


def test_a_failing_feed_stops_ffmpeg_and_raises_its_own_error(tmp_path: Path) -> None:
    def broken() -> Iterator[bytes]:
        yield from _frames(3)
        raise MediaError("scene_02.png is not a readable image")

    with pytest.raises(MediaError, match="scene_02"):
        run_ffmpeg([*RAW, "-i", "-", str(tmp_path / "out.mp4")], feed=broken())


def test_ffmpeg_failing_while_fed_is_reported_not_hung(tmp_path: Path) -> None:
    started = time.monotonic()
    with pytest.raises(MediaError, match="ffmpeg failed"):
        run_ffmpeg([*RAW, "-i", "-", "-vf", "no_such_filter", str(tmp_path / "o.mp4")],
                   feed=_frames(1000))  # fmt: skip

    assert time.monotonic() - started < 30


def test_a_feed_slower_than_the_timeout_is_stopped(tmp_path: Path) -> None:
    def slow() -> Iterator[bytes]:
        for frame in _frames(100):
            time.sleep(0.1)
            yield frame

    with pytest.raises(MediaError, match="timed out"):
        run_ffmpeg([*RAW, "-i", "-", str(tmp_path / "out.mp4")], feed=slow(), timeout_s=0.5)


def _tone(path: Path, volume: float) -> Path:
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=f=440:d=3",
         "-af", f"volume={volume}", str(path)],
        check=True,
    )  # fmt: skip
    return path


def test_loudness_follows_the_signal_level(tmp_path: Path) -> None:
    loud = measure_loudness(_tone(tmp_path / "loud.wav", 1.0))
    quiet = measure_loudness(_tone(tmp_path / "quiet.wav", 0.1))

    assert loud is not None and quiet is not None
    assert loud.integrated_lufs - quiet.integrated_lufs == pytest.approx(20, abs=0.5)
    assert loud.true_peak_db > quiet.true_peak_db


def test_silence_has_no_loudness_to_normalise(tmp_path: Path) -> None:
    assert measure_loudness(_tone(tmp_path / "silent.wav", 0.0)) is None
