"""Thin, testable wrappers around FFmpeg and ffprobe.

FFmpeg is called with an argument list (never a shell string), so paths with
spaces or Cyrillic letters on Windows need no quoting.
"""

import contextlib
import functools
import json
import math
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Buffer, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class MediaError(Exception):
    """FFmpeg/ffprobe is missing or failed."""


@dataclass(frozen=True, slots=True)
class MediaInfo:
    duration_s: float
    width: int | None
    height: int | None
    fps: float | None
    video_codec: str | None
    pix_fmt: str | None
    audio_codec: str | None
    sample_rate: int | None
    channels: int | None


def find_tool(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise MediaError(f"{name} not found in PATH: install FFmpeg (it ships ffprobe too)")
    return path


def run_ffmpeg(
    args: Sequence[str],
    *,
    cwd: Path | None = None,
    timeout_s: float = 600,
    feed: Iterable[Buffer] | None = None,
) -> None:
    """Run FFmpeg; `feed` streams raw input to its stdin (`-i -`), chunk by chunk.

    A feed is never held in memory whole: a 45 s render pipes about 8 GB of frames.
    """
    # -xerror: stop at the first decode error. Without it, a broken looped image makes
    # FFmpeg retry forever and the run hangs until the timeout.
    if feed is not None:
        _run_fed(
            [find_tool("ffmpeg"), "-hide_banner", "-loglevel", "error", "-xerror", "-y", *args],
            feed,
            cwd=cwd,
            timeout_s=timeout_s,
        )
        return
    command = [
        find_tool("ffmpeg"), "-hide_banner", "-nostdin", "-loglevel", "error", "-xerror", "-y",
        *args,
    ]  # fmt: skip
    try:
        result = subprocess.run(
            command,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as e:
        raise MediaError(f"ffmpeg timed out after {timeout_s:.0f} s") from e
    if result.returncode != 0:
        tail = "\n".join(result.stderr.strip().splitlines()[-8:])
        raise MediaError(f"ffmpeg failed (exit {result.returncode}):\n{tail}")


def _run_fed(
    command: list[str], feed: Iterable[Buffer], *, cwd: Path | None, timeout_s: float
) -> None:
    deadline = time.monotonic() + timeout_s
    # stderr goes to a file, not a pipe: a full pipe nobody reads would stall FFmpeg.
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(
            command, cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors
        )
        assert process.stdin is not None
        try:
            try:
                for chunk in feed:
                    if time.monotonic() > deadline:
                        raise MediaError(f"ffmpeg timed out after {timeout_s:.0f} s")
                    process.stdin.write(chunk)
            except BrokenPipeError:
                pass  # FFmpeg stopped reading: its exit code and stderr say why
            finally:
                with contextlib.suppress(OSError):
                    process.stdin.close()
            process.wait(timeout=max(1.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired as e:
            process.kill()
            process.wait()
            raise MediaError(f"ffmpeg timed out after {timeout_s:.0f} s") from e
        except BaseException:
            # A failing feed (an unreadable frame) or a timeout: never leave FFmpeg behind.
            process.kill()
            process.wait()
            raise
        errors.seek(0)
        stderr = errors.read().decode("utf-8", errors="replace")
    if process.returncode != 0:
        tail = "\n".join(stderr.strip().splitlines()[-8:])
        raise MediaError(f"ffmpeg failed (exit {process.returncode}):\n{tail}")


SILENCE_LUFS = -70.0  # the gate EBU R128 measures above: anything quieter is silence


@dataclass(frozen=True, slots=True)
class Loudness:
    """EBU R128 measurement of a whole file (what FFmpeg's loudnorm filter reports)."""

    integrated_lufs: float
    true_peak_db: float


def measure_loudness(path: Path) -> Loudness | None:
    """Integrated loudness and true peak; None for silence (nothing to normalise)."""
    command = [
        find_tool("ffmpeg"), "-hide_banner", "-nostdin", "-nostats", "-i", str(path),
        "-vn", "-af", "loudnorm=print_format=json", "-f", "null", "-",
    ]  # fmt: skip
    try:
        result = subprocess.run(
            command, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120,
            check=False,
        )  # fmt: skip
    except subprocess.TimeoutExpired as e:
        raise MediaError(f"ffmpeg timed out measuring {path.name}") from e
    if result.returncode != 0:
        detail = result.stderr.strip().splitlines()[-1:]
        raise MediaError(f"ffmpeg could not measure {path.name}: {' '.join(detail)}")
    found = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", result.stderr)
    if found is None:
        raise MediaError(f"ffmpeg printed no loudness for {path.name}")
    data = json.loads(found.group(0))
    integrated, peak = float(data["input_i"]), float(data["input_tp"])  # "-inf" for silence
    if not (math.isfinite(integrated) and math.isfinite(peak)) or integrated < SILENCE_LUFS:
        return None
    return Loudness(integrated, peak)


def _rate(value: str | None) -> float | None:
    if not value or value == "0/0":
        return None
    num, _, den = value.partition("/")
    return float(num) / float(den or 1)


def probe(path: Path) -> MediaInfo:
    command = [
        find_tool("ffprobe"),
        "-v", "error",
        "-print_format", "json",
        "-show_format", "-show_streams",
        str(path),
    ]  # fmt: skip
    result = subprocess.run(
        command, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60, check=False
    )
    if result.returncode != 0:
        raise MediaError(f"ffprobe failed for {path}: {result.stderr.strip()}")
    data: dict[str, Any] = json.loads(result.stdout)
    streams: list[dict[str, Any]] = data.get("streams", [])
    video: dict[str, Any] = next((s for s in streams if s.get("codec_type") == "video"), {})
    audio: dict[str, Any] = next((s for s in streams if s.get("codec_type") == "audio"), {})
    return MediaInfo(
        duration_s=float(data.get("format", {}).get("duration") or 0.0),  # images have none
        width=video.get("width"),
        height=video.get("height"),
        fps=_rate(video.get("r_frame_rate")),
        video_codec=video.get("codec_name"),
        pix_fmt=video.get("pix_fmt"),
        audio_codec=audio.get("codec_name"),
        sample_rate=int(audio["sample_rate"]) if "sample_rate" in audio else None,
        channels=audio.get("channels"),
    )


def check_image(path: Path) -> None:
    """Fail fast on an unreadable image instead of letting the render choke on it."""
    try:
        info = probe(path)
    except (MediaError, KeyError, ValueError) as e:
        raise MediaError(f"{path.name} is not a readable image: {e}") from e
    if not info.width or not info.height:
        raise MediaError(f"{path.name} is not a readable image")


def decode_pcm16(path: Path, *, sample_rate: int) -> bytes:
    """Any audio FFmpeg can read -> raw 16-bit little-endian mono PCM at `sample_rate`.

    Used to feed speech recognition, so the whole project decodes audio one way.
    """
    command = [
        find_tool("ffmpeg"), "-hide_banner", "-nostdin", "-loglevel", "error",
        "-i", str(path), "-f", "s16le", "-ac", "1", "-ar", str(sample_rate), "-",
    ]  # fmt: skip
    try:
        result = subprocess.run(
            command, stdin=subprocess.DEVNULL, capture_output=True, timeout=120, check=False
        )
    except subprocess.TimeoutExpired as e:
        raise MediaError(f"ffmpeg timed out decoding {path.name}") from e
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace").strip().splitlines()[-1:]
        raise MediaError(f"ffmpeg could not decode {path.name}: {' '.join(detail)}")
    return result.stdout


@functools.cache
def has_filter(name: str) -> bool:
    """Whether this FFmpeg build has a filter (e.g. `ass` needs FFmpeg built with libass)."""
    result = subprocess.run(
        [find_tool("ffmpeg"), "-hide_banner", "-nostdin", "-filters"],
        stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=30, check=False,
    )  # fmt: skip
    return any(line.split()[1:2] == [name] for line in result.stdout.splitlines())
