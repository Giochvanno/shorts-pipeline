"""Music under the voice: a track from your library, or a drone made here ($0).

The library is assets/music/: audio files you downloaded plus tracks.yaml saying what
each one is (moods, licence, credit). It never goes to git: most of it is licensed for use
in videos, not for passing the files on. See assets/music/README.md.

A video gets the library track whose moods match the series, rotating by video id so
neighbouring videos sound different. With no matching track, a series may ask for a
generated drone instead: low detuned tones, slow breathing, tape hiss, deterministic per
video. No licence, any platform. It is mood, not music: made for dark series.
"""

import hashlib
import math
import wave
from pathlib import Path
from typing import Literal

import numpy as np
import yaml
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationError, model_validator

MUSIC_DIR = Path(__file__).resolve().parents[1] / "assets" / "music"
MANIFEST = "tracks.yaml"
SAMPLE_RATE = 48_000
DRONE_VERSION = 1  # bump when the drone's sound changes, so cached videos are rebuilt

Licence = Literal["youtube-audio-library", "cc-by", "cc0", "own"]


class MusicError(Exception):
    """The library is unusable: a bad tracks.yaml or a file it names is missing."""


class Track(BaseModel):
    model_config = ConfigDict(extra="forbid")

    file: str = Field(min_length=1)
    moods: list[str] = Field(min_length=1)
    licence: Licence
    credit: str = ""  # cc-by: the line that goes into the video description
    _path: Path | None = PrivateAttr(default=None)  # filled in by load_library

    @property
    def path(self) -> Path:
        if self._path is None:
            raise MusicError(f"{self.file}: not loaded from a library")
        return self._path

    @model_validator(mode="after")
    def _cc_by_needs_credit(self) -> "Track":
        if self.licence == "cc-by" and not self.credit.strip():
            raise ValueError(f"{self.file}: a cc-by track needs its credit line")
        return self

    @property
    def platforms(self) -> str:
        """Where the licence lets the video go."""
        return "YouTube only" if self.licence == "youtube-audio-library" else "any platform"

    def note(self) -> str:
        line = f"music: {self.file} ({self.licence}, {self.platforms})"
        if self.credit:
            line += f"; put in the description: {self.credit}"
        return line


class _Manifest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tracks: list[Track] = Field(default_factory=list)


def load_library(directory: Path = MUSIC_DIR) -> list[Track]:
    """The tracks in tracks.yaml, each checked to exist. No manifest: an empty library."""
    manifest = directory / MANIFEST
    if not manifest.exists():
        return []
    try:
        data = yaml.safe_load(manifest.read_text(encoding="utf-8")) or {}
        tracks = _Manifest.model_validate(data).tracks
    except (yaml.YAMLError, ValidationError) as e:
        raise MusicError(f"{manifest}: {e}") from e
    for track in tracks:
        path = directory / track.file
        if not path.is_file():
            raise MusicError(f"{manifest}: {track.file} is listed but not in {directory}")
        track._path = path
    return tracks


def choose_track(library: list[Track], moods: list[str], video_id: int) -> Track | None:
    """A track sharing a mood with the series; neighbouring videos get different ones."""
    wanted = {m.lower() for m in moods}
    fitting = sorted(
        (t for t in library if wanted & {m.lower() for m in t.moods}), key=lambda t: t.file
    )
    return fitting[video_id % len(fitting)] if fitting else None


# --- the generated drone -----------------------------------------------------------

ROOTS_HZ = (41.2, 43.65, 46.25, 49.0, 51.9, 55.0)  # E1 to A1: felt more than heard


def drone_seed(series_id: str, video_id: int) -> int:
    digest = hashlib.sha256(f"{series_id}/{video_id}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def _shaped_noise(
    rng: np.random.Generator, n: int, low_hz: float, high_hz: float
) -> NDArray[np.float64]:
    """White noise kept between two frequencies (shaped in the frequency domain: fast)."""
    spectrum = np.fft.rfft(rng.standard_normal(n))
    freqs = np.fft.rfftfreq(n, 1 / SAMPLE_RATE)
    gain = 1 / np.sqrt(1 + (freqs / high_hz) ** 4) * (1 - 1 / np.sqrt(1 + (freqs / low_hz) ** 4))
    shaped = np.fft.irfft(spectrum * gain, n)
    return np.asarray(shaped / (np.abs(shaped).max() or 1.0), dtype=np.float64)


def drone(duration_s: float, seed: int, moods: list[str]) -> NDArray[np.float32]:
    """Mono float samples at SAMPLE_RATE. "tense" adds a faint trembling high tone,
    "ambient" softens the hiss; the root note and drift come from the seed."""
    rng = np.random.default_rng(seed)
    n = max(int(duration_s * SAMPLE_RATE), 1)
    t = np.arange(n) / SAMPLE_RATE
    root = ROOTS_HZ[seed % len(ROOTS_HZ)]
    wanted = {m.lower() for m in moods}

    # Detuned partials beat slowly against each other: the unease of the genre.
    partials = [(1.0, 1.0), (1.006, 0.8), (1.5, 0.35), (2.012, 0.3), (2.97, 0.12)]
    tone = np.zeros(n)
    for ratio, amp in partials:
        tone += amp * np.sin(2 * math.pi * root * ratio * t + rng.uniform(0, 2 * math.pi))
    breathing = 0.75 + 0.25 * np.sin(2 * math.pi * rng.uniform(0.05, 0.09) * t)
    bed = tone / sum(amp for _, amp in partials) * breathing

    hiss = _shaped_noise(rng, n, 2_000, 9_000) * (0.04 if "ambient" in wanted else 0.09)
    rumble = _shaped_noise(rng, n, 20, 120) * 0.25
    mix = 0.7 * bed + hiss + rumble
    if "tense" in wanted:
        high = root * 16 * 2 ** (6 / 12)  # a tritone, four octaves up
        tremolo = 0.5 + 0.5 * np.sin(2 * math.pi * 5.5 * t)
        mix += 0.05 * np.sin(2 * math.pi * high * t) * tremolo

    fade = min(1.5, duration_s / 4)
    ramp = np.clip(np.minimum(t, duration_s - t) / fade, 0, 1) if fade > 0 else 1.0
    mix *= ramp
    peak = np.abs(mix).max() or 1.0
    return np.asarray(mix / peak * 0.5, dtype=np.float32)  # -6 dBFS; render sets loudness


def write_wav(samples: NDArray[np.float32], path: Path) -> Path:
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(SAMPLE_RATE)
        out.writeframes(pcm.tobytes())
    return path
