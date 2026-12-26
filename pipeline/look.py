"""Looks: how a series' frames look on top of the camera move. Code only, $0.

vhs: old tape. Washed-out colour, tape softness, colour bleed and red/blue drift, scan
lines, grain, flicker, a tracking band, glitches on the cuts (and a few in between) with
a quiet burst of static, and the camcorder's on-screen text (label, clock, date).

Every video draws its own settings from its seed: tint, grain, drift, flicker, where the
tracking band runs, the label, the date and the clock. The style stays recognisable and no
two videos look the same. The same video always gets the same look (cache, re-renders).

Frames are processed at half size (tape resolution, and four times cheaper), then scaled
up once; scan lines and vignette are one precomputed multiply at full size.
"""

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import accumulate
from typing import Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from pipeline.config import SafeZone

LOOK_VERSION = 1  # bump when a look's output changes, so cached videos are rebuilt
SAMPLE_RATE = 48_000

Image = NDArray[np.uint8]  # H x W x 3, RGB
Glitches = Literal["off", "cuts", "cuts_and_random"]

LABELS = ("PLAY", "REC", "PLAY", "CAM 2", "PLAY", "REC")
MONTHS = ("JAN.", "FEB.", "MAR.", "APR.", "MAY", "JUN.", "JUL.", "AUG.", "SEP.", "OCT.",
          "NOV.", "DEC.")  # fmt: skip
TINTS = (
    (1.00, 1.04, 0.94),  # green cast
    (0.96, 1.00, 1.05),  # cold blue
    (1.05, 1.00, 0.90),  # yellowed tape
)


def video_seed(series_id: str, video_id: int) -> int:
    digest = hashlib.sha256(f"look/{series_id}/{video_id}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


@dataclass(frozen=True, slots=True)
class VhsSettings:
    saturation: float
    gamma: float
    tint: tuple[float, float, float]
    grain: float  # noise sigma, in 8-bit levels
    drift_px: int  # red/blue drift at half size
    flicker: float  # brightness jitter, as a share
    band_top: int  # tracking band, full-size px from the top
    band_height: int
    label: str
    date: str
    clock_s: int  # seconds after midnight at the first frame


def vhs_settings(seed: int, height: int) -> VhsSettings:
    rng = np.random.default_rng(seed)
    band_height = int(rng.integers(50, 90))
    return VhsSettings(
        saturation=float(rng.uniform(0.45, 0.65)),
        gamma=float(rng.uniform(1.25, 1.5)),
        tint=TINTS[int(rng.integers(len(TINTS)))],
        grain=float(rng.uniform(5.0, 8.5)),
        drift_px=int(rng.integers(1, 3)),
        flicker=float(rng.uniform(0.008, 0.02)),
        # Low in the frame, as on a real deck: under the captions, mostly under the
        # Shorts player's own buttons.
        band_top=int(rng.integers(height - 300, height - 120 - band_height)),
        band_height=band_height,
        label=LABELS[int(rng.integers(len(LABELS)))],
        date=f"{MONTHS[int(rng.integers(12))]} {int(rng.integers(1, 29)):02d} "
        f"{int(rng.integers(1987, 2005))}",
        clock_s=int(rng.integers(1 * 3600, 4 * 3600)),
    )


def glitch_windows(
    counts: Sequence[int], fps: int, seed: int, glitches: Glitches
) -> list[tuple[int, int]]:
    """Frame ranges [start, end) that glitch: one on each cut, plus about one every ten
    seconds in between for cuts_and_random. Never on the first frames (the hook)."""
    if glitches == "off":
        return []
    rng = np.random.default_rng(seed + 1)
    total = sum(counts)
    windows: list[tuple[int, int]] = []
    for cut in list(accumulate(counts))[:-1]:
        start = max(cut - 2, 1)
        windows.append((start, min(start + int(rng.integers(4, 9)), total)))
    if glitches == "cuts_and_random":
        for _ in range(int(total / fps / 10)):
            start = int(rng.integers(fps, max(total - fps, fps + 1)))
            if all(abs(start - a) > fps for a, _ in windows):
                windows.append((start, min(start + int(rng.integers(3, 6)), total)))
    return sorted(windows)


class Vhs:
    """Applies the vhs look frame by frame; frames must come in order (grain, clock)."""

    def __init__(
        self,
        settings: VhsSettings,
        *,
        width: int,
        height: int,
        fps: int,
        zone: SafeZone,
        windows: Sequence[tuple[int, int]],
        seed: int,
        osd: bool,
        osd_from_frame: int,
    ) -> None:
        self.s = settings
        self.width, self.height, self.fps = width, height, fps
        self.zone = zone
        self.windows = list(windows)
        self.osd = osd
        self.osd_from = osd_from_frame
        self._rng = np.random.default_rng(seed + 2)
        self._grain: NDArray[np.int16] | None = None
        self._mask = _scan_and_vignette(width, height)

    def glitching(self, n: int) -> bool:
        return any(a <= n < b for a, b in self.windows)

    def __call__(self, frame: Image, n: int) -> Image:
        s, rng = self.s, self._rng
        w2, h2 = self.width // 2, self.height // 2
        small: Image = np.asarray(
            cv2.resize(frame, (w2, h2), interpolation=cv2.INTER_AREA), dtype=np.uint8
        )
        grey = cv2.cvtColor(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
        small = np.asarray(
            cv2.addWeighted(small, s.saturation, grey, 1 - s.saturation, 0), dtype=np.uint8
        )
        glitch = self.glitching(n)
        brightness = 1 + float(rng.normal(0, s.flicker))
        if glitch:
            brightness *= float(rng.uniform(0.75, 1.25))
        small = np.asarray(cv2.LUT(small, _grade_lut(s.gamma, s.tint, brightness)), dtype=np.uint8)
        small = _bleed(small, s.drift_px + (5 if glitch else 0))
        if glitch:
            small = _slices(small, rng)
        small = self._tracking(small, n)
        small = self._add_grain(small, n)
        big = cv2.resize(small, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        out: Image = np.asarray(cv2.multiply(big, self._mask, scale=1 / 255), dtype=np.uint8)
        if self.osd and n >= self.osd_from:
            out = self._draw_osd(out, n)
        return np.asarray(out, dtype=np.uint8)

    def _tracking(self, small: Image, n: int) -> Image:
        top, height = self.s.band_top // 2, self.s.band_height // 2
        out = small.copy()
        t = n / self.fps
        for row in range(top, min(top + height, small.shape[0])):
            dx = int(4 * math.sin(row * 0.5 + t * 9) + self._rng.integers(-2, 3))
            out[row] = np.roll(small[row], dx, axis=0)
        bright = self._rng.integers(top, top + height, 3)
        out[bright] = cv2.add(out[bright], np.full_like(out[bright], 70))
        return out

    def _add_grain(self, small: Image, n: int) -> Image:
        if self._grain is None or n % 2 == 0:  # a new grain every other frame: tape speed
            noise = self._rng.standard_normal(small.shape[:2], dtype=np.float32) * self.s.grain
            self._grain = noise.astype(np.int16)
        grained = small.astype(np.int16) + self._grain[..., None]
        return np.asarray(np.clip(grained, 0, 255), dtype=np.uint8)

    def _draw_osd(self, frame: Image, n: int) -> Image:
        """Camcorder text in the top corners, inside the safe zone: after the hook (the
        hook may sit up top) and under the captions (drawn later, by FFmpeg)."""
        font, scale, thick = cv2.FONT_HERSHEY_DUPLEX, 1.5, 3
        y0 = self.zone.top + 70
        left = self.zone.left + 40
        right = self.width - self.zone.right - 40
        ink = (235, 235, 235)

        def put(text: str, x: int, y: int) -> None:
            cv2.putText(frame, text, (x + 3, y + 3), font, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
            cv2.putText(frame, text, (x, y), font, scale, ink, thick, cv2.LINE_AA)

        t = n / self.fps
        label = self.s.label
        if int(t * 2) % 2 == 0:  # the mark blinks twice a second
            if label == "REC":
                cv2.circle(frame, (left + 18, y0 - 18), 16, (220, 40, 40), -1, cv2.LINE_AA)
            else:
                tri = np.array([[left, y0 - 38], [left, y0], [left + 34, y0 - 19]])
                cv2.fillPoly(frame, [tri], ink, cv2.LINE_AA)
        put(label, left + 56, y0)
        clock = self.s.clock_s + int(t)
        hours, rest = divmod(clock, 3600)
        stamp = f"AM {hours}:{rest // 60:02d}:{rest % 60:02d}"
        for text, y in ((stamp, y0), (self.s.date, y0 + 52)):
            (tw, _), _ = cv2.getTextSize(text, font, scale, thick)
            put(text, right - tw, y)
        return frame


def _scan_and_vignette(width: int, height: int) -> Image:
    rows = np.where((np.arange(height) // 2) % 2 == 0, 1.0, 0.88)[:, None]
    yy, xx = np.mgrid[0:height, 0:width]
    r2 = ((xx - width / 2) / (width / 2)) ** 2 + ((yy - height / 2) / (height / 2)) ** 2
    vignette = np.clip(1 - 0.275 * r2, 0.35, 1)
    mask = np.repeat((rows * vignette * 255)[..., None], 3, axis=2)
    return np.asarray(np.round(mask), dtype=np.uint8)


def _grade_lut(gamma: float, tint: tuple[float, float, float], brightness: float) -> Image:
    """Lifted blacks, softer whites, darker mids, the tape's tint and this frame's flicker."""
    x = np.arange(256, dtype=np.float32) / 255
    curve = (0.06 + 0.88 * x) ** gamma * brightness
    channels = [np.clip(curve * gain * 255, 0, 255) for gain in tint]
    return np.asarray(np.stack(channels, axis=1)[:, None, :], dtype=np.uint8)


def _bleed(small: Image, drift: int) -> Image:
    """Colour smears sideways and red and blue drift apart: what tape does to chroma."""
    ycc = cv2.cvtColor(small, cv2.COLOR_RGB2YCrCb)
    ycc[..., 1] = cv2.blur(ycc[..., 1], (11, 1))
    ycc[..., 2] = cv2.blur(ycc[..., 2], (11, 1))
    out = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)
    out[..., 0] = np.roll(out[..., 0], drift, axis=1)
    out[..., 2] = np.roll(out[..., 2], -drift, axis=1)
    return np.asarray(out, dtype=np.uint8)


def _slices(small: Image, rng: np.random.Generator) -> Image:
    out = small.copy()
    height = small.shape[0]
    for _ in range(int(rng.integers(5, 11))):
        top = int(rng.integers(0, height - 40))
        size = int(rng.integers(6, 45))
        out[top : top + size] = np.roll(small[top : top + size], int(rng.integers(-70, 70)), axis=1)
    return out


def glitch_sound(
    windows: Sequence[tuple[int, int]], fps: int, total_frames: int, seed: int
) -> NDArray[np.float32]:
    """Mono samples: silence, and a short burst of static on each glitch. Band-limited
    (no harsh highs), faded at both ends (no clicks); its level is set by the render."""
    rng = np.random.default_rng(seed + 3)
    n = int(total_frames / fps * SAMPLE_RATE)
    out = np.zeros(n, dtype=np.float32)
    for start, end in windows:
        a = int(start / fps * SAMPLE_RATE)
        b = min(int(end / fps * SAMPLE_RATE), n)
        if b - a < 64:
            continue
        spectrum = np.fft.rfft(rng.standard_normal(b - a))
        freqs = np.fft.rfftfreq(b - a, 1 / SAMPLE_RATE)
        band = (freqs > 300) & (freqs < 4500)
        burst = np.fft.irfft(spectrum * band, b - a)
        fade = min(int(0.015 * SAMPLE_RATE), (b - a) // 2)
        ramp = np.ones(b - a)
        ramp[:fade] = np.linspace(0, 1, fade)
        ramp[-fade:] = np.linspace(1, 0, fade)
        burst *= ramp / (np.abs(burst).max() or 1.0)
        out[a:b] = 0.5 * burst
    return out
