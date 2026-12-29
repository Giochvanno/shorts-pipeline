"""Sound for drawn videos, synthesized here ($0, no licence): knocks, creaks, a phone's buzz,
a message tone, the sting of a scare. Ported from lab/drawn-demo/sound.py.

Each sound is a short array at 48 kHz built from damped sines (wood, metal), shaped noise
(breath, scrapes) and pitch drops (impacts). Filters work in the frequency domain with
numpy alone; a resonance is a convolution with a decaying sine, so it rings after its
impulse and never before. Every sound takes a seed: the same video sounds the same.

`track` lays sounds out on the video's timeline as one stereo bed; the render mixes it with
the voice and the music.
"""

import math
import wave
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

SR = 48_000
Mono = npt.NDArray[np.float64]
Stereo = npt.NDArray[np.float64]  # 2 x n


def _t(seconds: float) -> Mono:
    return np.arange(round(seconds * SR)) / SR


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def _attack(t: Mono, tau: float) -> Mono:
    return 1.0 - np.exp(-t / tau)


def _norm(x: Mono) -> Mono:
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    return x / peak if peak > 0 else x


def _shape(x: Mono, gain: Callable[[Mono], Mono]) -> Mono:
    """x through a filter of this magnitude response (zero phase): for noise and tones."""
    n = len(x)
    size = 1 << max(n - 1, 1).bit_length()
    spectrum = np.fft.rfft(x, size)
    out = np.fft.irfft(spectrum * gain(np.fft.rfftfreq(size, 1 / SR)), size)[:n]
    return np.asarray(out, dtype=np.float64)


def lowpass(x: Mono, hz: float, order: int = 2) -> Mono:
    return _shape(x, lambda f: 1 / np.sqrt(1 + (f / hz) ** (2 * order)))


def highpass(x: Mono, hz: float, order: int = 2) -> Mono:
    return _shape(x, lambda f: 1 / np.sqrt(1 + (hz / np.maximum(f, 1e-6)) ** (2 * order)))


def bandpass(x: Mono, low: float, high: float, order: int = 2) -> Mono:
    return lowpass(highpass(x, low, order), high, order)


def ring(x: Mono, hz: float, q: float) -> Mono:
    """A resonance at hz: each impulse in x rings on, like wood or a floorboard."""
    tau = q / (math.pi * hz)
    t = _t(min(6 * tau, 1.0))
    kernel = np.exp(-t / tau) * np.sin(2 * math.pi * hz * t) / (tau * SR)
    n = len(x) + len(kernel) - 1
    size = 1 << (n - 1).bit_length()
    out = np.fft.irfft(np.fft.rfft(x, size) * np.fft.rfft(kernel, size), size)[: len(x)]
    return np.asarray(out, dtype=np.float64)


def _modes(t: Mono, modes: Sequence[tuple[float, float, float]], rng: np.random.Generator,
           jitter: float = 0.04, attack: float = 0.0006) -> Mono:  # fmt: skip
    """A struck body: decaying sines (hz, decay s, level), each a little off every hit."""
    out = np.zeros_like(t)
    for hz, tau, level in modes:
        hz *= 1 + rng.uniform(-jitter, jitter)
        tau *= 1 + rng.uniform(-0.15, 0.15)
        out += level * np.sin(2 * math.pi * hz * t + rng.uniform(-0.3, 0.3)) * np.exp(-t / tau)
    return out * _attack(t, attack)


def _phase(hz: Mono) -> Mono:
    return np.asarray(2 * math.pi * np.cumsum(hz) / SR, dtype=np.float64)


def _wander(n: int, rate: float, rng: np.random.Generator) -> Mono:
    """A smooth random line in -1..1, a new point `rate` times a second."""
    points = rng.uniform(-1, 1, int(n / SR * rate) + 3)
    pos = np.arange(n) / SR * rate
    i = pos.astype(int)
    w = 0.5 - 0.5 * np.cos(math.pi * (pos - i))
    return np.asarray(points[i] * (1 - w) + points[i + 1] * w, dtype=np.float64)


# ----- the sounds -----


def knock(seed: int, bright: float = 1.0) -> Mono:
    """A knuckle on a wooden door: the door's body, a woody tok, a click."""
    rng = _rng(seed)
    t = _t(0.4)
    body = _modes(t, [(92, 0.05, 1.0), (138, 0.04, 0.8), (205, 0.03, 0.55), (290, 0.022, 0.4)],
                  rng, attack=0.0012)  # fmt: skip
    tok = _modes(t, [(430, 0.018, 0.55), (640, 0.013, 0.45), (910, 0.01, 0.35)], rng,
                 jitter=0.06, attack=0.0004)  # fmt: skip
    burst = rng.standard_normal(len(t)) * np.exp(-t / 0.0018)
    click = ring(burst, 1800 * rng.uniform(0.85, 1.15), 6) + highpass(burst, 4000) * 0.3
    return _norm(_norm(body) + 0.75 * _norm(tok) + 0.45 * bright * _norm(click))


def bang(seed: int) -> Mono:
    """One blow of violent banging: a heavy thud, a slap, the door rattling in its frame."""
    rng = _rng(seed)
    t = _t(0.45)
    body = _modes(t, [(68, 0.11, 1.0), (104, 0.09, 0.85), (150, 0.07, 0.65), (215, 0.05, 0.5)],
                  rng, attack=0.0015)  # fmt: skip
    slap = lowpass(rng.standard_normal(len(t)), 4500) * np.exp(-t / 0.006)
    rattle = np.zeros_like(t)
    for _ in range(int(rng.integers(4, 8))):
        start = int(rng.uniform(0.012, 0.085) * SR)
        rattle[start:] += rng.uniform(0.3, 1.0) * _modes(
            t[: len(t) - start], [(rng.uniform(700, 1500), 0.008, 1.0)], rng, attack=0.0002
        )
    x = 0.75 * _norm(body) + 0.7 * _norm(slap) + 0.3 * _norm(rattle)
    return _norm(np.tanh(3.2 * x))


def footstep(seed: int) -> Mono:
    """A sock on a wooden floor: a soft heel, the toes after it, a brush of fabric."""
    rng = _rng(seed)
    t = _t(0.35)
    n = len(t)
    thud = np.sin(2 * math.pi * rng.uniform(68, 92) * t) * np.exp(-t / 0.028) * _attack(t, 0.003)
    heel = 0.8 * thud + 0.9 * _norm(lowpass(rng.standard_normal(n), 480) * np.exp(-t / 0.02))
    toe = lowpass(rng.standard_normal(n), 700) * np.exp(-t / 0.022) * _attack(t, 0.004)
    delay = int(rng.uniform(0.055, 0.085) * SR)
    toes = np.concatenate([np.zeros(delay), _norm(toe)[: n - delay]]) * rng.uniform(0.3, 0.45)
    brush = bandpass(rng.standard_normal(n), 900, 3500) * _attack(t, 0.02) * np.exp(-t / 0.07)
    return _norm(lowpass(heel + toes + 0.06 * _norm(brush), 1300))


def creak(seed: int, seconds: float = 0.6) -> Mono:
    """A floorboard or a hinge: an uneven train of stick-slip pulses through wood."""
    rng = _rng(seed)
    t = _t(seconds)
    n = len(t)
    p = t / seconds
    rate = (95 + 150 * np.sin(math.pi * p) ** 1.4 + 25 * _wander(n, 9, rng)) * (
        1 + 0.2 * _wander(n, 60, rng)
    )
    cycles = np.cumsum(rate) / SR
    pulses = np.zeros(n)
    hits = np.nonzero(np.diff(np.floor(cycles)) > 0)[0] + 1
    pulses[hits] = (
        rng.uniform(0.4, 1.0, len(hits)) * np.clip(0.6 + 0.6 * _wander(n, 14, rng), 0, 1)[hits]
    )
    wood = sum(
        level * ring(pulses, hz * rng.uniform(0.95, 1.05), q)
        for hz, q, level in ((310, 14, 1.0), (560, 16, 0.8), (870, 18, 0.6), (1320, 20, 0.45))
    )
    envelope = np.sin(math.pi * p) ** 0.6 * _attack(t, 0.02)
    return _norm(lowpass(np.asarray(wood) * envelope, 3500))


def buzz(seed: int, seconds: float = 0.7) -> Mono:
    """A phone vibrating on a soft surface: two pulses of a muffled motor."""
    rng = _rng(seed)
    t = _t(seconds)
    hz = 170 * (1 + rng.uniform(-0.02, 0.02)) * (0.82 + 0.18 * _attack(t, 0.03))
    ph = _phase(hz)
    motor = np.sin(ph) + 0.55 * np.sin(2 * ph + 0.4) + 0.3 * np.sin(3 * ph + 1.3)
    gate = ((t % 0.35) < 0.24).astype(float)  # buzz, pause, buzz
    gate = lowpass(gate, 60)
    return _norm(lowpass(motor, 850) * gate * _attack(t, 0.01))


def message(seed: int) -> Mono:
    """A soft message tone: a short rising pop, not a cartoon bleep."""
    rng = _rng(seed)
    t = _t(0.2)
    hz = 1050 * (1 + rng.uniform(-0.012, 0.012)) * (0.78 + 0.27 * _attack(t, 0.01))
    ph = _phase(hz)
    x = np.sin(ph) * np.exp(-t / 0.04) + 0.25 * np.sin(1.5 * ph + 0.5) * np.exp(-t / 0.022)
    return _norm(lowpass(highpass(x * _attack(t, 0.0025), 300), 5000))


def chain(seed: int, clinks: int = 5) -> Mono:
    """A door chain: a few small inharmonic clinks of metal."""
    rng = _rng(seed)
    t = _t(0.45)
    out = np.zeros_like(t)
    for k, start in enumerate(np.sort(rng.uniform(0.0, 0.16, clinks))):
        i = int(start * SR)
        base = rng.uniform(2600, 3900)
        partials = [(base * r, rng.uniform(0.012, 0.05), w)
                    for r, w in ((1.0, 1.0), (1.47, 0.7), (2.09, 0.55), (2.63, 0.4))]  # fmt: skip
        level = 1.0 if k == 0 else rng.uniform(0.3, 0.85)
        out[i:] += level * _modes(t[: len(t) - i], partials, rng, jitter=0.03, attack=0.00015)
    return _norm(highpass(out, 1500))


def whoosh(seed: int, seconds: float = 0.6) -> Mono:
    """Air past the ear on a fast cut: noise swelling through a sweep, and a low drop."""
    rng = _rng(seed)
    t = _t(seconds)
    air = bandpass(rng.standard_normal(len(t)), 150, 900)
    envelope = _attack(t, 0.035) * np.exp(-t / 0.16)
    sub = np.sin(_phase(35 + 45 * np.exp(-t / 0.08))) * _attack(t, 0.01) * np.exp(-t / 0.18)
    return _norm(0.8 * _norm(air) * envelope + 0.6 * sub)


def heartbeat(seed: int, beats: int = 4, bpm: float = 80) -> Mono:
    """A few beats of a racing heart: lub-dub, low, saturated to carry on a phone speaker."""
    rng = _rng(seed)
    period = 60 / bpm
    t = _t(beats * period + 0.4)
    out = np.zeros_like(t)

    def thump(hz: float, tau: float) -> Mono:
        local = _t(0.4)
        tone = np.sin(_phase(hz * (1 + 0.7 * np.exp(-local / 0.018)))) * np.exp(-local / tau)
        return tone * _attack(local, 0.004)

    for k in range(beats):
        i = int(k * period * SR)
        lub, dub = thump(rng.uniform(50, 56), 0.06), thump(rng.uniform(64, 72), 0.045) * 0.66
        j = i + int(0.28 * SR)
        out[i : i + len(lub)] += lub[: len(out) - i]
        out[j : j + len(dub)] += dub[: max(len(out) - j, 0)]
    return _norm(lowpass(np.tanh(2.0 * _norm(out)), 900))


def sting(seed: int, seconds: float = 1.1) -> Mono:
    """The scare: a dissonant cluster that drops in pitch, a crack of noise, a low impact."""
    rng = _rng(seed)
    t = _t(seconds)
    drop = 2 ** (-(10 / 12) * (1 - np.exp(-t / 0.13)))
    cluster = np.zeros_like(t)
    for k, hz in enumerate((233.1, 246.9, 349.2, 370.0, 466.2, 493.9, 698.5, 740.0, 1174.7)):
        cluster += 0.9**k * np.sign(np.sin(_phase(hz * (1 + rng.uniform(-0.006, 0.006)) * drop)))
    cluster = lowpass(np.tanh(1.8 * _norm(cluster)), 4000)
    envelope = _attack(t, 0.0012) * (0.8 * np.exp(-t / 0.12) + 0.2 * np.exp(-t / 0.45))
    crack = highpass(rng.standard_normal(len(t)), 900) * np.exp(-t / 0.018)
    impact = np.sin(_phase(32 + 110 * np.exp(-t / 0.04))) * np.exp(-t / 0.28) * _attack(t, 0.001)
    return _norm(np.tanh(2.0 * (_norm(cluster) * envelope + 0.8 * _norm(crack) + 0.4 * impact)))


def boom(seed: int, seconds: float = 2.4) -> Mono:
    """A deep sub hit under an ending, felt more than heard."""
    rng = _rng(seed)
    t = _t(seconds)
    tone = np.sin(_phase(28 + 22 * np.exp(-t / 0.35))) * _attack(t, 0.018) * np.exp(-t / 0.85)
    rumble = lowpass(rng.standard_normal(len(t)), 70) * _attack(t, 0.03) * np.exp(-t / 0.5)
    return _norm(lowpass(np.tanh(1.6 * tone) + 0.25 * _norm(rumble), 160))


SOUNDS: dict[str, Callable[[int], Mono]] = {
    "knock": knock,
    "bang": bang,
    "footstep": footstep,
    "creak": creak,
    "buzz": buzz,
    "message": message,
    "chain": chain,
    "whoosh": whoosh,
    "heartbeat": heartbeat,
    "sting": sting,
    "boom": boom,
}
# Peak level of each, under the voice: hits land, the small sounds stay small.
LEVEL_DB: dict[str, float] = {
    "knock": -8, "bang": -6, "footstep": -20, "creak": -14, "buzz": -14, "message": -16,
    "chain": -16, "whoosh": -12, "heartbeat": -10, "sting": -5, "boom": -6,
}  # fmt: skip


@dataclass(frozen=True, slots=True)
class Hit:
    """One sound at a time in the video. pan: -1 left .. 1 right; far: heard through a wall."""

    sound: str
    at_s: float
    pan: float = 0.0
    far: bool = False
    gain_db: float = 0.0


def track(hits: Sequence[Hit], seconds: float, seed: int) -> Stereo:
    """Every hit laid on one stereo bed of the video's length."""
    n = round(seconds * SR)
    bed = np.zeros((2, n))
    for k, hit in enumerate(sorted(hits, key=lambda h: h.at_s)):
        x = SOUNDS[hit.sound]((seed * 1009 + k * 7919) % 2**31)
        if hit.far:  # through a wall: no highs, quieter
            x = _norm(lowpass(x, 700)) * 0.5
        x = x * 10 ** ((LEVEL_DB[hit.sound] + hit.gain_db) / 20)
        start = round(hit.at_s * SR)
        if start >= n:
            continue
        x = x[: n - start]
        angle = (min(max(hit.pan, -1.0), 1.0) + 1) * math.pi / 4
        bed[0, start : start + len(x)] += x * math.cos(angle) * math.sqrt(2)
        bed[1, start : start + len(x)] += x * math.sin(angle) * math.sqrt(2)
    return np.clip(bed, -1.0, 1.0)


def write_stereo(samples: Stereo, path: Path) -> Path:
    """A 16-bit stereo WAV at SR."""
    pcm = (np.clip(samples.T, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as out:
        out.setnchannels(2)
        out.setsampwidth(2)
        out.setframerate(SR)
        out.writeframes(pcm.tobytes())
    return path


def hush(
    samples: npt.NDArray[np.float32], quiet: Sequence[tuple[float, float]]
) -> npt.NDArray[np.float32]:
    """The music with these (start, end) windows silent: it drops out fast and comes back
    slowly, as when something stops it."""
    gain = np.ones(len(samples))
    t = np.arange(len(samples)) / SR
    for start, end in quiet:
        down = np.clip((t - start) / 0.05, 0, 1)
        up = np.clip((t - end) / 0.6, 0, 1)
        gain = np.minimum(gain, np.where(t < end, 1 - down, up))
    return np.asarray(samples * gain, dtype=np.float32)
