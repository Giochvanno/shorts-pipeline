#!/usr/bin/env python3
"""
Procedural soundtrack for "Don't open it" (29.0 s, 48 kHz stereo, 16-bit).

Everything is synthesized with numpy/scipy. One function per kind of sound,
then a timeline that places them per cues.md, a convolution reverb for the
in-flat sounds, ducking / hard-cut / fade automation, loudness normalisation
to -16 LUFS with a true-peak-aware look-ahead limiter, and a verification
report (+ spectrogram PNG).

Run:  python3 sound.py
"""

from pathlib import Path

import numpy as np
from scipy import signal
from scipy.io import wavfile

SR = 48000
DUR = 29.0
N = round(SR * DUR)
HERE = Path(__file__).resolve().parent
OUT_WAV = HERE / "out" / "audio.wav"
OUT_PNG = HERE / "out" / "audio_spectrogram.png"

TARGET_LUFS = -16.0
LIMIT_CEIL_DBTP = -2.0  # limiter ceiling (spec: true peak < -1.5 dBFS)


# --------------------------------------------------------------------------
# small DSP helpers
# --------------------------------------------------------------------------
def tvec(dur):
    return np.arange(round(dur * SR)) / SR


def dbg(d):
    return 10.0 ** (d / 20.0)


def rng_for(seed):
    return np.random.default_rng(seed)


def _sos(kind, f, order):
    return signal.butter(order, f, btype=kind, fs=SR, output="sos")


def lp(x, fc, order=2):
    return signal.sosfilt(_sos("lowpass", fc, order), x, axis=-1)


def hp(x, fc, order=2):
    return signal.sosfilt(_sos("highpass", fc, order), x, axis=-1)


def bp(x, lo, hi, order=2):
    return signal.sosfilt(_sos("bandpass", [lo, hi], order), x, axis=-1)


def reson(x, f0, q):
    """2-pole resonator (band-pass, unity gain at f0)."""
    b, a = signal.iirpeak(f0, q, fs=SR)
    return signal.lfilter(b, a, x)


def norm_peak(x):
    m = np.max(np.abs(x))
    return x / m if m > 0 else x


def att(t, tau):
    """smooth attack 0 -> 1."""
    return 1.0 - np.exp(-t / tau)


def slow_noise(n, rate_hz, rng):
    """smooth random wander in [-1, 1] (random points at rate_hz, cosine-interpolated)."""
    npts = int(n / SR * rate_hz) + 3
    pts = rng.uniform(-1, 1, npts)
    pos = np.arange(n) / SR * rate_hz
    i = np.floor(pos).astype(int)
    fr = pos - i
    w = 0.5 - 0.5 * np.cos(np.pi * fr)
    return pts[i] * (1 - w) + pts[i + 1] * w


def phase_of(freq):
    """phase (radians) of an oscillator with per-sample frequency array."""
    return 2 * np.pi * np.cumsum(freq) / SR


def saw_blep(freq, phase0=0.0):
    """band-limited sawtooth (vectorised polyBLEP) for a per-sample frequency array."""
    dt = freq / SR
    ph = (phase0 + np.cumsum(dt)) % 1.0
    y = 2.0 * ph - 1.0
    m1 = ph < dt
    tt = ph[m1] / dt[m1]
    y[m1] -= tt + tt - tt * tt - 1.0
    m2 = ph > 1.0 - dt
    tt = (ph[m2] - 1.0) / dt[m2]
    y[m2] -= tt * tt + tt + tt + 1.0
    return y


def stft_shape(x, mask_fn, nperseg=1024, hop=256):
    """time-varying spectral shaping: mask_fn(freqs[:,None], times[None,:]) -> gain."""
    f, tt, Z = signal.stft(x, fs=SR, nperseg=nperseg, noverlap=nperseg - hop)
    M = mask_fn(f[:, None], tt[None, :])
    _, y = signal.istft(Z * M, fs=SR, nperseg=nperseg, noverlap=nperseg - hop)
    y = y[: len(x)]
    if len(y) < len(x):
        y = np.pad(y, (0, len(x) - len(y)))
    return y


def modal(t, modes, rng, fjit=0.04, djit=0.15, ajit=0.15, attack=0.0006):
    """sum of exponentially decaying sinusoids (modal synthesis), jittered per hit."""
    out = np.zeros_like(t)
    for f, tau, a in modes:
        f = f * (1 + rng.uniform(-fjit, fjit))
        tau = tau * (1 + rng.uniform(-djit, djit))
        a = a * (1 + rng.uniform(-ajit, ajit))
        out += a * np.sin(2 * np.pi * f * t + rng.uniform(-0.3, 0.3)) * np.exp(-t / tau)
    return out * att(t, attack)


def pan_mono(x, pan):
    """constant-power pan; pan in [-1 (L), +1 (R)], scalar or per-sample array."""
    th = (np.asarray(pan) + 1.0) * np.pi / 4.0
    return np.vstack([x * np.cos(th), x * np.sin(th)])


def delay(x, n):
    return np.concatenate([np.zeros(n), x[: len(x) - n]]) if n > 0 else x


# --------------------------------------------------------------------------
# sounds (one function per kind)
# --------------------------------------------------------------------------
def room_tone(dur, seed=1):
    """very low fridge hum (50/100 Hz) + faint decorrelated air noise. stereo."""
    rng = rng_for(seed)
    t = tvec(dur)
    n = len(t)
    wob = 1 + 0.12 * slow_noise(n, 0.4, rng)
    hum = (
        0.35 * np.sin(2 * np.pi * 50 * t)
        + 1.00 * np.sin(2 * np.pi * 100 * t + 0.7)
        + 0.22 * np.sin(2 * np.pi * 150 * t + 1.9)
        + 0.10 * np.sin(2 * np.pi * 200 * t + 0.2)
    ) * wob
    hum *= 0.30
    air = []
    for _ch in range(2):
        w = rng.standard_normal(n)
        pink = signal.lfilter(
            [0.049922035, -0.095993537, 0.050612699, -0.004408786],
            [1, -2.494956002, 2.017265875, -0.522189400],
            w,
        )
        a = lp(hp(pink, 70), 3500) * (1 + 0.15 * slow_noise(n, 0.25, rng))
        air.append(a / np.std(a) * 0.55)
    air = np.vstack(air)
    return air + np.vstack([hum * 1.0, hum * 0.9])


def phone_buzz(dur, seed, muffle=850.0, rattle_amt=0.12):
    """phone vibration motor (~170 Hz) on a cushion: muffled buzz + a little rattle. mono."""
    rng = rng_for(seed)
    t = tvec(dur)
    n = len(t)
    f0 = 170 * (1 + rng.uniform(-0.02, 0.02))
    f = f0 * (0.82 + 0.18 * att(t, 0.03)) * (1 + 0.006 * slow_noise(n, 30, rng))
    ph = phase_of(f)
    motor = (
        np.sin(ph)
        + 0.55 * np.sin(2 * ph + 0.4)
        + 0.30 * np.sin(3 * ph + 1.3)
        + 0.18 * np.sin(4 * ph + 2.1)
        + 0.10 * np.sin(5 * ph + 0.9)
    )
    motor = lp(motor, muffle, order=2)
    gate = np.clip(np.sin(ph + rng.uniform(0, 6)), 0, None) ** 10
    rattle = bp(rng.standard_normal(n), 1200, 3800) * gate
    rattle = lp(rattle, 2800)
    x = motor / np.std(motor) + rattle_amt * rattle / (np.std(rattle) + 1e-12)
    env = att(t, 0.012) * np.clip((dur - t) / 0.025, 0, 1) ** 1.5
    return norm_peak(x * env)


def blip(seed, f0=1050.0):
    """soft message 'pop' (quiet UI sound): short rising sine pair, softened. mono."""
    rng = rng_for(seed)
    t = tvec(0.20)
    f0 *= 1 + rng.uniform(-0.012, 0.012)
    f = f0 * (0.78 + 0.27 * att(t, 0.010))
    ph = phase_of(f)
    x = (
        np.sin(ph) * np.exp(-t / 0.040)
        + 0.25 * np.sin(1.5 * ph + 0.5) * np.exp(-t / 0.022)
        + 0.08 * np.sin(2 * ph) * np.exp(-t / 0.015)
    )
    x *= att(t, 0.0025)
    x = lp(hp(x, 300), 5000)
    return norm_peak(x)


def knock(seed, bright=1.0):
    """knuckle on a wooden door: low body thump + woody 'tok' + short click. mono."""
    rng = rng_for(seed)
    t = tvec(0.40)
    n = len(t)
    body = modal(
        t,
        [(92, 0.050, 1.00), (138, 0.040, 0.80), (205, 0.030, 0.55), (290, 0.022, 0.40)],
        rng,
        attack=0.0012,
    )
    tok = modal(
        t,
        [(430, 0.018, 0.55), (640, 0.013, 0.45), (910, 0.010, 0.35), (1270, 0.007, 0.22)],
        rng,
        fjit=0.06,
        attack=0.0004,
    )
    burst = rng.standard_normal(n) * np.exp(-t / 0.0018) * att(t, 0.0002)
    click = (
        reson(burst, 1800 * rng.uniform(0.85, 1.15), 6)
        + 0.7 * reson(burst, 3100 * rng.uniform(0.85, 1.15), 8)
        + 0.3 * hp(burst, 4000)
    )
    x = (
        1.0 * body / np.max(np.abs(body))
        + 0.75 * tok / np.max(np.abs(tok))
        + 0.45 * bright * click / np.max(np.abs(click))
    )
    return norm_peak(x)


def footstep(seed):
    """soft, muffled sock step on wooden floor: heel thud + toe roll + fabric brush. mono."""
    rng = rng_for(seed)
    t = tvec(0.35)
    n = len(t)
    thump = np.sin(2 * np.pi * rng.uniform(68, 92) * t) * np.exp(-t / 0.028) * att(t, 0.003)
    nb = lp(rng.standard_normal(n), 480, 2) * np.exp(-t / 0.020) * att(t, 0.0015)
    heel = 0.8 * thump + 0.9 * nb / np.std(nb[:960])
    d = int(rng.uniform(0.055, 0.085) * SR)
    toe_src = lp(rng.standard_normal(n), 700, 2) * np.exp(-t / 0.022) * att(t, 0.004)
    toe = delay(toe_src / np.std(toe_src[:960]), d) * rng.uniform(0.30, 0.45)
    fric_env = att(t, 0.02) * np.exp(-t / 0.07)
    fric = bp(rng.standard_normal(n), 900, 3500) * fric_env
    fric = fric / np.std(fric) * 0.06
    x = heel + toe + fric
    x = lp(x, 1300, 2)
    return norm_peak(x)


def creak(seed, dur=0.55):
    """floorboard creak: irregular stick-slip pulse train through wooden resonances. mono."""
    rng = rng_for(seed)
    t = tvec(dur)
    n = len(t)
    p = t / dur
    rate = 95 + 150 * np.sin(np.pi * p) ** 1.4 + 25 * slow_noise(n, 9, rng)
    rate *= 1 + 0.20 * slow_noise(n, 60, rng)
    cyc = np.cumsum(rate) / SR
    idx = np.nonzero(np.diff(np.floor(cyc)) > 0)[0] + 1
    imp = np.zeros(n)
    imp[idx] = rng.uniform(0.4, 1.0, len(idx))
    grp = np.clip(0.6 + 0.6 * slow_noise(n, 14, rng), 0, 1)  # stick-slip groups
    imp *= grp
    y = np.zeros(n)
    for f0, q, a in [
        (310, 14, 1.0),
        (560, 16, 0.8),
        (870, 18, 0.6),
        (1320, 20, 0.45),
        (2050, 22, 0.25),
    ]:
        y += a * reson(imp, f0 * rng.uniform(0.95, 1.05), q)
    y += 0.15 * hp(imp, 2500)
    env = np.sin(np.pi * np.clip(p, 0, 1)) ** 0.6 * att(t, 0.02)
    return norm_peak(lp(y * env, 3500))


def chain_jingle(seed, n_clinks=5, spread=0.16):
    """tiny metallic jingle of a door chain: a few inharmonic high clinks. mono."""
    rng = rng_for(seed)
    t = tvec(0.45)
    n = len(t)
    out = np.zeros(n)
    times = np.concatenate([[0.0], np.sort(rng.uniform(0.012, spread, n_clinks - 1))])
    amps = np.concatenate([[1.0], rng.uniform(0.3, 0.85, n_clinks - 1)])
    for tc, a in zip(times, amps, strict=False):
        i0 = int(tc * SR)
        tt = t[: n - i0]
        base = rng.uniform(2600, 3900)
        modes = [
            (base * r, rng.uniform(0.012, 0.05), w)
            for r, w in [(1.0, 1.0), (1.47, 0.7), (2.09, 0.55), (2.63, 0.4), (3.32, 0.25)]
        ]
        c = modal(tt, modes, rng, fjit=0.03, attack=0.00015)
        tick = rng.standard_normal(len(tt)) * np.exp(-tt / 0.0006)
        out[i0:] += a * (c + 0.4 * hp(tick, 5000))
    return norm_peak(hp(out, 1500))


def bang(seed, strength=1.0):
    """one hit of the violent banging on the door: heavy body + slap + door/chain rattle. mono."""
    rng = rng_for(seed)
    t = tvec(0.45)
    n = len(t)
    body = modal(
        t,
        [
            (68, 0.11, 1.0),
            (104, 0.09, 0.85),
            (150, 0.07, 0.65),
            (215, 0.05, 0.5),
            (330, 0.03, 0.35),
        ],
        rng,
        attack=0.0015,
    )
    slap = lp(rng.standard_normal(n), 4500) * np.exp(-t / 0.006) * att(t, 0.0003)
    tok = modal(t, [(380, 0.02, 0.6), (590, 0.015, 0.5), (850, 0.01, 0.35)], rng, attack=0.0005)
    rattle = np.zeros(n)
    for _ in range(int(rng.integers(4, 8))):  # door shaking in its frame
        i0 = int(rng.uniform(0.012, 0.085) * SR)
        tt = t[: n - i0]
        r = modal(
            tt,
            [(rng.uniform(700, 1500), 0.008, 1.0), (rng.uniform(1800, 3200), 0.005, 0.6)],
            rng,
            attack=0.0002,
        )
        rattle[i0:] += rng.uniform(0.3, 1.0) * r
    ch = chain_jingle(seed + 911, n_clinks=4, spread=0.09)
    chain = delay(np.pad(ch, (0, max(0, n - len(ch))))[:n], int(0.008 * SR))
    x = (
        0.75 * body / np.max(np.abs(body))
        + 0.7 * slap / np.max(np.abs(slap))
        + 0.7 * tok / np.max(np.abs(tok))
        + 0.3 * rattle / (np.max(np.abs(rattle)) + 1e-9)
        + 0.16 * chain
    )
    x = np.tanh(3.2 * strength * x) / np.tanh(3.2 * strength)
    return norm_peak(x)


# ---- whisper -------------------------------------------------------------
# A phrase = list of events (all times relative to the phrase start, seconds):
#   ('v', t0, t1, peak, [(t, F1, F2, F3), ...])  whispered vowel / aspiration (formant-shaped)
#   ('h', t0, t1, peak, None)                    breathy onset (broad aspiration, folded into 'v')
#   ('f', t0, t1, peak, (lo, hi))                fricative / release burst noise band
#   ('n', t0, t1, peak, None)                    nasal murmur (very weak, low)
# Syllable counts:  "don't." = 1,  "it's me." = 2,  "I've been home all night." = 5.
WHISPER_DONT = [
    ("f", 0.000, 0.014, 0.35, (1500, 5500)),  # d
    (
        "v",
        0.008,
        0.235,
        1.00,
        [
            (0.01, 420, 1550, 2600),
            (0.06, 600, 1080, 2500),
            (0.15, 520, 920, 2450),
            (0.22, 420, 860, 2400),
        ],
    ),  # o-u
    ("n", 0.215, 0.285, 0.12, None),  # n
    ("f", 0.315, 0.375, 0.75, (2800, 8000)),  # t release
    ("f", 0.345, 0.400, 0.12, (900, 5000)),  # breath after t
]
WHISPER_ITS_ME = [
    ("v", 0.000, 0.145, 0.85, [(0.00, 460, 1850, 2650), (0.12, 440, 1950, 2700)]),  # i(t)
    ("f", 0.160, 0.185, 0.45, (2500, 7500)),  # t
    ("f", 0.170, 0.300, 0.80, (4800, 10500)),  # s
    ("n", 0.300, 0.345, 0.10, None),  # m
    (
        "v",
        0.340,
        0.580,
        1.00,
        [(0.34, 380, 2000, 2800), (0.40, 340, 2300, 3000), (0.56, 330, 2350, 3050)],
    ),  # ee
    ("f", 0.520, 0.600, 0.10, (800, 4500)),  # trailing breath
]
WHISPER_HOME = [
    (
        "v",
        0.000,
        0.250,
        1.00,
        [(0.02, 820, 1250, 2600), (0.12, 720, 1380, 2600), (0.24, 460, 1950, 2700)],
    ),  # I(ve)
    ("f", 0.235, 0.310, 0.28, (1500, 7000)),  # v
    ("f", 0.320, 0.335, 0.22, (500, 3000)),  # b
    ("v", 0.330, 0.480, 0.85, [(0.34, 470, 1800, 2650), (0.46, 450, 1950, 2700)]),  # bee(n)
    ("n", 0.470, 0.540, 0.10, None),  # n
    ("h", 0.590, 0.660, 0.45, None),  # h
    (
        "v",
        0.600,
        0.880,
        0.95,
        [(0.60, 560, 1050, 2500), (0.70, 590, 1000, 2500), (0.86, 460, 840, 2400)],
    ),  # (h)o-u(me)
    ("n", 0.870, 0.950, 0.10, None),  # m
    (
        "v",
        0.990,
        1.230,
        0.80,
        [(1.00, 650, 1000, 2500), (1.12, 600, 950, 2550), (1.22, 470, 900, 2650)],
    ),  # a(ll)
    ("n", 1.260, 1.320, 0.10, None),  # n
    (
        "v",
        1.310,
        1.565,
        1.00,
        [(1.32, 820, 1250, 2600), (1.42, 720, 1400, 2600), (1.55, 450, 2000, 2700)],
    ),  # (n)igh(t)
    ("f", 1.600, 1.660, 0.70, (2800, 8000)),  # t release
    ("f", 1.630, 1.700, 0.10, (900, 5000)),  # breath
]


def _seg_env(t, t0, t1, peak, a_ms=18.0, r_ms=30.0):
    """Per-syllable envelope: raised-cosine attack, sustain with a gentle sag, release."""
    a = a_ms / 1000.0
    r = r_ms / 1000.0
    d = max(t1 - t0, 1e-3)
    x = np.zeros_like(t)
    m = (t >= t0) & (t <= t1)
    u = t[m] - t0
    up = np.clip(u / a, 0, 1)
    dn = np.clip((d - u) / r, 0, 1)
    shape = (0.5 - 0.5 * np.cos(np.pi * up)) * (0.5 - 0.5 * np.cos(np.pi * dn))
    shape *= 1.0 - 0.25 * (u / d)  # stress on the front of the syllable
    x[m] = peak * shape
    return x


def _syl_env(t, t0, t1, peak, edge_ms=10.0):
    """per-syllable vowel envelope: quick rise to a peak ~1/3 in, then a long natural decay."""
    d = max(t1 - t0, 1e-3)
    x = np.clip((t - t0) / d, 0, 1)
    hump = x**0.45 * (1 - x) ** 0.9
    hump /= (0.45 / 1.35) ** 0.45 * (0.9 / 1.35) ** 0.9
    e = edge_ms / 1000.0
    edges = np.clip((t - t0) / e, 0, 1) * np.clip((t1 - t) / e, 0, 1)
    return peak * hump * (0.5 - 0.5 * np.cos(np.pi * edges))


def whisper(events, seed, dur):
    """breathy human whisper: unvoiced noise through moving formant band-passes
    (F1..F4) with a per-syllable envelope, plus fricative / burst noise bands. mono."""
    rng = rng_for(seed)
    t = tvec(dur)
    n = len(t)
    out = np.zeros(n)
    # formant trajectory over the whole phrase (keyframes of all vowel events)
    keys = sorted(k for ev in events if ev[0] == "v" for k in ev[4])
    kt = np.array([k[0] for k in keys])
    kF = np.array([[k[1], k[2], k[3]] for k in keys])
    asp_env = np.zeros(n)
    h_env = np.zeros(n)
    for kind, t0, t1, peak, _par in events:
        if kind == "v":
            asp_env += _syl_env(t, t0, t1, peak)
        elif kind == "h":
            h_env += _seg_env(t, t0, t1, peak, a_ms=25, r_ms=40)
    flutter = 1 + 0.12 * slow_noise(n, 16, rng) + 0.06 * slow_noise(n, 37, rng)
    total_asp = (asp_env + h_env) * flutter

    def mask(f, tt):
        F1 = np.interp(tt, kt, kF[:, 0]) * (1 + 0.02 * np.sin(2 * np.pi * 3.1 * tt))
        F2 = np.interp(tt, kt, kF[:, 1]) * (1 + 0.02 * np.sin(2 * np.pi * 4.3 * tt + 1))
        F3 = np.interp(tt, kt, kF[:, 2])
        F4 = 3600.0 + 0 * tt
        # breathy weighting: during 'h' the shape is flatter (less formant contrast)
        hw = np.interp(tt, t, h_env / (asp_env + h_env + 1e-6))

        def res(F, B):
            return 1.0 / (1.0 + ((f - F) / (B / 2.0)) ** 2)

        formants = (
            0.50 * res(F1, 220) + 1.0 * res(F2, 260) + 0.75 * res(F3, 320) + 0.40 * res(F4, 420)
        )
        tilt = (f / 300.0) ** 2 / (1 + (f / 300.0) ** 2) / np.sqrt(1 + (f / 5000.0) ** 4)
        breath = 0.035 + 0.20 * hw
        return tilt * ((1 - 0.5 * hw) * formants + breath)

    asp = stft_shape(rng.standard_normal(n), mask, nperseg=1024, hop=192)
    asp /= np.std(asp)
    out += asp * total_asp
    for kind, t0, t1, peak, par in events:
        if kind == "f":
            lo, hi = par
            nz = bp(rng.standard_normal(n), lo, min(hi, 0.45 * SR), 2)
            nz /= np.std(nz)
            short = (t1 - t0) < 0.04
            e = _seg_env(
                t, t0, t1, peak, a_ms=2 if short else 10, r_ms=(t1 - t0) * 700 if short else 25
            )
            out += nz * e
        elif kind == "n":
            nz = lp(bp(rng.standard_normal(n), 150, 600, 2), 500)
            nz /= np.std(nz)
            out += nz * _seg_env(t, t0, t1, peak, a_ms=12, r_ms=20)
    out = hp(out, 150)
    return norm_peak(out)


def behind_left(x, itd_ms=0.45):
    """Place a mono source behind-left: left-heavy, delayed + head-shadowed right ear, dull."""
    x = lp(x, 7000, 2)
    L = x
    R = 0.38 * lp(delay(x, int(itd_ms * SR / 1000)), 2200, 2)
    return np.vstack([L, R])


def drone(dur, seed=21):
    """dark minor drone (A minor + creeping b9 / tritone), rising pitch, opening filter,
    swelling amplitude, quickening tremolo. stereo."""
    rng = rng_for(seed)
    t = tvec(dur)
    n = len(t)
    p = t / dur
    rise = 2 ** ((1.0 * p**1.6) / 12)  # whole chord rises 1 semitone
    root = 55.0
    # (semitones above root, gain, fade-in start (0..1 of the swell), pan)
    voices = [
        (0, 0.9, 0.0, 0.0),
        (12, 0.7, 0.0, -0.5),
        (15, 0.55, 0.0, 0.5),
        (19, 0.45, 0.05, -0.3),
        (13, 0.40, 0.35, 0.6),
        (18, 0.35, 0.55, -0.6),
        (24, 0.20, 0.45, 0.2),
    ]
    st = np.zeros((2, n))
    for semi, g, fin, pn in voices:
        fe = np.clip((p - fin) / 0.35, 0, 1) ** 2
        for det, side in ((-0.004, -1), (0.0045, 1)):
            f = root * 2 ** (semi / 12) * rise * (1 + det) * (1 + 0.0015 * slow_noise(n, 0.3, rng))
            s = saw_blep(f, rng.uniform())
            st += pan_mono(g * fe * s, np.clip(pn + 0.35 * side, -1, 1))
    sub = 0.4 * np.sin(phase_of(root * rise))
    st += np.vstack([sub, sub])

    def lpmask(f, tt):
        pp = np.clip(tt / dur, 0, 1)
        fc = 140.0 * (11.0 ** (pp**1.5))  # 140 Hz -> 1540 Hz
        return 1.0 / np.sqrt(1 + (f / fc) ** 4) + 0.35 * np.exp(-(((f - fc) / (0.3 * fc)) ** 2))

    st = np.vstack([stft_shape(st[c], lpmask, nperseg=4096, hop=1024) for c in range(2)])
    rumble = lp(np.cumsum(rng.standard_normal((2, n)), axis=1), 90, 2)
    rumble = hp(rumble, 25, 2)
    rumble /= np.std(rumble)
    st += 0.15 * rumble * (0.3 + 0.7 * p)
    # high, thin dissonant beating pair for the last stretch
    hi_f = 1760 * rise**2
    hi = (np.sin(phase_of(hi_f)) + np.sin(phase_of(hi_f * 2 ** (1 / 12)))) * np.clip(
        (p - 0.5) / 0.5, 0, 1
    ) ** 2
    st += np.vstack([0.010 * hi, 0.010 * delay(hi, 30)])
    lfo_rate = 0.5 + 3.5 * p**2
    trem = 1 - (0.05 + 0.15 * p) * (0.5 + 0.5 * np.sin(phase_of(lfo_rate)))
    env = (p**1.25) * trem * att(t, 0.3)
    st = np.tanh(1.3 * st / np.max(np.abs(st)) * 1.5) * env
    return st / np.max(np.abs(st))


def whoosh(seed, dur=0.6):
    """short low whoosh: noise through a sweeping band-pass + a sub drop. stereo (moves L->R)."""
    rng = rng_for(seed)
    t = tvec(dur)
    n = len(t)

    def m(f, tt):
        pp = np.clip(tt / dur, 0, 1)
        fc = 140 + 520 * np.sin(np.pi * np.clip(pp * 1.6, 0, 1)) ** 2 * np.exp(-pp * 1.5)
        return np.exp(-0.5 * (np.log2(np.maximum(f, 20) / fc) / 0.75) ** 2)

    nz = stft_shape(rng.standard_normal(n), m, nperseg=1024, hop=256)
    nz /= np.max(np.abs(nz))
    env = att(t, 0.035) * np.exp(-t / 0.16)
    sub = np.sin(phase_of(35 + 45 * np.exp(-t / 0.08))) * att(t, 0.01) * np.exp(-t / 0.18)
    x = 0.8 * nz * env + 0.6 * sub
    x = norm_peak(x)
    return pan_mono(x, np.linspace(-0.35, 0.45, n))


def heartbeat(seed, dub_delay, strength=1.0):
    """one lub-dub: low pitched-down thumps, saturated so they survive small speakers. mono."""
    rng = rng_for(seed)
    t = tvec(0.75)
    n = len(t)

    def thump(f0, tau, a):
        f = f0 * (1 + 0.7 * np.exp(-t / 0.018))
        s = np.sin(phase_of(f)) * att(t, 0.004) * np.exp(-t / tau)
        nb = lp(rng.standard_normal(n), 180, 2) * att(t, 0.003) * np.exp(-t / (tau * 0.6))
        return a * (s + 0.075 * nb / (np.std(nb[:2000]) + 1e-9))

    lub = thump(rng.uniform(50, 56), 0.060, 1.0)
    dub = delay(thump(rng.uniform(64, 72), 0.045, rng.uniform(0.62, 0.72)), int(dub_delay * SR))
    x = lub + dub
    x = np.tanh(2.0 * strength * x / np.max(np.abs(x)))
    x = lp(x, 900, 2)
    return norm_peak(x)


def sting(seed, dur=1.1):
    """sharp, nasty hit: dissonant semitone cluster with fast pitch drop, driven hard,
    noise transient, low impact. stereo."""
    rng = rng_for(seed)
    t = tvec(dur)
    n = len(t)
    drop = 2 ** (-(10.0 / 12) * (1 - np.exp(-t / 0.13)))
    cluster = [233.1, 246.9, 349.2, 370.0, 466.2, 493.9, 698.5, 740.0, 1174.7, 1244.5, 1661.2]
    st = np.zeros((2, n))
    for c in range(2):
        acc = np.zeros(n)
        for i, f in enumerate(cluster):
            det = 1 + rng.uniform(-0.006, 0.006)
            acc += (0.9**i) * saw_blep(f * det * drop, rng.uniform())
        ring = acc * (0.75 + 0.25 * np.sin(phase_of(1830 * drop)))  # ring-mod grit
        st[c] = np.tanh(1.8 * ring / np.max(np.abs(ring)))

    def bright(f, tt):
        fc = 1500 + 10000 * np.exp(-tt / 0.12)
        return 1.0 / np.sqrt(1 + (f / fc) ** 4)

    st = np.vstack([stft_shape(st[c], bright, nperseg=1024, hop=128) for c in range(2)])
    env = att(t, 0.0012) * (0.8 * np.exp(-t / 0.12) + 0.2 * np.exp(-t / 0.45))
    st *= env
    nz = rng.standard_normal((2, n))
    crack = hp(nz, 900, 2) * np.exp(-t / 0.018) * att(t, 0.0003)
    hiss = bp(nz[::-1], 2500, 9000, 2) * np.exp(-t / 0.07)
    impact = np.sin(phase_of(32 + 110 * np.exp(-t / 0.04))) * att(t, 0.001) * np.exp(-t / 0.28)
    x = (
        st / np.max(np.abs(st))
        + 0.8 * crack / np.max(np.abs(crack))
        + 0.35 * hiss / np.max(np.abs(hiss))
        + 0.40 * np.vstack([impact, impact])
    )
    x = np.tanh(2.0 * x)
    return x / np.max(np.abs(x))


def sub_boom(seed, dur=2.4):
    """deep sub boom, felt more than heard (~45 -> 28 Hz) with a faint harmonic edge. mono."""
    rng = rng_for(seed)
    t = tvec(dur)
    n = len(t)
    f = 28 + 22 * np.exp(-t / 0.35)
    s = np.sin(phase_of(f)) * att(t, 0.018) * np.exp(-t / 0.85)
    s = np.tanh(1.6 * s) / np.tanh(1.6)  # 2nd/3rd harmonics hint on small speakers
    rum = lp(rng.standard_normal(n), 70, 2) * att(t, 0.03) * np.exp(-t / 0.5)
    x = s + 0.25 * rum / np.std(rum[: SR // 2])
    return norm_peak(lp(x, 160, 2))


def reverb_ir(rt60=0.55, length=0.9, seed=77, predelay=0.010):
    """stereo convolution-reverb impulse: exponentially decaying filtered noise that darkens
    over time, plus a few early reflections."""
    rng = rng_for(seed)
    t = tvec(length)
    n = len(t)
    pd = int(predelay * SR)
    ir = np.zeros((2, n + pd))
    env = 10 ** (-3.0 * t / rt60)
    for c in range(2):
        nz = hp(rng.standard_normal(n), 180, 2)
        dark = lp(nz, 1600, 2)
        w = np.clip(t / (0.6 * rt60), 0, 1)
        tail = lp((1 - w) * nz + w * dark, 6500, 2) * env
        for _ in range(6):
            i = int(rng.uniform(0.002, 0.03) * SR)
            tail[i] += rng.uniform(-1.5, 1.5)
        ir[c, pd:] = tail
    return ir / np.sqrt(np.sum(ir**2) / 2)


# --------------------------------------------------------------------------
# timeline
# --------------------------------------------------------------------------
def softclip_os(x, drive=2.0, os=4):
    """4x-oversampled tanh soft clipper (keeps the input peak level, lowers the crest factor)."""
    up = signal.resample_poly(x, os, 1, axis=1)
    pk = np.max(np.abs(up))
    y = np.tanh(drive * up / pk) / np.tanh(drive) * pk
    return signal.resample_poly(y, 1, os, axis=1)[:, : x.shape[1]]


class Bus:
    def __init__(self):
        self.x = np.zeros((2, N))

    def add(self, sig, t0, gain_db=0.0, pan=0.0):
        g = dbg(gain_db)
        s = sig if sig.ndim == 2 else pan_mono(sig, pan)
        s = s.copy()
        nf = min(240, s.shape[1])  # 5 ms fade at the array end: no truncation clicks
        s[:, -nf:] *= np.linspace(1.0, 0.0, nf)
        i0 = round(t0 * SR)
        m = min(s.shape[1], N - i0)
        self.x[:, i0 : i0 + m] += g * s[:, :m]


def automation(points):
    """piecewise-linear gain curve in dB from (time, dB) points -> linear gain per sample."""
    tt = np.arange(N) / SR
    ts, ds = zip(*points, strict=False)
    return dbg(np.interp(tt, ts, ds))


def build_mix():
    rng = rng_for(2024)
    dry = Bus()  # in-scene dry, subject to duck + hard cut at 24.5
    send = Bus()  # reverb send for in-flat sounds (knocks, steps, creak, chain)
    score = Bus()  # drone, whoosh (non-diegetic), cut at 24.5
    hbus = Bus()  # heartbeat (also keys a gentle duck on the drone)
    wsp = Bus()  # whisper (dry), not ducked
    wsend = Bus()  # whisper reverb send
    post = Bus()  # after the hard cut: phone in the dark, blip, sub boom
    climax = Bus()  # sting + banging (+ banging reverb), glued by an oversampled soft clipper
    csend = Bus()  # banging reverb send

    # ---- Scene 1: phone buzz on the couch cushion (two pulses)
    for k, (a, b) in enumerate([(1.20, 1.45), (1.60, 1.85)]):
        dry.add(phone_buzz(b - a, seed=100 + k), a, gain_db=-24.0, pan=-0.12)

    # ---- Scene 2: message blips, distant knocks (from inside the flat)
    for k, tb in enumerate([4.40, 5.30, 6.50]):
        dry.add(blip(seed=200 + k), tb, gain_db=-22.0, pan=0.0)
    for k, tk in enumerate([6.90, 7.10, 7.30]):
        s = lp(knock(seed=300 + k, bright=0.6), 2300, 2) * dbg(rng.uniform(-1.0, 1.0))
        dry.add(s, tk, gain_db=-19.0, pan=0.45)
        send.add(s, tk, gain_db=-17.0, pan=0.45)

    # ---- Scene 3: footsteps, creak, close knocks (right)
    steps = [7.90, 8.35, 8.80, 9.25, 9.70, 10.15]
    for k, ts in enumerate(steps):
        s = footstep(seed=400 + k) * dbg(rng.uniform(-1.2, 1.2))
        pn = -0.05 + 0.35 * k / (len(steps) - 1) + (0.07 if k % 2 else -0.07)
        dry.add(s, ts, gain_db=-24.0, pan=pn)
        send.add(s, ts, gain_db=-30.0, pan=pn)
    cr = creak(seed=450)
    dry.add(cr, 9.27, gain_db=-24.0, pan=0.12)
    send.add(cr, 9.27, gain_db=-28.0, pan=0.12)
    for k, tk in enumerate([10.75, 10.95, 11.15]):
        s = knock(seed=500 + k, bright=1.0) * dbg(rng.uniform(-0.8, 0.8))
        dry.add(s, tk, gain_db=-9.5, pan=0.62)
        send.add(s, tk, gain_db=-19.0, pan=0.62)

    # ---- Scene 4: chain jingle, whisper "don't."
    cj = chain_jingle(seed=600)
    dry.add(cj, 13.20, gain_db=-25.0, pan=0.5)
    send.add(cj, 13.20, gain_db=-33.0, pan=0.5)
    w1 = behind_left(whisper(WHISPER_DONT, seed=700, dur=0.40))
    wsp.add(w1, 13.60, gain_db=-20.0)
    wsend.add(w1, 13.60, gain_db=-29.0)

    # ---- Scene 5: drone from 15.00, whisper phrases
    score.add(drone(24.5 - 15.0), 15.00, gain_db=-15.0)
    w2 = behind_left(whisper(WHISPER_ITS_ME, seed=710, dur=0.60))
    wsp.add(w2, 15.70, gain_db=-20.5)
    wsend.add(w2, 15.70, gain_db=-29.0)
    w3 = behind_left(whisper(WHISPER_HOME, seed=720, dur=1.70))
    wsp.add(w3, 16.80, gain_db=-20.0)
    wsend.add(w3, 16.80, gain_db=-29.0)

    # ---- Scene 6: whoosh, heartbeat, sting, banging
    score.add(whoosh(seed=800), 19.50, gain_db=-12.0)
    # heartbeat: lub-dub from 19.60, ~70 bpm accelerating to ~110 bpm, last beat exactly at 23.30
    intervals = np.array([60 / 70, 0.835, 0.780, 0.683, 60 / 110])  # sums to 3.70 s
    beats = 19.60 + np.concatenate([[0.0], np.cumsum(intervals)])
    for k, tb in enumerate(beats):
        per = intervals[min(k, len(intervals) - 1)]
        prog = k / (len(beats) - 1)
        hb = heartbeat(seed=900 + k, dub_delay=0.36 * per, strength=1.0 + 0.3 * prog)
        hbus.add(hb, tb, gain_db=-14.5 + 3.0 * prog, pan=0.0)
    climax.add(sting(seed=1000), 23.40, gain_db=-10.0)
    bang_t = [23.60]
    for k in range(1, 8):
        bang_t.append(23.60 + 0.1 * k + rng.uniform(-0.006, 0.006))
    for k, tb in enumerate(bang_t):
        s = bang(seed=1100 + k, strength=rng.uniform(0.9, 1.15)) * dbg(rng.uniform(-1.0, 0.5))
        climax.add(s, tb, gain_db=-11.0, pan=0.45)
        csend.add(s, tb, gain_db=-19.0, pan=0.45)

    # ---- Scene 7 (after the hard cut)
    post.add(
        phone_buzz(0.30, seed=1200, muffle=1400, rattle_amt=0.35), 25.30, gain_db=-22.0, pan=0.0
    )
    post.add(blip(seed=1300), 25.45, gain_db=-20.0, pan=0.0)
    post.add(sub_boom(seed=1400), 27.00, gain_db=-15.0, pan=0.0)

    # ---- reverb (convolution with exponentially decaying filtered-noise IR)
    ir = reverb_ir()
    wet = np.vstack([signal.fftconvolve(send.x[c], ir[c])[:N] for c in range(2)])
    wwet = np.vstack([signal.fftconvolve(wsend.x[c], ir[c])[:N] for c in range(2)])
    a0, a1 = int(23.3 * SR), int(24.6 * SR)
    cseg = climax.x[:, a0:a1] + np.vstack(
        [signal.fftconvolve(csend.x[c, a0:a1], ir[c])[: a1 - a0] for c in range(2)]
    )
    climax.x[:, a0:a1] = softclip_os(cseg, drive=1.5)

    # ---- automation
    room = room_tone(DUR) * dbg(-55.0)
    duck = automation([(0, 0), (13.55, 0), (13.60, -15), (13.70, -15), (15.0, 0), (DUR, 0)])
    cut = np.ones(N)
    i_cut = round(24.5 * SR)
    ramp = int(0.002 * SR)
    cut[i_cut - ramp : i_cut] = np.linspace(1, 0, ramp)
    cut[i_cut:] = 0.0
    room_after = np.where(np.arange(N) >= i_cut - ramp // 2, dbg(-12.0), 1.0)
    room_after = np.convolve(room_after, np.ones(ramp) / ramp, mode="same")
    tt = np.arange(N) / SR
    fade = np.clip((DUR - tt) / (DUR - 28.2), 0, 1)
    fade = np.where(tt >= 28.2, 0.5 - 0.5 * np.cos(np.pi * fade), 1.0)

    # the drone/heartbeat bus ducks under the sting + banging (sidechain-style), freeing headroom
    score_duck = automation([(0, 0), (23.39, 0), (23.42, -7), (DUR, -7)])
    # heartbeat-keyed duck of the drone: up to -5 dB on each lub-dub so the beats read through
    hb_env = lp(np.abs(hbus.x).sum(axis=0), 12, 2)
    hb_env = np.clip(hb_env / (np.max(hb_env) + 1e-12), 0, 1)
    hb_duck = dbg(-5.0 * hb_env)
    scene = (dry.x + wet + (score.x * hb_duck + hbus.x) * score_duck + climax.x) * duck * cut
    whisp = (wsp.x + wwet) * cut
    mix = (scene + whisp + room * duck * room_after + post.x) * fade
    return mix, fade


# --------------------------------------------------------------------------
# loudness, true peak, limiter
# --------------------------------------------------------------------------
_K1 = (
    [1.53512485958697, -2.69169618940638, 1.19839281085285],
    [1.0, -1.69065929318241, 0.73248077421585],
)
_K2 = ([1.0, -2.0, 1.0], [1.0, -1.99004745483398, 0.99007225036621])


def k_weight(x):
    return signal.lfilter(*_K2, signal.lfilter(*_K1, x, axis=-1), axis=-1)


def momentary(x, win=0.4, hop=0.1):
    """BS.1770 block loudness (LUFS) for blocks of length win every hop. returns (centers, lufs)."""
    y = k_weight(x)
    e = np.sum(y**2, axis=0)
    c = np.concatenate([[0], np.cumsum(e)])
    W = int(win * SR)
    H = int(hop * SR)
    starts = np.arange(0, len(e) - W + 1, H)
    ms = (c[starts + W] - c[starts]) / W
    return (starts + W / 2) / SR, -0.691 + 10 * np.log10(ms + 1e-20), ms


def integrated_lufs(x):
    """BS.1770-4 gated integrated loudness (own implementation, cross-checked with pyloudnorm)."""
    _, lk, ms = momentary(x, 0.4, 0.1)
    g = lk > -70
    rel = -0.691 + 10 * np.log10(np.mean(ms[g])) - 10
    g2 = g & (lk > rel)
    return -0.691 + 10 * np.log10(np.mean(ms[g2]))


def true_peak_env(x, os=4):
    """per-sample true-peak envelope (4x oversampled, linked stereo)."""
    up = signal.resample_poly(x, os, 1, axis=1)
    a = np.max(np.abs(up), axis=0)
    a = a[: (len(a) // os) * os].reshape(-1, os).max(axis=1)
    return np.maximum(a, np.max(np.abs(x), axis=0)[: len(a)])


def true_peak_db(x):
    return 20 * np.log10(np.max(true_peak_env(x)) + 1e-20)


def limiter(x, ceil_db, look_ms=3.0, release_db_per_s=40.0):
    """vectorised look-ahead peak limiter on the true-peak envelope:
    required reduction -> forward max over look-ahead -> linear-in-dB release
    (running max trick) -> box smoothing over the look-ahead (never under-reduces)."""
    pk = true_peak_env(x)
    red = np.maximum(0.0, 20 * np.log10(pk + 1e-20) - ceil_db)
    if not np.any(red > 0):
        return x, 0.0
    L = int(look_ms * SR / 1000)
    from scipy.ndimage import maximum_filter1d

    # forward max over [n, n+L]
    fm = maximum_filter1d(red, size=L + 1, origin=-(L // 2), mode="nearest")
    rate = release_db_per_s / SR
    k = np.arange(len(fm))
    rel = np.maximum.accumulate(fm + rate * k) - rate * k
    sm = np.convolve(np.pad(rel, (L, 0), mode="edge"), np.ones(L + 1) / (L + 1), mode="valid")
    g = dbg(-sm[: x.shape[1]])
    return x * g, float(np.max(sm))


def master(mix):
    y = mix.copy()
    gain = TARGET_LUFS - integrated_lufs(mix)
    maxred = 0.0
    for _ in range(12):
        y, maxred = limiter(mix * dbg(gain), LIMIT_CEIL_DBTP)
        err = TARGET_LUFS - integrated_lufs(y)
        if abs(err) < 0.02:
            break
        gain += 1.3 * err  # limiting eats part of each gain step
    return y, gain, maxred


def to_int16(y, fade, seed=5):
    rng = rng_for(seed)
    d = (rng.uniform(-0.5, 0.5, y.shape) + rng.uniform(-0.5, 0.5, y.shape)) / 32768.0
    d *= fade  # no dither in the final silence
    q = np.round((y + d) * 32767.0)
    return np.clip(q, -32768, 32767).astype(np.int16)


# --------------------------------------------------------------------------
# verification
# --------------------------------------------------------------------------
CUES = [
    (0.0, "room tone"),
    (1.20, "buzz"),
    (1.60, "buzz"),
    (4.40, "blip"),
    (5.30, "blip"),
    (6.50, "blip"),
    (6.90, "knock x3 (far)"),
    (7.90, "step"),
    (8.35, "step"),
    (8.80, "step"),
    (9.25, "step+creak"),
    (9.70, "step"),
    (10.15, "step"),
    (10.75, "KNOCK x3 (close, R)"),
    (13.20, "chain"),
    (13.55, "duck"),
    (13.60, "whisper 'don't.'"),
    (15.00, "drone in"),
    (15.70, "whisper 'it's me.'"),
    (16.80, "whisper 'I've been home all night.'"),
    (19.50, "whoosh"),
    (19.60, "heartbeat"),
    (23.40, "STING"),
    (23.60, "BANGING x8"),
    (24.50, "HARD CUT"),
    (25.30, "buzz"),
    (25.45, "blip"),
    (27.00, "sub boom"),
    (28.20, "fade out"),
]


def verify(path=OUT_WAV, png=OUT_PNG):
    sr, data = wavfile.read(path)
    x = data.astype(np.float64).T / 32768.0
    print("\n=== verification:", path)
    print(f"sample rate      : {sr} Hz")
    print(f"channels         : {data.shape[1]}")
    print(f"sample format    : {data.dtype} (16-bit PCM)")
    print(f"duration         : {data.shape[0] / sr:.6f} s  ({data.shape[0]} samples)")
    il = integrated_lufs(x)
    try:
        import pyloudnorm as pyln

        il_p = pyln.Meter(sr).integrated_loudness(x.T)
        print(f"integrated (pyln): {il_p:.2f} LUFS")
    except Exception as e:  # pragma: no cover
        print("pyloudnorm not available:", e)
    print(f"integrated (own) : {il:.2f} LUFS")
    print(f"true peak (4x os): {true_peak_db(x):.2f} dBTP")
    print(f"sample peak      : {20 * np.log10(np.max(np.abs(x))):.2f} dBFS")

    print("\nRMS per 0.5 s (both channels), sample peak, max momentary loudness")
    print(" window        RMS dBFS   peak dBFS   M-LUFS  cues")
    cen, ml, _ = momentary(x, 0.4, 0.05)
    hs = sr // 2
    for i in range(int(len(x[0]) / hs)):
        seg = x[:, i * hs : (i + 1) * hs]
        rms = 20 * np.log10(np.sqrt(np.mean(seg**2)) + 1e-12)
        pk = 20 * np.log10(np.max(np.abs(seg)) + 1e-12)
        t0, t1 = i * 0.5, (i + 1) * 0.5
        sel = (cen >= t0 + 0.2) & (cen <= t1 - 0.2 + 1e-9)  # the block that is this window
        mm = np.max(ml[sel]) if np.any(sel) else -99
        names = ", ".join(n for c, n in CUES if t0 <= c < t1)
        bar = "#" * int(max(0, (rms + 80) / 2.5))
        print(
            f" {t0:5.1f}-{t1:5.1f}  {rms:8.1f}  {pk:9.1f}  {max(mm, -99):7.1f}  {bar:<28s} {names}"
        )

    print("\nper-cue max momentary loudness (400 ms) and peak:")
    groups = [
        ("phone buzz x2 (1.2-1.85)", 1.2, 1.85),
        ("blips (4.4/5.3/6.5)", 4.4, 6.7),
        ("knocks far (6.9-7.3)", 6.9, 7.5),
        ("footsteps (7.9-10.15)", 7.9, 10.4),
        ("knocks close (10.75-11.15)", 10.75, 11.4),
        ("chain (13.2)", 13.2, 13.45),
        ("whisper don't (13.6-14.0)", 13.6, 14.0),
        ("whisper it's me", 15.7, 16.3),
        ("whisper I've been home..", 16.8, 18.5),
        ("heartbeat (19.6-23.3)", 19.6, 23.35),
        ("sting (23.4)", 23.4, 23.6),
        ("banging (23.6-24.4)", 23.6, 24.5),
        ("silence (24.5-25.3)", 24.5, 25.3),
        ("buzz dark (25.3-25.6)", 25.3, 25.6),
        ("sub boom (27.0)", 27.0, 28.0),
    ]
    for name, a, b in groups:
        # 400 ms blocks lying inside [a, max(b, a+0.4) + 0.05] (a block is never shorter than 0.4 s)
        sel = (cen - 0.2 >= a - 1e-9) & (cen + 0.2 <= max(b, a + 0.4) + 0.05)
        seg = x[:, int(a * sr) : int(b * sr)]
        pk = 20 * np.log10(np.max(np.abs(seg)) + 1e-12)
        print(f"  {name:30s} M-max {np.max(ml[sel]):6.1f} LUFS   peak {pk:6.1f} dBFS")

    # onset check: steepest 4 ms rise of the 1 ms envelope within [cue - 30 ms, cue + 60 ms]
    # (high-passed envelope for cues that sit on top of other, lower sounds)
    print("\nonset check (expected vs measured: steepest rise of the 1 ms envelope near the cue):")

    def env1ms(sig):
        e = np.sqrt(
            np.mean(sig[:, : (sig.shape[1] // 48) * 48].reshape(2, -1, 48) ** 2, axis=(0, 2))
        )
        return 20 * np.log10(e + 1e-9)

    env_full, env_hf = env1ms(x), env1ms(hp(x, 1500, 4))
    for tc, name, hf in [
        (1.20, "buzz 1", 0),
        (1.60, "buzz 2", 0),
        (4.40, "blip", 0),
        (5.30, "blip", 0),
        (6.50, "blip", 0),
        (6.90, "knock", 0),
        (7.10, "knock", 0),
        (7.30, "knock", 0),
        (7.90, "step", 0),
        (8.35, "step", 0),
        (8.80, "step", 0),
        (9.25, "step", 0),
        (9.70, "step", 0),
        (10.15, "step", 0),
        (10.75, "knock", 0),
        (10.95, "knock", 0),
        (11.15, "knock", 0),
        (13.20, "chain", 1),
        (13.60, "whisper", 1),
        (15.70, "whisper", 1),
        (16.80, "whisper", 1),
        (19.50, "whoosh", 0),
        (23.40, "sting", 1),
        (23.60, "bang 1", 0),
        (25.30, "buzz", 0),
        (25.45, "blip", 1),
        (27.00, "sub boom", 0),
    ]:
        e = env_hf if hf else env_full
        i0 = int((tc - 0.03) * 1000)
        rise = e[i0 + 4 : i0 + 94] - e[i0 : i0 + 90]
        on = i0 + int(np.argmax(rise))
        print(
            f"  {name:9s} {tc:6.2f} s -> {on / 1000:6.3f} s  ({(on / 1000 - tc) * 1000:+4.0f} ms)"
        )
    i24 = int(24.5 * sr)
    before = 20 * np.log10(np.sqrt(np.mean(x[:, i24 - 480 : i24] ** 2)))
    after = 20 * np.log10(np.sqrt(np.mean(x[:, i24 : i24 + 4800] ** 2)))
    print(f"  hard cut  24.50 s: last 10 ms {before:6.1f} dBFS, next 100 ms {after:6.1f} dBFS")

    # spectrogram + level plot
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mono = x.mean(axis=0)
    f, tt, S = signal.spectrogram(mono, fs=sr, nperseg=2048, noverlap=2048 - 480, mode="psd")
    SdB = 10 * np.log10(S + 1e-14)
    fig, (a1, a2) = plt.subplots(
        2, 1, figsize=(16, 9), sharex=True, gridspec_kw={"height_ratios": [3, 1.3]}
    )
    keep = f >= 20
    vmax = np.percentile(SdB[keep], 99.9)
    a1.pcolormesh(tt, f[keep], SdB[keep], shading="auto", cmap="magma", vmin=vmax - 90, vmax=vmax)
    a1.set_yscale("log")
    a1.set_ylim(20, 20000)
    a1.set_ylabel("Hz")
    a1.set_title("audio.wav - spectrogram (mid) with cue markers")
    hop = int(0.05 * sr)
    nb = len(mono) // hop
    rmsdb = 20 * np.log10(
        np.sqrt(np.mean(x[:, : nb * hop].reshape(2, nb, hop) ** 2, axis=(0, 2))) + 1e-9
    )
    a2.plot(np.arange(nb) * 0.05 + 0.025, rmsdb, color="#2a6fdb", lw=1.4)
    a2.set_ylim(-90, 0)
    a2.set_ylabel("RMS dBFS (50 ms)")
    a2.set_xlabel("time (s)")
    a2.grid(alpha=0.25)
    for i, (c, name) in enumerate(CUES):
        for ax in (a1, a2):
            ax.axvline(c, color="#9ad1ff" if ax is a1 else "#888888", lw=0.6, alpha=0.7)
        a1.text(c + 0.03, 20000 * 0.85 ** (i % 6 + 1), name, color="white", fontsize=7, va="top")
    a2.set_xlim(0, DUR)
    fig.tight_layout()
    fig.savefig(png, dpi=110)
    plt.close(fig)
    print("\nspectrogram written:", png)


def main():
    mix, fade = build_mix()
    lufs, peak = integrated_lufs(mix), true_peak_db(mix)
    print(f"pre-master: integrated {lufs:.2f} LUFS, true peak {peak:.2f} dBTP")
    y, gain, maxred = master(mix)
    print(f"master gain {gain:+.2f} dB, limiter max reduction {maxred:.2f} dB")
    pcm = to_int16(y, fade)
    assert pcm.shape == (2, N)
    OUT_WAV.parent.mkdir(exist_ok=True)
    wavfile.write(OUT_WAV, SR, pcm.T.copy())
    verify()


if __name__ == "__main__":
    main()
