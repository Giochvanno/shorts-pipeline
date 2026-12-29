"""Time to motion: easing, keyframed poses, springs and smooth wobble. All pure functions."""

import itertools
import math
from collections.abc import Callable, Mapping, Sequence

Pose = dict[str, float]
Ease = Callable[[float], float]


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if x < lo else hi if x > hi else x


def lerp(a: float, b: float, k: float) -> float:
    return a + (b - a) * k


def smooth(x: float) -> float:
    """Smoothstep: eases in and out, 0 below 0 and 1 above 1."""
    x = clamp(x)
    return x * x * (3 - 2 * x)


def seg(t: float, start: float, end: float) -> float:
    """0 before `start`, 1 after `end`, smooth in between."""
    return smooth((t - start) / (end - start))


def ease_in(x: float) -> float:
    x = clamp(x)
    return x**3


def ease_out(x: float) -> float:
    x = clamp(x)
    return 1 - (1 - x) ** 3


def back_out(x: float, overshoot: float = 1.70158) -> float:
    """Overshoots a little and settles: for snappy moves (a pop, a head turn)."""
    x = clamp(x) - 1
    return 1 + (overshoot + 1) * x**3 + overshoot * x**2


def mix_pose(a: Mapping[str, float], b: Mapping[str, float], k: float) -> Pose:
    return {joint: lerp(value, b.get(joint, value), k) for joint, value in a.items()}


def keyed(keys: Sequence[tuple[float, Mapping[str, float]]], t: float, ease: Ease = smooth) -> Pose:
    """The pose at time t from (time, pose) keys in time order, eased between neighbours."""
    if not keys:
        raise ValueError("no keys")
    if t <= keys[0][0]:
        return dict(keys[0][1])
    for (t0, p0), (t1, p1) in itertools.pairwise(keys):
        if t < t1:
            return mix_pose(p0, p1, ease((t - t0) / (t1 - t0)))
    return dict(keys[-1][1])


def wobble(t: float, seed: float, hz: float = 1.0) -> float:
    """Smooth pseudo-random motion in about -1..1, for handheld drift and trembling."""
    return (
        math.sin(t * hz * 2.1 + seed) * 0.5
        + math.sin(t * hz * 3.7 + seed * 1.7) * 0.3
        + math.sin(t * hz * 6.3 + seed * 2.3) * 0.2
    )


def decay_osc(t: float, start: float, hz: float = 6.0, damp: float = 5.0) -> float:
    """A damped spring set off at `start` (0 before it): a knock, a flinch, a swinging chain."""
    if t < start:
        return 0.0
    d = t - start
    return math.exp(-d * damp) * math.sin(d * hz * 2 * math.pi)


def typed(t: float, start: float, chars_per_s: float = 16.0) -> float:
    """How many characters of a typed caption show at t (negative before it starts)."""
    return (t - start) * chars_per_s if t >= start else -1.0
