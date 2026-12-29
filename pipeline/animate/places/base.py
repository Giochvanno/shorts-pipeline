"""What every place has: where the floor is, where people stand, named spots, its lights.

A place is drawn in scene coordinates: y as in the frame (1920 high) and x from 0 to its
width, which can be wider than the frame for the camera to pan along. Its options (colours,
a lamp on or off, the moon in the window) are dataclass fields, fixed for a whole video, so
one room can look different from video to video. Its state (a knock shaking the door, a lamp
flickering, a gap opening) changes every frame and comes in as numbers, usually 0 to 1;
`states` names the ones a place reads (each a Control), and anything missing takes its
default. The notes on places, spots and states are what the storyboard writer reads.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

from pipeline.animate.canvas import RGB, SHORTS, Ctx, Point, Size
from pipeline.animate.ink import Ink
from pipeline.animate.light import LightMap
from pipeline.animate.rig import standing_pelvis
from pipeline.animate.shapes import PathFn
from pipeline.animate.timing import clamp

State = Mapping[str, float]
SpotKind = Literal["stand", "sit", "thing"]
Facing = Literal[-1, 0, 1]


@dataclass(frozen=True, slots=True)
class Spot:
    """A named point. stand: the floor under a character's feet; sit: where the pelvis goes
    on a seat; thing: an object to look at, reach for or cut to (a door, a lamp).
    note says what it is, for the storyboard; a seat faces one way (1 right, -1 left)."""

    x: float
    y: float
    kind: SpotKind = "stand"
    note: str = ""
    facing: Facing = 0


@dataclass(frozen=True, slots=True)
class Control:
    """A state a place reads every frame. A level goes from 0 to 1 and stays; a pulse is a
    moment (a knock) that dies away. small: the spot it shows at, when it only reads close."""

    about: str
    default: float = 0.0
    pulse: bool = False
    small: str | None = None


@dataclass(frozen=True)
class Place:
    name: ClassVar[str] = ""
    width: ClassVar[float] = SHORTS.width
    floor: ClassVar[float] = 1352.0  # where the wall meets the floor
    stand: ClassVar[float] = 1440.0  # the line characters stand on, in front of the furniture
    scale: ClassVar[float] = 1.0  # a character's size here
    about: ClassVar[str] = ""  # one line, for the storyboard
    spots: ClassVar[Mapping[str, Spot]] = {}
    states: ClassVar[Mapping[str, Control]] = {}

    def draw(self, c: Ctx, ink: Ink, t: float, state: State) -> None:
        """The room, before any character: call ink.begin(t) first."""
        raise NotImplementedError

    def ambient(self, state: State) -> RGB:
        """The light everywhere, for LightMap(ambient, size)."""
        raise NotImplementedError

    def light(self, lm: LightMap, t: float, state: State) -> None:
        """The room's own lights, onto a map already looking through the shot's camera."""
        raise NotImplementedError

    def level(self, state: State, key: str) -> float:
        """A state's value this frame, or its default."""
        return float(state.get(key, self.states[key].default))

    def unseen(self, key: str, state: State) -> str | None:
        """Why turning `key` up would not show in this state (a lamp that is off), or None."""
        return None

    def pelvis(self, spot: str | Spot, s: float | None = None) -> Point:
        """Where a character's pelvis goes to stand or sit at a spot."""
        sp = self.spots[spot] if isinstance(spot, str) else spot
        if sp.kind == "sit":
            return sp.x, sp.y
        return sp.x, standing_pelvis(sp.y, self.scale if s is None else s)

    def pan(self, x: float, zoom: float, size: Size = SHORTS) -> float:
        """A camera centre near x that never shows past the scene's left or right edge."""
        half = size.width / 2 / zoom
        if self.width <= 2 * half:
            return self.width / 2
        return clamp(x, half, self.width - half)


def path(shape: Callable[..., None], *args: Any) -> PathFn:
    """shape(c, *args) as a path for ink.part, safe to make in a loop."""
    return lambda c: shape(c, *args)
