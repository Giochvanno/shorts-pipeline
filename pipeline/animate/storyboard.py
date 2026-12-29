"""The storyboard of a drawn video: what the writer (Claude) writes, what the renderer draws.

A storyboard is a list of shots in a fixed vocabulary. Every place, spot, state, action and
sound it may name exists in the library, so a storyboard that passes `problems` can be
drawn. The vocabulary of the places is read from the places themselves (`vocabulary`), so a
new place in the library reaches the writer's prompt by itself.

Times inside a shot are fractions of it, 0 to 1: the writer cannot know how long the voice
will take to say a line, the renderer does. States carry over: a place stays as its last
shot left it (a door left open is still open when the story comes back to it).
"""

import math
import re
import typing
from collections.abc import Mapping, Sequence
from dataclasses import fields
from typing import Annotated, Literal, get_args, get_origin

from pydantic import BaseModel, ConfigDict, Field

from pipeline.animate.canvas import SHORTS, Point
from pipeline.animate.places import PLACES, Place
from pipeline.animate.rig import BONE

Unit = Annotated[float, Field(ge=0.0, le=1.0)]
Option = bool | str

Camera = Literal["wide", "medium", "close"]
Move = Literal["hold", "push_in", "pull_out", "drift"]
Feeling = Literal["calm", "uneasy", "afraid", "terrified"]
Doing = Literal["walk", "look", "reach", "startle", "turn"]
How = Literal["slow", "snap", "flicker", "pulse"]
Cue = Literal[
    "knock", "bang", "creak", "buzz", "message", "chain", "whoosh", "heartbeat", "sting",
    "boom", "silence",
]  # fmt: skip
Hoodie = Literal["blue", "green", "red", "grey", "yellow", "purple", "black"]
Hair = Literal["black", "brown", "blond", "red"]
Skin = Literal["light", "medium", "tan", "dark"]

# How close each camera is, and so how much of the scene the frame shows.
ZOOM: Mapping[str, float] = {"wide": 1.0, "medium": 1.6, "close": 2.6}
# On the hero, the camera looks this many spines above the pelvis: the body, the chest, the face.
LOOK_UP: Mapping[str, float] = {"wide": 0.0, "medium": 0.45, "close": 0.98}
WALK_PX_PER_S = 550.0  # a cautious walk (the hall walk of the first short)
REACH = BONE["upper"] + BONE["fore"] + BONE["hand"] + 90  # the arm, and a lean
SHOULDER = BONE["spine"] * 0.86  # above the pelvis


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Look(_Model):
    """The hero, the same in every shot of a video."""

    hoodie: Hoodie = "blue"
    hair: Hair = "black"
    skin: Skin = "light"


class Setup(_Model):
    """A place as this video uses it: its options, and the state it starts in."""

    options: dict[str, Option] = Field(default_factory=dict)
    state: dict[str, Unit] = Field(default_factory=dict)


class Action(_Model):
    do: Doing
    to: str | None = None  # walk: a stand spot; look: any spot (none: around); reach: a thing
    at: Unit = 0.0


class Hero(_Model):
    at: str  # a stand or sit spot
    facing: Literal["left", "right"] | None = None  # None: towards what they do
    feeling: Feeling = "calm"
    holds: Literal["nothing", "phone"] = "nothing"
    action: Action | None = None


class Change(_Model):
    at: Unit
    set: str  # a state of the shot's place
    to: Unit = 1.0
    how: How = "slow"
    times: int = Field(default=1, ge=1, le=4)  # pulses only


class Sound(_Model):
    cue: Cue
    at: Unit = 0.0


class Message(_Model):
    text: str = Field(min_length=1, max_length=40)
    mine: bool = False
    at: Unit = 0.0


class Phone(_Model):
    contact: str = Field(min_length=1, max_length=20)
    clock: str = Field(pattern=r"^([01]?\d|2[0-3]):[0-5]\d$")
    messages: list[Message] = Field(min_length=1, max_length=4)


class Shot(_Model):
    narration: str = Field(min_length=1)
    show: Literal["room", "phone", "black"] = "room"
    place: str | None = None
    camera: Camera = "wide"
    focus: str | None = None  # a spot, or "hero"; None: the hero, or the middle of the room
    move: Move = "hold"
    hero: Hero | None = None
    changes: list[Change] = Field(default_factory=list, max_length=4)
    sounds: list[Sound] = Field(default_factory=list, max_length=4)
    phone: Phone | None = None
    highlight: str | None = None  # one word of the line, in red


class Storyboard(_Model):
    structure: str
    subject: str | None = Field(default=None, min_length=1, max_length=300)
    look: Look = Look()
    places: dict[str, Setup] = Field(default_factory=dict)
    shots: list[Shot] = Field(min_length=1)

    @property
    def narration(self) -> str:
        return " ".join(shot.narration for shot in self.shots)

    def place(self, name: str) -> Place:
        """The place with this video's options (assumes `problems` found none for it)."""
        setup = self.places.get(name, Setup())
        return PLACES[name](**setup.options)


# ----- what the writer reads -----


def options_of(cls: type[Place]) -> dict[str, tuple[Option, ...]]:
    """The options a storyboard may set: on/off switches and named choices. Colours are
    the series' choice, not the writer's."""
    hints = typing.get_type_hints(cls)
    chosen: dict[str, tuple[Option, ...]] = {}
    for f in fields(cls):
        hint = hints[f.name]
        if hint is bool:
            chosen[f.name] = (True, False)
        elif get_origin(hint) is Literal:
            chosen[f.name] = tuple(get_args(hint))
    return chosen


def vocabulary(names: Sequence[str] | None = None) -> str:
    """The places, as the writer's prompt lists them."""
    lines: list[str] = []
    for name in names or sorted(PLACES):
        cls = PLACES[name]
        default = cls()
        lines.append(f"- {name}: {cls.about}.")
        opts = []
        for opt, values in options_of(cls).items():
            shown = "true/false" if values == (True, False) else " | ".join(map(str, values))
            now = getattr(default, opt)
            opts.append(
                f"{opt} ({shown}; default {str(now).lower() if isinstance(now, bool) else now})"
            )
        if opts:
            lines.append(f"  options: {', '.join(opts)}")
        lines.append("  spots:")
        for key, spot in cls.spots.items():
            way = {1: ", faces right", -1: ", faces left"}.get(spot.facing, "")
            where = f", x {spot.x:g}" if spot.kind == "stand" else ""  # for a walk's time
            lines.append(f"    {key} ({spot.kind}{way}{where}): {spot.note}")
        if cls.states:
            lines.append("  states:")
            for key, control in cls.states.items():
                kind = "pulse" if control.pulse else f"0-1, starts {control.default:g}"
                small = f", small: shows at {control.small}" if control.small else ""
                lines.append(f"    {key} ({kind}{small}): {control.about}")
    return "\n".join(lines)


# ----- the camera, shared with the renderer -----


def facing(hero: Hero, place: Place) -> int:
    """1 right, -1 left: as written, a seat's own way, or towards what the hero does."""
    if hero.facing is not None:
        return 1 if hero.facing == "right" else -1
    spot = place.spots[hero.at]
    if spot.facing:
        return spot.facing
    target = hero.action.to if hero.action is not None else None
    if target is not None and target in place.spots:
        return 1 if place.spots[target].x >= spot.x else -1
    return 1


def focus_point(shot: Shot, place: Place) -> Point:
    """What the camera looks at: a spot, or the hero (the body wide, the chest medium, the
    face close)."""
    if shot.focus is not None and shot.focus != "hero":
        spot = place.spots[shot.focus]
        return spot.x, spot.y
    if shot.hero is None:
        return place.width / 2, SHORTS.height / 2
    x, y = place.pelvis(shot.hero.at)
    up = LOOK_UP[shot.camera] * BONE["spine"] * place.scale
    return x, y - up


def view(shot: Shot, place: Place) -> tuple[Point, float]:
    """The camera's centre and zoom, kept inside the scene."""
    zoom = ZOOM[shot.camera]
    fx, fy = focus_point(shot, place)
    half_h = SHORTS.height / 2 / zoom
    cy = min(max(fy, half_h), SHORTS.height - half_h)
    return (place.pan(fx, zoom), cy), zoom


def in_view(shot: Shot, place: Place, point: Point, margin: float = 0.1) -> bool:
    """Whether a point of the scene is in the frame, away from its edges."""
    (cx, cy), zoom = view(shot, place)
    half_w = SHORTS.width / 2 / zoom * (1 - margin)
    half_h = SHORTS.height / 2 / zoom * (1 - margin)
    return abs(point[0] - cx) <= half_w and abs(point[1] - cy) <= half_h


# ----- the checks -----


def problems(
    board: Storyboard,
    *,
    words_per_second: float,
    shot_pause_s: float,
    max_shot_s: float,
    allowed: Sequence[str] = (),
) -> list[str]:
    """What cannot be drawn as written, or would not read. Empty list = OK.
    allowed: the places the series may use (empty: all of the library)."""
    found: list[str] = []
    usable = set(allowed or PLACES)
    for name, setup in board.places.items():
        found += [f"places.{name}: {p}" for p in _setup_problems(name, setup, usable)]
    states = {name: dict(setup.state) for name, setup in board.places.items() if name in PLACES}
    max_words = math.floor(max_shot_s * words_per_second)
    for number, shot in enumerate(board.shots, start=1):
        words = len(shot.narration.split())
        if words > max_words:
            found.append(
                f"shot {number}: {words} words, at most {max_words} (one short line per shot)"
            )
        seconds = words / words_per_second + shot_pause_s
        found += [
            f"shot {number}: {p}" for p in _shot_problems(board, shot, usable, states, seconds)
        ]
    found += _repeats(board.shots)
    return found


def _setup_problems(name: str, setup: Setup, usable: set[str]) -> list[str]:
    if name not in PLACES:
        return [f"no such place; there are: {', '.join(sorted(PLACES))}"]
    if name not in usable:
        return [f"this series does not use it; it uses: {', '.join(sorted(usable))}"]
    found = []
    cls, choosable = PLACES[name], options_of(PLACES[name])
    for opt, value in setup.options.items():
        if opt not in choosable:
            found.append(f"option {opt!r}: there are: {', '.join(choosable) or 'none'}")
        elif value not in choosable[opt] or type(value) is not type(choosable[opt][0]):
            found.append(f"option {opt!r} is {value!r}, one of: {choosable[opt]}")
    for key in setup.state:
        if key not in cls.states:
            found.append(f"state {key!r}: there are: {', '.join(cls.states) or 'none'}")
        elif cls.states[key].pulse:
            found.append(f"state {key!r} is a pulse, a moment: change it in a shot")
    return found


def _shot_problems(
    board: Storyboard,
    shot: Shot,
    usable: set[str],
    states: dict[str, dict[str, float]],
    seconds: float,
) -> list[str]:
    if shot.highlight is not None and shot.highlight.lower() not in _words(shot.narration):
        found = [f"highlight {shot.highlight!r} is not a word of its line"]
    else:
        found = []
    if shot.show != "room":
        extra = [
            field
            for field, value in (
                ("place", shot.place),
                ("hero", shot.hero),
                ("changes", shot.changes),
                ("focus", shot.focus),
            )
            if value
        ]
        if extra:
            found.append(f"a {shot.show} shot has no {', '.join(extra)}")
        if shot.show == "phone" and shot.phone is None:
            found.append('a phone shot needs "phone": the contact, the clock, the messages')
        if shot.show == "black" and shot.phone is not None:
            found.append('a black shot has no "phone"')
        return found
    if shot.phone is not None:
        found.append('"phone" goes in a phone shot ("show": "phone")')
    if shot.place is None:
        return [*found, 'a room shot needs "place"']
    if shot.place not in PLACES:
        return [*found, f"no place {shot.place!r}; there are: {', '.join(sorted(PLACES))}"]
    if shot.place not in usable:
        return [*found, f"place {shot.place!r} is not one this series uses"]
    try:
        place = board.place(shot.place)
    except TypeError:
        return found  # its options are wrong: reported with the places
    spots = place.spots
    if shot.focus is not None and shot.focus != "hero" and shot.focus not in spots:
        found.append(f"focus {shot.focus!r}: no such spot in {shot.place}")
    if shot.focus == "hero" and shot.hero is None:
        found.append('focus "hero" with no hero in the shot')
    if shot.hero is not None:
        found += _hero_problems(shot.hero, place, shot.place, seconds)
    if not found:
        found += _change_problems(shot, place, states.setdefault(shot.place, {}))
    return found


def _hero_problems(hero: Hero, place: Place, name: str, seconds: float) -> list[str]:
    spots = place.spots
    if hero.at not in spots:
        return [f"hero at {hero.at!r}: no such spot in {name}"]
    spot = spots[hero.at]
    if spot.kind == "thing":
        return [f"hero at {hero.at!r}: that is a thing, not somewhere to stand or sit"]
    found = []
    if spot.facing and hero.facing is not None and facing(hero, place) != spot.facing:
        found.append(
            f"hero at {hero.at!r}: that seat faces {'right' if spot.facing > 0 else 'left'}"
        )
    action = hero.action
    if action is None:
        return found
    if action.do in ("startle", "turn"):
        if action.to is not None:
            found.append(f'"{action.do}" takes no "to"')
        return found
    if action.to is None:
        if action.do != "look":
            found.append(f'"{action.do}" needs "to": a spot of {name}')
        return found
    if action.to not in spots:
        return [*found, f"{action.do} to {action.to!r}: no such spot in {name}"]
    target = spots[action.to]
    if action.do == "walk":
        if spot.kind == "sit":
            found.append("the hero walks from a seat: put them at a stand spot")
        elif target.kind != "stand":
            found.append(f"walk to {action.to!r}: walk to a stand spot")
        elif action.to == hero.at:
            found.append(f"walk to {action.to!r}: the hero is already there")
        else:
            need = abs(target.x - spot.x) / WALK_PX_PER_S
            have = seconds * (1 - action.at)
            if need > have + 0.3:
                found.append(
                    f"walk from {hero.at} to {action.to} takes ~{need:.1f} s, the shot has"
                    f" ~{have:.1f} s left: start it earlier or cut to them arriving"
                )
    if action.do == "reach":
        sx, sy = place.pelvis(hero.at)
        shoulder = (sx, sy - SHOULDER * place.scale)
        distance = math.dist(shoulder, (target.x, target.y))
        if distance > REACH * place.scale:
            found.append(f"reach for {action.to!r}: out of reach from {hero.at}")
    return found


def _change_problems(shot: Shot, place: Place, state: dict[str, float]) -> list[str]:
    """Checks the changes in time order, then leaves `state` as the shot ends."""
    found = []
    name = shot.place
    for change in sorted(shot.changes, key=lambda c: c.at):
        control = place.states.get(change.set)
        if control is None:
            found.append(f"set {change.set!r}: {name} has: {', '.join(place.states) or 'none'}")
            continue
        if control.pulse != (change.how == "pulse"):
            found.append(
                f'set {change.set!r}: use "how": "pulse"'
                if control.pulse
                else f'set {change.set!r}: "pulse" is for moments like a knock'
            )
            continue
        if control.pulse:
            continue
        if change.to > 0:
            why = place.unseen(change.set, state)
            if why:
                found.append(f"set {change.set!r}: {why}")
            if control.small and not _close_on(shot, place, control.small):
                found.append(
                    f"set {change.set!r}: too small to read in this frame: camera medium or"
                    f" close, with focus on {control.small}"
                )
        state[change.set] = change.to
    return found


def _close_on(shot: Shot, place: Place, spot: str) -> bool:
    s = place.spots[spot]
    return shot.camera != "wide" and in_view(shot, place, (s.x, s.y), margin=0.25)


def _repeats(shots: Sequence[Shot]) -> list[str]:
    """Two shots in a row framed the same way read as one long shot."""
    found = []
    for number in range(1, len(shots)):
        a, b = shots[number - 1], shots[number]
        if a.show != "room" and a.show == b.show:
            found.append(f"shots {number} and {number + 1} are both {a.show} shots")
        elif a.show == b.show == "room" and (a.place, a.camera, a.focus) == (
            b.place,
            b.camera,
            b.focus,
        ):
            found.append(
                f"shots {number} and {number + 1} have the same frame ({a.place}, {a.camera}):"
                " change the camera or the focus"
            )
    return found


def _words(text: str) -> set[str]:
    return set(re.findall(r"[\w']+", text.lower()))


# ----- one line per shot, for the director and the video's script -----


def describe(shot: Shot) -> str:
    """The shot in a sentence or two: what the frame shows and what happens in it."""
    if shot.show == "black":
        return "Black screen." + _sounds(shot)
    if shot.show == "phone" and shot.phone is not None:
        phone = shot.phone
        said = "; ".join(
            f'{"me" if m.mine else phone.contact}: "{m.text}" ({m.at:.0%})' for m in phone.messages
        )
        return (
            f"The phone's screen, a chat with {phone.contact} at {phone.clock}: {said}."
            + _sounds(shot)
        )
    parts = [f"{shot.place}, {shot.camera}" + (f" on {shot.focus}" if shot.focus else "")]
    if shot.move != "hold":
        parts[0] += f", {shot.move.replace('_', ' ')}"
    if shot.hero is not None:
        hero = shot.hero
        holds = " holding the phone" if hero.holds == "phone" else ""
        line = f"the hero ({hero.feeling}) is at {hero.at}{holds}"
        if hero.action is not None:
            act = hero.action
            if act.to:
                did = f"{act.do}s to {act.to}" if act.do == "walk" else f"{act.do}s {act.to}"
            else:
                did = "looks around" if act.do == "look" else f"{act.do}s"
            line += f", then {did} ({act.at:.0%})"
        parts.append(line)
    for change in sorted(shot.changes, key=lambda c: c.at):
        if change.how == "pulse":
            parts.append(f"{change.set} x{change.times} ({change.at:.0%})")
        else:
            parts.append(f"{change.set} to {change.to:g}, {change.how} ({change.at:.0%})")
    return "; ".join(parts) + "." + _sounds(shot)


def _sounds(shot: Shot) -> str:
    if not shot.sounds:
        return ""
    return " Sounds: " + ", ".join(f"{s.cue} ({s.at:.0%})" for s in shot.sounds) + "."
