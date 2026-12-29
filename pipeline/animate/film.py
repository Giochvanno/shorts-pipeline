"""A drawn video from its storyboard: what is on screen, and what is heard, at any moment.

The storyboard says what happens in each shot; the voice says when (each shot's span, from
pipeline/steps/drawn.py). This turns both into frames and sounds, as functions of time:

- each place's state through the whole video (`Timeline`): changes ease in, flicker or
  pulse, and a place stays as its last shot left it;
- the hero (`hero_at`): sitting or standing at their spot, how they feel, the phone they
  hold, and their one action (a walk with its gait and footsteps, a look, a reach by IK,
  a startle, a turn);
- the camera: the shot's framing and move, following a walking hero a beat behind, shaken
  by knocks and scares;
- the light: the place's own, and the phone's on the hero's face;
- the sounds: the storyboard's cues, and the ones things make themselves (knocks on the
  door, footsteps, incoming messages).

Every frame is drawn from its time alone, so frames can be drawn in any order, in parallel.
"""

import dataclasses
import math
import zlib
from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from pipeline.animate import storyboard as sb
from pipeline.animate.canvas import (
    RGB,
    SHORTS,
    Ctx,
    Frame,
    Point,
    Size,
    camera,
    new_canvas,
    to_bgr,
    u8,
)
from pipeline.animate.ink import Ink, contact, glow
from pipeline.animate.light import LightMap
from pipeline.animate.phone import Bubble, Chat
from pipeline.animate.places import Place
from pipeline.animate.post import Effects, Post
from pipeline.animate.rig import BONE, REST, Character, bob, fk, ik_arm, walk_pose
from pipeline.animate.shapes import rrect
from pipeline.animate.sound import Hit
from pipeline.animate.timing import Pose, clamp, decay_osc, lerp, smooth, wobble

# Seated, hands on the knees (the couch in the first short).
SIT: Pose = dict(REST, lean=-5, neck=-10, sh_n=32, el_n=48, wr_n=10, sh_f=26, el_f=52, wr_f=10,
                 hip_n=86, kn_n=-76, an_n=-4, hip_f=82, kn_f=-72, an_f=-4)  # fmt: skip
# Both hands up, reading the phone.
HOLD: Pose = {"lean": 12, "neck": 24, "sh_n": 34, "el_n": 120, "wr_n": -8, "sh_f": 40,
              "el_f": 96, "wr_f": -4, "look": 0.6, "lookv": 0.4}  # fmt: skip
FEEL: Mapping[str, Pose] = {
    "calm": {"eye": 0.85, "brow": 0.0, "mouth": 0.0, "lean": 0.0},
    "uneasy": {"eye": 1.0, "brow": -0.35, "mouth": 0.0, "lean": 3.0},
    "afraid": {"eye": 1.3, "brow": -0.8, "mouth": 0.18, "lean": -3.0},
    "terrified": {"eye": 1.5, "brow": -1.1, "mouth": 0.35, "lean": -6.0},
}
HOODIE: Mapping[str, RGB] = {
    "blue": (0.27, 0.38, 0.58), "green": (0.28, 0.44, 0.34), "red": (0.60, 0.22, 0.22),
    "grey": (0.45, 0.45, 0.48), "yellow": (0.76, 0.62, 0.26), "purple": (0.42, 0.30, 0.55),
    "black": (0.17, 0.17, 0.19),
}  # fmt: skip
HAIR: Mapping[str, RGB] = {"black": (0.13, 0.11, 0.11), "brown": (0.32, 0.20, 0.13),
                           "blond": (0.78, 0.64, 0.38), "red": (0.55, 0.22, 0.12)}  # fmt: skip
SKIN: Mapping[str, RGB] = {"light": (0.93, 0.84, 0.76), "medium": (0.82, 0.66, 0.52),
                           "tan": (0.70, 0.52, 0.38), "dark": (0.45, 0.31, 0.23)}  # fmt: skip

CHANGE_S: Mapping[str, float] = {"snap": 0.12, "slow": 1.2, "flicker": 0.7}
KNOCK_GAP_S, KNOCK_S = 0.22, 0.12  # knocks in a pulse; how long the door jumps
STRIDE_PX = sb.WALK_PX_PER_S * 0.45  # a step every 0.45 s
FOLLOW_LAG_S = 0.3  # a camera on a walking hero follows a beat behind, like a person
FADE_IN_S, FADE_OUT_S = 0.3, 0.8
# A room shot is lifted (a gamma, the same for the whole shot) until the middle of the
# picture reaches this mean level: video 24 had four door shots near black on a phone.
# Dark stays dark, only it reads; a flicker in the shot still flickers.
EXPOSURE_TARGET, EXPOSURE_MAX = 80.0, 1.9  # measured before post: paper and vignette take ~1/5


@dataclass(frozen=True, slots=True)
class Span:
    """When a shot is on screen, in seconds of the video."""

    start: float
    end: float

    @property
    def seconds(self) -> float:
        return self.end - self.start

    def at(self, fraction: float) -> float:
        return self.start + fraction * self.seconds


def spans(counts: Sequence[int], fps: int) -> list[Span]:
    """Frames per shot -> each shot's span."""
    out, frame = [], 0
    for count in counts:
        out.append(Span(frame / fps, (frame + count) / fps))
        frame += count
    return out


# ----- the places' state -----


@dataclass(frozen=True, slots=True)
class Event:
    at_s: float
    key: str
    to: float
    how: str
    times: int = 1


class Timeline:
    """One place's state through the whole video."""

    def __init__(self, place: Place, start: Mapping[str, float], events: Sequence[Event]) -> None:
        self.place = place
        self.start = dict(start)
        self.events = sorted(events, key=lambda e: e.at_s)
        self.knocks = {
            key: sorted(e.at_s + k * KNOCK_GAP_S for e in self.events if e.key == key
                        for k in range(e.times))
            for key, control in place.states.items() if control.pulse
        }  # fmt: skip

    def state(self, t: float) -> dict[str, float]:
        out = {}
        for key, control in self.place.states.items():
            if control.pulse:
                out[key] = sum(
                    max(0.0, 1 - (t - k) / KNOCK_S)
                    for k in self.knocks[key]
                    if 0 <= t - k < KNOCK_S
                )
            else:
                out[key] = self._level(key, t, self.start.get(key, control.default))
        return out

    def _level(self, key: str, t: float, value: float) -> float:
        for e in self.events:
            if e.at_s > t:
                break
            if e.key != key:
                continue
            p = (t - e.at_s) / CHANGE_S[e.how]
            if p >= 1:
                value = e.to
            elif e.how == "flicker":  # on and off a few times, then it settles
                value = e.to if _noise(key, int(t * 15)) > 0.45 + 0.4 * (1 - p) else value
            else:
                value = lerp(value, e.to, smooth(p))
        return value

    def shake(self, t: float) -> Point:
        """The camera's jolt from knocks on this place's door."""
        x = y = 0.0
        for times in self.knocks.values():
            for k in times:
                if 0 <= t - k < 0.8:
                    x += decay_osc(t, k, 9.0, 9.0) * 9
                    y += decay_osc(t, k + 0.01, 7.0, 9.0) * 6
        return x, y


def _noise(key: str, tick: int) -> float:
    """0..1, the same in every process (str hashes are not: they are salted per run)."""
    return (zlib.crc32(key.encode()) * 7919 + tick * 104729) % 1000 / 1000


# ----- the hero -----


@dataclass(frozen=True, slots=True)
class HeroAt:
    pose: Pose
    x: float  # the pelvis
    y: float
    floor: float  # where their feet stand
    facing: float  # 1 right, -1 left, between while turning
    scale: float
    standing: bool
    phone: bool


def hero_at(hero: sb.Hero, place: Place, span: Span, t: float) -> HeroAt:
    spot = place.spots[hero.at]
    s = place.scale
    sitting = spot.kind == "sit"
    x, y = place.pelvis(hero.at)
    face = float(sb.facing(hero, place))
    pose: Pose = dict(SIT if sitting else REST)
    if hero.holds == "phone":
        pose.update(HOLD)
    feel = FEEL[hero.feeling]
    pose.update(eye=feel["eye"], brow=feel["brow"], mouth=feel["mouth"])
    pose["lean"] += feel["lean"] + 0.6 * math.sin(t * 1.6)  # breathing
    if hero.feeling == "terrified":
        pose["lean"] += math.sin(t * 23) * 0.7
    else:
        pose["blink"] = 0.1 if (t + 0.7) % 3.3 < 0.12 else 1.0
    action = hero.action
    if action is not None:
        since = t - span.at(action.at)
        x, y, face = _act(action, pose, place, (x, y), face, since, s, hero.holds == "phone")
    return HeroAt(pose, x, y, spot.y, face, s, not sitting, hero.holds == "phone")


def _act(action: sb.Action, pose: Pose, place: Place, at: Point, face: float, since: float,
         s: float, holds: bool) -> tuple[float, float, float]:  # fmt: skip
    """The action at `since` seconds after it starts: changes the pose, returns where."""
    x, y = at
    target = place.spots[action.to] if action.to else None
    if action.do == "walk" and target is not None:
        distance = abs(target.x - x)
        seconds = distance / sb.WALK_PX_PER_S * 1.1
        direction = 1.0 if target.x >= x else -1.0
        if since <= 0:
            return x, y, face
        if since >= seconds:
            return target.x, y, direction
        p = since / seconds
        done = distance * p * p * (3 - 2 * p)  # starts and stops gently
        phase = math.pi / 2 + math.pi * done / STRIDE_PX
        amp = clamp(min(since, seconds - since) / 0.35)
        arms = {k: pose[k] for k in ("sh_n", "el_n", "wr_n", "sh_f", "el_f", "wr_f")}
        pose.update(walk_pose(phase, amp, pose))
        if holds:  # the arms stay up with the phone
            pose.update(arms)
        return x + direction * done, y + bob(phase, amp), direction
    if since < 0:
        return x, y, face
    k = smooth(clamp(since / 0.4))
    if action.do == "turn":
        return x, y, face * math.cos(math.pi * clamp(since / 0.25))
    if action.do == "startle":
        jolt = math.sin(min(since * 12, math.pi / 2)) * math.exp(-since * 3)
        pose["lean"] -= 14 * jolt
        pose["neck"] = pose.get("neck", 0) - 10 * jolt
        if since < 1.5:
            pose.update(eye=max(pose["eye"], 1.45), brow=-1.0, mouth=max(pose["mouth"], 0.3))
        return x, y - 14 * jolt, face
    if action.do == "look":
        if target is None:  # looking around
            pose["look"] = lerp(pose.get("look", 0), math.sin(since * 2.2) * 0.9, k)
            pose["neck"] = pose.get("neck", 0) + 4 * math.sin(since * 1.1) * k
            return x, y, face
        head = (x, y - (BONE["spine"] + BONE["neck"] + BONE["R"]) * s)
        aim = (target.x, target.y - (560 * s if target.kind == "stand" else 0))
        if (aim[0] - head[0]) * face < 0:  # behind them: they turn first
            face = -face
        angle = math.degrees(math.atan2(aim[1] - head[1], abs(aim[0] - head[0]) or 1))
        pose["neck"] = lerp(pose.get("neck", 0), clamp(angle * 0.7, -25, 35), k)
        pose["look"] = lerp(pose.get("look", 0), 0.8, k)
        pose["lookv"] = lerp(pose.get("lookv", 0), clamp(angle / 40, -1, 1), k)
        return x, y, face
    if action.do == "reach" and target is not None:
        if (target.x - x) * face < 0:
            face = -face
        reach = smooth(clamp(since / 0.6))
        pose["lean"] += 8 * reach
        shoulder = fk(pose, s).joints["shoulder"]
        goal = ((target.x - x) * face, target.y - y)
        a1, bend = ik_arm(shoulder, goal, BONE["upper"] * s, BONE["fore"] * s)
        pose["sh_n"] = lerp(pose["sh_n"], a1, reach)
        pose["el_n"] = lerp(pose["el_n"], bend, reach)
        pose["wr_n"] = lerp(pose["wr_n"], 10, reach)
    return x, y, face


def phone_side(c: Ctx, ink: Ink, lit: float) -> None:
    """A phone seen edge-on at the origin, long axis vertical, its screen facing -x."""
    rrect(c, -8, -46, 16, 92, 6)
    c.set_source_rgb(0.08, 0.08, 0.1)
    c.fill()
    if lit > 0:
        ink.line(c, [(-8, -40), (-8, 40)], 4, (0.75, 0.88, 1.0), lit)
        glow(c, -30, 0, 90, (0.55, 0.75, 1.0), 0.35 * lit)


# ----- the film -----


class Film:
    """Every frame of a drawn video. size and scale: draw smaller (a draft) and scale up."""

    def __init__(self, board: sb.Storyboard, shot_spans: Sequence[Span], *, fps: int = 30,
                 scale: float = 1.0, seed: int = 0) -> None:  # fmt: skip
        if len(shot_spans) != len(board.shots):
            raise ValueError("one span per shot")
        self.board, self.spans, self.fps, self.scale, self.seed = (
            board,
            list(shot_spans),
            fps,
            scale,
            seed,
        )
        self.size = Size(round(SHORTS.width * scale), round(SHORTS.height * scale))
        self.duration = self.spans[-1].end
        self.starts = [span.start for span in self.spans]
        self.hero = Character(
            hoodie=HOODIE[board.look.hoodie], hair=HAIR[board.look.hair], skin=SKIN[board.look.skin]
        )
        used = {shot.place for shot in board.shots if shot.place is not None}
        self.places = {name: board.place(name) for name in sorted(used)}
        events: dict[str, list[Event]] = {name: [] for name in self.places}
        for shot, span in zip(board.shots, self.spans, strict=True):
            if shot.place is None:
                continue
            events[shot.place] += [
                Event(span.at(ch.at), ch.set, ch.to, ch.how, ch.times) for ch in shot.changes
            ]
        self.timelines = {
            name: Timeline(place, board.places.get(name, sb.Setup()).state, events[name])
            for name, place in self.places.items()
        }
        self.chats = {
            k: Chat(shot.phone.contact, shot.phone.clock,
                    [Bubble(m.text, m.mine, span.at(m.at)) for m in shot.phone.messages])
            for k, (shot, span) in enumerate(zip(board.shots, self.spans, strict=True))
            if shot.phone is not None
        }  # fmt: skip
        self.stings = [
            span.at(cue.at)
            for shot, span in zip(board.shots, self.spans, strict=True)
            for cue in shot.sounds
            if cue.cue == "sting"
        ]
        self._post: Post | None = None
        self._gamma: dict[int, float] = {}

    @property
    def frames(self) -> int:
        return round(self.duration * self.fps)

    def shot_at(self, t: float) -> int:
        return max(0, bisect_right(self.starts, t) - 1)

    def frame(self, index: int) -> Frame:
        """Frame `index`, BGR, 1080 x 1920 whatever the scale it was drawn at."""
        t = index / self.fps
        k = self.shot_at(t)
        shot, span = self.board.shots[k], self.spans[k]
        fx = Effects(fade=clamp(min(t / FADE_IN_S, (self.duration - t) / FADE_OUT_S)))
        if shot.show == "phone":
            frame = self.chats[k].frame(Ink(sketch=True), t, self.hero.skin, self.hero.hoodie)
            if self.scale != 1:
                frame = u8(
                    cv2.resize(
                        frame, (self.size.width, self.size.height), interpolation=cv2.INTER_AREA
                    )
                )
        elif shot.show == "black":
            frame = np.zeros((self.size.height, self.size.width, 3), np.uint8)
        else:
            frame, fx = self._room(shot, span, t, fx)
            frame = _lift(frame, self._exposure(k))
        hit = max((1 - (t - s) / 0.25 for s in self.stings if 0 <= t - s < 0.25), default=0.0)
        if hit > 0:  # the scare jolts the picture apart for a moment
            fx = dataclasses.replace(fx, chroma=max(fx.chroma, round(6 * hit * self.scale) or 1))
        if self._post is None:
            self._post = Post(self.size, paper=True, seed=self.seed % 2**31)
        frame = self._post(frame, index, fx)
        if self.scale != 1:
            frame = u8(
                cv2.resize(frame, (SHORTS.width, SHORTS.height), interpolation=cv2.INTER_LINEAR)
            )
        return frame

    def _room(self, shot: sb.Shot, span: Span, t: float, fx: Effects) -> tuple[Frame, Effects]:
        assert shot.place is not None
        name = shot.place
        place, timeline = self.places[name], self.timelines[name]
        if (
            shot.hero is not None
            and shot.hero.holds == "phone"
            and "phone" in sb.options_of(type(place))
        ):
            place = dataclasses.replace(place, phone=False)  # type: ignore[call-arg]  # in their hand
        state = timeline.state(t)
        hero = hero_at(shot.hero, place, span, t) if shot.hero is not None else None
        centre, zoom = self._camera(shot, place, span, t)
        shake = timeline.shake(t)
        hand = wobble(t, 1.0, 0.6) * 3, wobble(t, 2.0, 0.6) * 3
        jolt = self._startle_shake(shot, span, t) + sum(
            decay_osc(t, s, 11.0, 7.0) * 10 for s in self.stings if 0 <= t - s < 0.6
        )
        sx, sy = (shake[0] + hand[0] + jolt) * self.scale, (shake[1] + hand[1]) * self.scale
        surface, c = new_canvas(self.size)
        camera(c, self.size, zoom * self.scale, centre, 0.0, (sx, sy))
        ink = Ink(sketch=True)
        ink.begin(t)
        place.draw(c, ink, t, state)
        hand_xy: Point | None = None
        if hero is not None:
            hand_xy = self._draw_hero(c, ink, hero)
        frame = to_bgr(surface)
        lm = LightMap(place.ambient(state), self.size)
        camera(lm.c, self.size, zoom * self.scale, centre, 0.0, (sx, sy))
        place.light(lm, t, state)
        if hand_xy is not None and hero is not None:  # the screen lights their face
            lm.point(*hand_xy, 430, (0.60, 0.78, 1.15), 1.45)
            face_xy = hand_xy[0] - 160 * hero.facing, hand_xy[1] - 200
            lm.point(*face_xy, 700, (0.45, 0.58, 0.9), 0.8)
        frame = lm.apply(frame, blur=max(1.0, 9 * self.scale))
        knock = max(state.get(key, 0.0) for key in timeline.knocks) if timeline.knocks else 0.0
        if knock > 0.3:
            fx = dataclasses.replace(fx, chroma=max(1, round(3 * self.scale)))
        return frame, fx

    def _exposure(self, k: int) -> float:
        """The gamma that lifts shot k: measured once, on its middle frame, so every frame
        of the shot (in any process) gets the same."""
        if k not in self._gamma:
            shot, span = self.board.shots[k], self.spans[k]
            frame, _ = self._room(shot, span, span.at(0.5), Effects())
            grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            h = grey.shape[0]
            mean = float(grey[h // 4 : 3 * h // 4].mean())
            gamma = 1.0
            if 1.0 < mean < EXPOSURE_TARGET:  # (mean / 255) ** (1 / gamma) = target / 255
                gamma = math.log(mean / 255) / math.log(EXPOSURE_TARGET / 255)
            self._gamma[k] = min(max(gamma, 1.0), EXPOSURE_MAX)
        return self._gamma[k]

    def _draw_hero(self, c: Ctx, ink: Ink, hero: HeroAt) -> Point | None:
        """The hero, their contact shadows and the phone in their hand; the hand, if lit."""
        if hero.standing:  # a shadow under each foot, fainter as it lifts
            j = fk(hero.pose, hero.scale).joints
            for side in ("n", "f"):
                foot = hero.x + (j[f"ankle_{side}"][0] + j[f"toe_{side}"][0]) / 2 * hero.facing
                sole = hero.y + max(j[f"ankle_{side}"][1], j[f"toe_{side}"][1]) + 24 * hero.scale
                fade = clamp(1 - (hero.floor - sole) / 60, 0.2, 1)
                contact(c, foot, hero.floor + 4, 70 * hero.scale, 12 * hero.scale, 0.55 * fade)

        def phone(k: Ctx, at: Point, angle: float) -> None:
            k.save()
            k.translate(at[0] + 6, at[1] - 8)
            k.rotate(0.32)
            phone_side(k, ink, 1.0)
            k.restore()

        light = (8.0, 4.0) if hero.phone else (7.0, -5.0)
        sk = self.hero.draw(c, ink, hero.pose, hero.x, hero.y, hero.scale, facing=hero.facing,
                            light=light, hand_item=phone if hero.phone else None)  # fmt: skip
        if not hero.phone:
            return None
        hx, hy = sk.joints["hand_n"]
        return hero.x + hx * hero.facing, hero.y + hy

    def _camera(self, shot: sb.Shot, place: Place, span: Span, t: float) -> tuple[Point, float]:
        zoom = sb.ZOOM[shot.camera]
        p = clamp((t - span.start) / max(span.seconds, 1e-6))
        if shot.move == "push_in":
            zoom *= 1 + 0.1 * smooth(p)
        elif shot.move == "pull_out":
            zoom *= 1.1 - 0.1 * smooth(p)
        if shot.hero is not None and shot.focus in (None, "hero"):
            behind = hero_at(shot.hero, place, span, max(span.start, t - FOLLOW_LAG_S))
            up = (
                {"wide": 0.0, "medium": 0.45, "close": 0.98}[shot.camera]
                * BONE["spine"]
                * place.scale
            )
            fx, fy = behind.x, behind.y - up
        else:
            fx, fy = sb.focus_point(shot, place)
        if shot.move == "drift":
            fx += lerp(-40, 40, p) / zoom
        half_h = SHORTS.height / 2 / zoom
        return (place.pan(fx, zoom), min(max(fy, half_h), SHORTS.height - half_h)), zoom

    @staticmethod
    def _startle_shake(shot: sb.Shot, span: Span, t: float) -> float:
        action = shot.hero.action if shot.hero is not None else None
        if action is None or action.do != "startle":
            return 0.0
        return decay_osc(t, span.at(action.at), 10.0, 6.0) * 6

    # ----- sound -----

    def sounds(self) -> tuple[list[Hit], list[tuple[float, float]]]:
        """Every sound of the video, and the windows where the music drops out."""
        hits: list[Hit] = []
        quiet: list[tuple[float, float]] = []
        for shot, span in zip(self.board.shots, self.spans, strict=True):
            for cue in shot.sounds:
                if cue.cue == "silence":
                    quiet.append((span.at(cue.at), span.end))
                else:
                    hits.append(Hit(cue.cue, span.at(cue.at), far=cue.cue == "knock"))
            if shot.phone is not None:
                hits += [Hit("message", span.at(m.at)) for m in shot.phone.messages if not m.mine]
            if shot.hero is not None and shot.place is not None:
                hits += self._footsteps(shot.hero, self.places[shot.place], span)
        for timeline in self.timelines.values():
            for times in timeline.knocks.values():
                hits += [Hit("knock", k, pan=0.45) for k in times]
        return sorted(hits, key=lambda h: h.at_s), quiet

    @staticmethod
    def _footsteps(hero: sb.Hero, place: Place, span: Span) -> list[Hit]:
        action = hero.action
        if action is None or action.do != "walk" or action.to is None:
            return []
        start, end = place.spots[hero.at].x, place.spots[action.to].x
        distance = abs(end - start)
        seconds = distance / sb.WALK_PX_PER_S * 1.1
        steps = []
        for k in range(1, int(distance / STRIDE_PX) + 1):
            # when the eased walk has covered k strides: invert done = d p^2 (3 - 2p)
            ps = np.linspace(0, 1, 400)
            p = float(ps[np.searchsorted(distance * ps * ps * (3 - 2 * ps), k * STRIDE_PX)])
            at = span.at(action.at) + p * seconds
            if at < span.end:
                steps.append(
                    Hit(
                        "footstep",
                        at,
                        pan=lerp(-0.3, 0.3, (start + (end - start) * p) / place.width),
                    )
                )
        return steps


def _lift(frame: Frame, gamma: float) -> Frame:
    """Mid-tones up by a gamma: black stays black and white stays white."""
    if gamma <= 1.0:
        return frame
    lut = (np.power(np.arange(256) / 255.0, 1 / gamma) * 255).astype(np.uint8)
    return u8(cv2.LUT(frame, lut))
