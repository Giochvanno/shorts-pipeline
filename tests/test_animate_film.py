"""The drawn film: sounds, the phone chat, the places' state over time, the hero, the frames."""

import itertools
import math
from typing import Any

import numpy as np
import pytest

from pipeline.animate import sound
from pipeline.animate import storyboard as sb
from pipeline.animate.film import (
    STRIDE_PX,
    Event,
    Film,
    Span,
    Timeline,
    hero_at,
    spans,
)
from pipeline.animate.phone import BOTTOM_Y, Bubble, Chat
from pipeline.animate.places import Bedroom, Hallway, LivingRoom
from pipeline.animate.rig import fk

# ----- sounds -----


@pytest.mark.parametrize("name", sorted(sound.SOUNDS))
def test_every_sound_is_short_finite_full_scale_and_repeatable(name: str) -> None:
    a, b = sound.SOUNDS[name](7), sound.SOUNDS[name](7)
    assert np.array_equal(a, b)
    assert 0.1 * sound.SR < len(a) < 4 * sound.SR
    assert np.all(np.isfinite(a))
    assert np.max(np.abs(a)) == pytest.approx(1.0)
    assert not np.array_equal(a, sound.SOUNDS[name](8))  # another seed, another take


def test_a_resonance_rings_after_its_impulse_never_before() -> None:
    x = np.zeros(4800)
    x[2400] = 1.0
    y = sound.ring(x, 800, 12)
    peak = np.max(np.abs(y))
    assert peak > 0 and np.max(np.abs(y[:2390])) < 1e-9 * peak
    assert np.argmax(np.abs(y)) > 2400


def test_the_track_puts_each_sound_at_its_time_and_side() -> None:
    bed = sound.track([sound.Hit("knock", 0.5, pan=1.0), sound.Hit("sting", 1.5)], 3.0, seed=1)
    assert bed.shape == (2, 3 * sound.SR)
    first = np.argmax(np.abs(bed[1]) > 0.01) / sound.SR
    assert first == pytest.approx(0.5, abs=0.01)
    knock = slice(int(0.5 * sound.SR), int(1.0 * sound.SR))
    assert np.abs(bed[0, knock]).max() < 0.01 < np.abs(bed[1, knock]).max()  # right only
    assert np.abs(bed[:, : int(0.49 * sound.SR)]).max() == 0.0
    far = sound.track([sound.Hit("knock", 0.5, far=True)], 3.0, seed=1)
    assert np.abs(far).max() < np.abs(sound.track([sound.Hit("knock", 0.5)], 3.0, 1)).max()


def test_music_drops_out_in_silence_and_comes_back() -> None:
    music = np.ones(4 * sound.SR, dtype=np.float32)
    hushed = sound.hush(music, [(1.0, 2.0)])
    assert hushed[int(0.9 * sound.SR)] == pytest.approx(1.0)
    assert hushed[int(1.5 * sound.SR)] == 0.0
    assert 0 < hushed[int(2.3 * sound.SR)] < 1  # coming back slowly
    assert hushed[int(3.5 * sound.SR)] == pytest.approx(1.0)


# ----- the phone -----


def test_a_chat_keeps_its_newest_message_just_above_the_captions() -> None:
    chat = Chat("Sam", "2:14", [Bubble("are you awake", False, 1.0), Bubble("open up", False, 2.0)])
    first = chat._layout(1.25)  # popped in, the next not yet typing
    assert first[0] + chat.heights[0] == pytest.approx(BOTTOM_Y)
    typing = chat._layout(1.6)  # the next one is being typed: room for the dots below
    assert typing[0] < first[0]
    both = chat._layout(3.0)
    assert both[1] + chat.heights[1] == pytest.approx(BOTTOM_Y)
    assert both[0] < first[0]  # the older one scrolled up
    assert chat._layout(0.0)[0] >= BOTTOM_Y  # nothing in yet: all below where the chat ends


def test_long_messages_wrap_inside_their_bubble() -> None:
    chat = Chat("Sam", "2:14", [Bubble("why are you whispering to me right now", False, 0.0)])
    assert len(chat.lines[0]) == 2
    assert all(chat.text.getlength(line) <= 520 for line in chat.lines[0])


def test_a_message_pops_in_on_the_phone_at_its_time() -> None:
    chat = Chat("Sam", "2:14", [Bubble("open the door", False, 1.0)])
    ink = sb_ink()
    before = chat.frame(ink, 0.5, (0.9, 0.8, 0.7), (0.3, 0.4, 0.5))
    after = chat.frame(ink, 1.5, (0.9, 0.8, 0.7), (0.3, 0.4, 0.5))
    bubble = (slice(1100, 1220), slice(240, 560))
    assert after[bubble].mean() > before[bubble].mean() + 5


def sb_ink() -> Any:
    from pipeline.animate.ink import Ink

    return Ink(sketch=True)


# ----- the places' state over time -----


def test_states_ease_snap_flicker_and_carry_over() -> None:
    room = Bedroom(lamp=True)
    line = Timeline(room, {"door": 0.2}, [
        Event(1.0, "door", 1.0, "slow"),
        Event(5.0, "closet", 0.6, "snap"),
        Event(8.0, "lamp", 0.1, "flicker"),
    ])  # fmt: skip
    assert line.state(0.5)["door"] == 0.2
    assert 0.2 < line.state(1.6)["door"] < 1.0
    assert line.state(3.0)["door"] == 1.0
    assert line.state(5.0)["closet"] == 0.0 and line.state(5.2)["closet"] == 0.6
    assert line.state(20.0) == {
        "lamp": 0.1,
        "door": 1.0,
        "closet": 0.6,
        "eyes": 0.0,
        "feet": 0.0,
        "phone": 0.0,
    }
    flicker = {line.state(8.0 + k / 30)["lamp"] for k in range(20)}
    assert flicker == {0.1, 1.0}  # on and off, not a fade


def test_a_knock_jumps_and_dies_away_and_shakes_the_camera() -> None:
    line = Timeline(Hallway(), {}, [Event(2.0, "knock", 1.0, "pulse", times=3)])
    assert line.knocks["knock"] == pytest.approx([2.0, 2.22, 2.44])
    assert line.state(2.0)["knock"] == pytest.approx(1.0)
    assert line.state(2.06)["knock"] == pytest.approx(0.5)
    assert line.state(2.15)["knock"] == 0.0
    assert line.shake(1.9) == (0.0, 0.0)
    assert abs(line.shake(2.03)[0]) > 1


# ----- the hero -----


def test_a_seated_hero_bends_at_the_hips_and_a_standing_one_stands() -> None:
    sat = hero_at(sb.Hero(at="couch"), LivingRoom(), Span(0, 3), 1.0)
    stood = hero_at(sb.Hero(at="center"), LivingRoom(), Span(0, 3), 1.0)
    assert sat.pose["hip_n"] > 60 and not sat.standing
    assert abs(stood.pose["hip_n"]) < 5 and stood.standing
    couch = LivingRoom().spots["couch"]
    assert (sat.x, sat.y) == (couch.x, couch.y)


def test_a_walk_goes_from_spot_to_spot_facing_the_way_it_goes() -> None:
    hall = Hallway()
    hero = sb.Hero(at="by_front_door", action=sb.Action(do="walk", to="living_doorway", at=0.2))
    span = Span(10.0, 16.0)
    xs = [hero_at(hero, hall, span, 10.0 + k / 10).x for k in range(61)]
    assert xs[0] == hall.spots["by_front_door"].x
    assert xs[-1] == hall.spots["living_doorway"].x
    assert all(b <= a for a, b in itertools.pairwise(xs))  # always towards it
    assert hero_at(hero, hall, span, 13.0).facing == -1
    steps = Film._footsteps(hero, hall, span)
    assert len(steps) == int(1550 / STRIDE_PX)
    assert all(span.start < s.at_s < span.end for s in steps)


def test_a_reach_puts_the_hand_on_the_thing() -> None:
    hall = Hallway()
    hero = sb.Hero(at="by_front_door", action=sb.Action(do="reach", to="chain"))
    at = hero_at(hero, hall, Span(0, 3), 2.0)
    hand = fk(at.pose, at.scale).joints["hand_n"]
    chain = hall.spots["chain"]
    assert math.dist((at.x + hand[0] * at.facing, at.y + hand[1]), (chain.x, chain.y)) < 60


def test_a_startle_widens_the_eyes_and_a_turn_turns_around() -> None:
    room = Bedroom()
    calm = sb.Hero(at="by_door", feeling="calm", action=sb.Action(do="startle", at=0.5))
    assert hero_at(calm, room, Span(0, 2), 0.5).pose["eye"] < 1
    assert hero_at(calm, room, Span(0, 2), 1.2).pose["eye"] > 1.4
    turn = sb.Hero(at="by_door", action=sb.Action(do="turn", at=0.0))
    assert hero_at(turn, room, Span(0, 2), 0.0).facing == 1
    assert hero_at(turn, room, Span(0, 2), 0.5).facing == -1


# ----- the film -----


BOARD: dict[str, Any] = {
    "structure": "x",
    "places": {"bedroom": {"options": {"lamp": True}}},
    "shots": [
        {"narration": "Your phone lights up.", "place": "bedroom", "camera": "medium",
         "hero": {"at": "bed", "holds": "phone", "feeling": "uneasy"},
         "sounds": [{"cue": "buzz", "at": 0.1}]},
        {"narration": "Sam is outside.", "show": "phone",
         "phone": {"contact": "Sam", "clock": "2:14", "messages": [
             {"text": "open up", "at": 0.2}, {"text": "ok", "mine": True, "at": 0.6}]}},
        {"narration": "Two knocks.", "place": "hallway", "camera": "close", "focus": "under_door",
         "changes": [{"at": 0.3, "set": "knock", "how": "pulse", "times": 2},
                     {"at": 0.5, "set": "feet", "to": 1, "how": "snap"}]},
        {"narration": "He is not.", "show": "black",
         "sounds": [{"cue": "silence", "at": 0.0}, {"cue": "boom", "at": 0.5}]},
    ],
}  # fmt: skip


def film(board: dict[str, Any] = BOARD) -> Film:
    return Film(sb.Storyboard.model_validate(board), spans([60] * 4, 30), scale=0.25, seed=3)


def test_spans_follow_the_frames_of_each_shot() -> None:
    assert spans([30, 45], 30) == [Span(0.0, 1.0), Span(1.0, 2.5)]


def test_every_frame_is_full_size_and_drawn_from_its_time_alone() -> None:
    a, b = film(), film()
    for index in (10, 70, 140, 200):
        frame = a.frame(index)
        assert frame.shape == (1920, 1080, 3)
        assert np.array_equal(frame, b.frame(index))
    assert not np.array_equal(a.frame(140), a.frame(141))  # the line boils


def test_shots_cut_from_room_to_phone_to_black() -> None:
    f = film()
    assert f.frames == 240
    assert [f.shot_at(t) for t in (0.0, 1.99, 2.0, 5.5, 7.9)] == [0, 0, 1, 2, 3]
    assert f.frame(230).mean() < 12  # black, only grain and the fade


def test_the_film_hears_cues_knocks_and_messages() -> None:
    hits, quiet = film().sounds()
    heard = [(h.sound, round(h.at_s, 2)) for h in hits]
    assert ("buzz", 0.2) in heard
    assert ("message", 2.4) in heard and ("message", 3.2) not in heard  # only incoming
    assert ("knock", 4.6) in heard and ("knock", 4.82) in heard
    assert ("boom", 7.0) in heard
    assert quiet == [(6.0, 8.0)]


def test_the_phone_in_hand_lights_the_face_and_leaves_the_nightstand() -> None:
    lit = film().frame(30)
    empty_handed = {**BOARD["shots"][0], "hero": {"at": "bed", "feeling": "uneasy"}}
    dark = film({**BOARD, "shots": [empty_handed, *BOARD["shots"][1:]]}).frame(30)
    assert lit.mean() > dark.mean()


def test_a_dark_shot_is_lifted_the_same_in_every_frame_and_a_bright_one_is_not() -> None:
    dim = {**BOARD, "places": {"bedroom": {"options": {"lamp": False, "moon": False}}}}
    f = film(dim)
    first, last = f.frame(5), f.frame(55)
    assert f._gamma[0] > 1.1  # the unlit bedroom is brought up
    assert set(f._gamma) == {0}  # measured once, for that shot only
    plain = Film(f.board, f.spans, scale=0.25, seed=3)
    plain._gamma = {0: 1.0}
    assert first.mean() > plain.frame(5).mean() + 3
    assert last.shape == first.shape
    bright = film()
    bright.frame(5)
    assert bright._gamma[0] >= 1.0
    assert 3 not in f._gamma and 1 not in f._gamma  # phone and black shots are left alone
