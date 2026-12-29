"""The storyboard language: what the writer may say, and what code turns down before a frame
is drawn. Every rule here names a real way a written shot could fail to draw or to read."""

import json
from typing import Any

import pytest

from pipeline.adapters.llm import LlmRequest
from pipeline.adapters.llm.fake import fake_storyboard
from pipeline.animate import storyboard as sb
from pipeline.animate.canvas import SHORTS
from pipeline.animate.places import PLACES, Bedroom, Hallway

LIMITS: dict[str, Any] = {"words_per_second": 1.6, "shot_pause_s": 0.8, "max_shot_s": 4.5}


def fake() -> dict[str, Any]:
    """A storyboard that passes every check, as plain JSON to bend in a test."""
    text = fake_storyboard(LlmRequest(task="storyboard", system="", prompt="", tags={}))
    data: dict[str, Any] = json.loads(text)
    return data


def board(data: dict[str, Any]) -> sb.Storyboard:
    return sb.Storyboard.model_validate(data)


def problems_of(data: dict[str, Any], **limits: Any) -> list[str]:
    return sb.problems(board(data), **{**LIMITS, **limits})


def with_shot(shot: dict[str, Any], **setup: Any) -> dict[str, Any]:
    """The fake storyboard with one more shot at the end."""
    data = fake()
    data["shots"].append(shot)
    data["places"].update(setup)
    return data


def alone(*shots: dict[str, Any], **places: Any) -> dict[str, Any]:
    return {"structure": "x", "places": places, "shots": list(shots)}


def only(found: list[str], text: str) -> None:
    assert len(found) == 1, found
    assert text in found[0], found


# ----- the vocabulary -----


def test_the_fake_storyboard_passes_every_check() -> None:
    assert problems_of(fake()) == []


def test_the_vocabulary_lists_every_place_spot_and_state() -> None:
    text = sb.vocabulary()
    for name, cls in PLACES.items():
        assert f"- {name}: {cls.about}" in text
        for spot in cls.spots:
            assert f"    {spot} (" in text
        for state in cls.states:
            assert f"    {state} (" in text
    assert "knock (pulse)" in text
    assert "eyes (0-1, starts 0, small: shows at closet_gap)" in text
    assert "bed (sit, faces right)" in text
    assert sb.vocabulary(["hallway"]).startswith("- hallway:")
    assert "bedroom" not in sb.vocabulary(["hallway"])


def test_the_writer_chooses_switches_and_named_choices_never_colours() -> None:
    options = sb.options_of(Bedroom)
    assert options["lamp"] == (True, False)
    assert options["wallpaper"] == ("plain", "stripes", "dots")
    assert "wall" not in options and "blanket" not in options  # colours: the series' choice
    assert "wallpaper (plain | stripes | dots; default dots)" in sb.vocabulary(["bedroom"])


# ----- places and options -----


def test_unknown_or_unused_places_are_named() -> None:
    data = fake()
    data["places"]["attic"] = {}
    only(problems_of(data), "places.attic: no such place")
    found = problems_of(fake(), allowed=["bedroom", "living_room"])
    assert len(found) == 3 and all("'hallway' is not one this series uses" in p for p in found)


def test_options_must_exist_and_have_the_right_kind_of_value() -> None:
    for options, text in (
        ({"sofa": True}, "option 'sofa'"),
        ({"lamp": "yes"}, "option 'lamp' is 'yes'"),
        ({"wallpaper": "flowers"}, "option 'wallpaper' is 'flowers'"),
        ({"wall": "grey"}, "option 'wall': there are"),
    ):
        data = fake()
        data["places"]["bedroom"]["options"] = options
        assert any(text in p for p in problems_of(data)), (options, problems_of(data))


def test_a_place_starts_in_levels_never_in_a_pulse() -> None:
    data = fake()
    data["places"]["hallway"] = {"state": {"knock": 1}}
    only(problems_of(data), "is a pulse")
    data["places"]["hallway"] = {"state": {"smoke": 1}}
    only(problems_of(data), "state 'smoke'")


# ----- the hero -----


def room(place: str, **shot: Any) -> dict[str, Any]:
    return {"narration": "It is very quiet here.", "place": place, **shot}


def test_the_hero_stands_or_sits_on_a_spot_of_the_place() -> None:
    only(problems_of(with_shot(room("bedroom", hero={"at": "attic"}))), "no such spot")
    only(problems_of(with_shot(room("bedroom", hero={"at": "lamp"}))), "that is a thing")
    seat = room("bedroom", hero={"at": "bed", "facing": "left"})
    only(problems_of(with_shot(seat)), "that seat faces right")


@pytest.mark.parametrize(
    ("action", "text"),
    [
        ({"do": "walk", "to": "lamp"}, "walk to a stand spot"),
        ({"do": "walk", "to": "by_door"}, "already there"),
        ({"do": "walk"}, '"walk" needs "to"'),
        ({"do": "reach", "to": "window"}, "out of reach"),
        ({"do": "startle", "to": "by_door"}, "takes no"),
        ({"do": "look", "to": "attic"}, "no such spot"),
    ],
)
def test_actions_name_spots_the_hero_can_get_to(action: dict[str, Any], text: str) -> None:
    shot = room("bedroom", hero={"at": "by_door", "action": action})
    only(problems_of(with_shot(shot)), text)


def test_a_look_without_a_target_is_at_the_viewer() -> None:
    shot = room("bedroom", hero={"at": "by_door", "action": {"do": "look"}})
    assert problems_of(with_shot(shot)) == []


def test_the_hero_walks_only_from_where_they_stand() -> None:
    shot = room("bedroom", hero={"at": "bed", "action": {"do": "walk", "to": "by_door"}})
    only(problems_of(with_shot(shot)), "walks from a seat")


def test_a_walk_needs_the_time_the_shot_has() -> None:
    walk = {"do": "walk", "to": "by_front_door"}  # 1550 px: ~2.8 s
    short = room("hallway", narration="Go now.", hero={"at": "living_doorway", "action": walk})
    only(problems_of(with_shot(short)), "takes ~2.8 s, the shot has ~2.0 s left")
    late = room("hallway", hero={"at": "living_doorway", "action": {**walk, "at": 0.5}})
    only(problems_of(with_shot(late)), "start it earlier")
    enough = room("hallway", hero={"at": "living_doorway", "action": walk})  # ~3.9 s
    assert problems_of(with_shot(enough)) == []


def test_the_hero_reaches_what_is_within_an_arm() -> None:
    near = room("hallway", hero={"at": "by_front_door", "action": {"do": "reach", "to": "chain"}})
    assert problems_of(with_shot(near)) == []
    far = room("hallway", hero={"at": "by_front_door", "action": {"do": "reach", "to": "keys"}})
    only(problems_of(with_shot(far)), "out of reach from by_front_door")


def test_facing_follows_the_seat_then_the_action() -> None:
    bedroom, hall = Bedroom(), Hallway()
    assert sb.facing(sb.Hero(at="bed"), bedroom) == 1
    assert sb.facing(sb.Hero(at="by_door", facing="left"), bedroom) == -1
    walk = sb.Action(do="walk", to="living_doorway")
    assert sb.facing(sb.Hero(at="by_front_door", action=walk), hall) == -1
    assert sb.facing(sb.Hero(at="by_front_door"), hall) == 1


# ----- changes -----


def test_changes_set_states_the_place_has_in_the_way_they_work() -> None:
    only(problems_of(with_shot(room("bedroom", changes=[{"at": 0.2, "set": "smoke"}]))), "smoke")
    knock = room("hallway", changes=[{"at": 0.2, "set": "knock"}])
    only(problems_of(with_shot(knock)), '"how": "pulse"')
    door = room("bedroom", changes=[{"at": 0.2, "set": "door", "how": "pulse"}])
    only(problems_of(with_shot(door)), "moments like a knock")


def test_a_change_that_would_not_show_is_named_with_the_fix() -> None:
    eyes = {"at": 0.5, "set": "eyes", "to": 1, "how": "snap"}
    shut = room("bedroom", camera="close", focus="closet_gap", changes=[eyes])
    only(problems_of(alone(shut)), "open closet to 0.35 or more first")
    assert problems_of(alone(shut, bedroom={"state": {"closet": 0.5}})) == []  # it starts open
    opened = room("bedroom", camera="close", focus="closet_gap",
                  changes=[eyes, {"at": 0.1, "set": "closet", "to": 0.6}])  # fmt: skip
    assert problems_of(alone(opened)) == []  # in time order: it opens first
    dark = room("hallway", camera="close", focus="under_door", changes=[
        {"at": 0.1, "set": "outside", "to": 0}, {"at": 0.5, "set": "feet", "to": 1},
    ])  # fmt: skip
    only(problems_of(with_shot(dark)), "against the light under the door")
    off = fake()
    off["places"]["bedroom"]["options"]["lamp"] = False
    off["shots"].append(room("bedroom", camera="medium", changes=[{"at": 0.5, "set": "lamp"}]))
    only(problems_of(off), "the lamp is off in this video")


def test_states_carry_over_from_earlier_shots() -> None:
    data = fake()  # its shot 6 opens the wardrobe to 0.6
    data["shots"].append(
        room(
            "bedroom",
            camera="medium",
            focus="closet_gap",
            changes=[{"at": 0.2, "set": "eyes", "to": 0.0}, {"at": 0.6, "set": "eyes", "to": 1}],
        )
    )
    assert problems_of(data) == []


def test_small_things_need_the_camera_close_on_them() -> None:
    feet = [{"at": 0.4, "set": "feet", "to": 1, "how": "snap"}]
    only(problems_of(with_shot(room("hallway", camera="wide", changes=feet))), "too small")
    away = room("hallway", camera="close", focus="living_doorway", changes=feet)
    only(problems_of(with_shot(away)), "focus on under_door")
    close = room("hallway", camera="medium", focus="under_door", changes=feet)
    assert problems_of(with_shot(close)) == []
    beside = room("hallway", camera="medium", focus="by_front_door", changes=feet)
    only(problems_of(with_shot(beside)), "too small")  # the door is at the frame's edge


# ----- other shots and the order of shots -----


def test_each_kind_of_shot_carries_only_its_own_parts() -> None:
    phone = {"contact": "Sam", "clock": "3:07", "messages": [{"text": "hi"}]}
    in_room = with_shot({"narration": "A phone at night.", "show": "phone", "place": "bedroom"})
    assert any("has no place" in p for p in problems_of(in_room))
    only(problems_of(with_shot({"narration": "A phone.", "show": "phone"})), 'needs "phone"')
    stray = room("bedroom", phone=phone)
    only(problems_of(with_shot(stray)), "goes in a phone shot")
    black = {"narration": "Nothing.", "show": "black", "hero": {"at": "bed"}}
    only(problems_of(alone(black)), "a black shot has no hero")
    only(problems_of(with_shot({"narration": "Somewhere."})), 'needs "place"')


def test_two_shots_in_a_row_must_be_framed_differently() -> None:
    data = fake()
    data["shots"].insert(1, dict(data["shots"][0], narration="It buzzes and buzzes."))
    only(problems_of(data), "shots 1 and 2 have the same frame")
    data = fake()
    data["shots"].insert(2, dict(data["shots"][1], narration="And again."))
    only(problems_of(data), "both phone shots")


def test_lines_stay_short_and_highlights_are_their_own_words() -> None:
    long = room("bedroom", camera="medium", narration="one two three four five six seven eight")
    only(problems_of(with_shot(long)), "8 words, at most 7")
    wrong = room("bedroom", camera="medium", highlight="door")
    only(problems_of(with_shot(wrong)), "highlight 'door'")
    right = room("bedroom", camera="medium", narration="It's here.", highlight="it's")
    assert problems_of(with_shot(right)) == []


def test_messages_and_clocks_are_checked_by_the_schema() -> None:
    phone = {"contact": "Sam", "clock": "25:00", "messages": [{"text": "x"}]}
    data = with_shot({"narration": "A text.", "show": "phone", "phone": phone})
    with pytest.raises(ValueError, match="clock"):
        board(data)
    data["shots"][-1]["phone"]["clock"] = "3:07"
    data["shots"][-1]["phone"]["messages"] = [{"text": "x" * 41}]
    with pytest.raises(ValueError, match="40 characters"):
        board(data)


# ----- the camera and the words for each shot -----


def test_the_camera_stays_inside_the_scene() -> None:
    hall = Hallway()
    shot = sb.Shot(narration="x", place="hallway", camera="close", focus="peephole")
    (cx, cy), zoom = sb.view(shot, hall)
    assert zoom == sb.ZOOM["close"]
    assert cx == 2190 and cy == 830
    edge = sb.Shot(narration="x", place="hallway", camera="medium", focus="living_doorway")
    (cx, cy), zoom = sb.view(edge, hall)
    assert cx == SHORTS.width / 2 / zoom  # pushed off the left edge
    wide = sb.Shot(narration="x", place="bedroom", camera="wide")
    assert sb.view(wide, Bedroom()) == ((650, 960), 1.0)  # the middle of the room
    assert sb.in_view(wide, Bedroom(), (540, 960))
    assert not sb.in_view(wide, Bedroom(), (1250, 960))  # the wardrobe is off to the right


def test_each_shot_is_described_in_words_for_the_director() -> None:
    shots = board(fake()).shots
    assert sb.describe(shots[0]) == (
        "bedroom, wide; the hero (uneasy) is at bed holding the phone. Sounds: buzz (10%)."
    )
    assert 'Sam: "open the door" (50%)' in sb.describe(shots[1])
    assert "then walks to by_front_door (5%)" in sb.describe(shots[2])
    assert "knock x3 (70%)" in sb.describe(shots[4])
    assert "closet_gap, push in" in sb.describe(shots[5])
    assert sb.describe(shots[-1]) == "Black screen. Sounds: boom (20%)."


def test_a_storyboard_builds_its_places_with_their_options() -> None:
    made = board(fake())
    room_ = made.place("bedroom")
    assert isinstance(room_, Bedroom) and room_.lamp
    assert made.place("hallway") == Hallway()
    assert made.narration.startswith("Your phone lights up again. Sam wants")
