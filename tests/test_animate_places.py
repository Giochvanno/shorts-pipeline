"""Places: every room draws and lights itself, its spots make sense, options and state show."""

import numpy as np
import pytest

from pipeline.animate.canvas import SHORTS, Frame, Size, camera, new_canvas, to_bgr
from pipeline.animate.ink import Ink
from pipeline.animate.light import LightMap
from pipeline.animate.places import PLACES, Bedroom, Hallway, LivingRoom, Place, Spot, place
from pipeline.animate.places.base import State

SMALL = Size(270, 480)
ZOOM = SMALL.width / SHORTS.width  # a quarter-size frame showing the full-size scene


def render(pl: Place, state: State | None = None, x: float = 540, t: float = 1.0) -> Frame:
    """The place at time t, lit, through a camera centred near x."""
    state = state or {}
    surface, c = new_canvas(SMALL)
    centre = (pl.pan(x, ZOOM, SMALL), SHORTS.height / 2)
    camera(c, SMALL, ZOOM, centre)
    ink = Ink(sketch=True)
    ink.begin(t)
    pl.draw(c, ink, t, state)
    lm = LightMap(pl.ambient(state), SMALL)
    camera(lm.c, SMALL, ZOOM, centre)
    pl.light(lm, t, state)
    return lm.apply(to_bgr(surface), blur=2)


def region(frame: Frame, x0: float, y0: float, x1: float, y1: float, pl: Place, x: float) -> Frame:
    """The pixels showing scene rectangle (x0, y0)-(x1, y1) in a frame rendered around x."""
    left = pl.pan(x, ZOOM, SMALL) - SMALL.width / 2 / ZOOM
    top = SHORTS.height / 2 - SMALL.height / 2 / ZOOM
    sx = slice(int((x0 - left) * ZOOM), int((x1 - left) * ZOOM))
    sy = slice(int((y0 - top) * ZOOM), int((y1 - top) * ZOOM))
    return frame[sy, sx]


ALL = sorted(PLACES)


# ----- the registry -----


def test_places_are_registered_by_their_own_name() -> None:
    assert set(PLACES) == {"living_room", "hallway", "bedroom"}
    for name, cls in PLACES.items():
        assert cls.name == name
        assert isinstance(place(name), cls)


def test_an_unknown_place_says_which_ones_exist() -> None:
    with pytest.raises(ValueError, match="bedroom, hallway, living_room"):
        place("attic")


def test_options_are_passed_through_and_checked() -> None:
    room = place("bedroom", lamp=True, wallpaper="stripes")
    assert isinstance(room, Bedroom)
    assert room.lamp and room.wallpaper == "stripes"
    with pytest.raises(TypeError):
        place("bedroom", sofa=True)


# ----- where things are -----


@pytest.mark.parametrize("name", ALL)
def test_spots_are_inside_the_scene_and_on_the_right_side_of_the_floor(name: str) -> None:
    pl = place(name)
    assert pl.spots
    assert pl.floor < pl.stand < SHORTS.height
    for spot in pl.spots.values():
        assert 0 <= spot.x <= pl.width
        assert 0 < spot.y < SHORTS.height
        if spot.kind == "stand":
            assert spot.y >= pl.floor  # feet on the floor, not on the wall
        if spot.kind == "sit":
            assert spot.y < pl.floor  # a seat is above the floor


@pytest.mark.parametrize("name", ALL)
def test_a_character_stands_with_its_pelvis_above_the_spot(name: str) -> None:
    pl = place(name)
    for key, spot in pl.spots.items():
        x, y = pl.pelvis(key)
        assert x == spot.x
        if spot.kind == "sit":
            assert y == spot.y
        elif spot.kind == "stand":
            assert spot.y - 470 * pl.scale < y < spot.y - 400 * pl.scale  # a leg's length up
    assert pl.pelvis(Spot(100, 1500)) == pl.pelvis(Spot(100, 1500, "stand"))


def test_the_camera_never_shows_past_the_edges_of_a_wide_place() -> None:
    hall = Hallway()
    assert hall.pan(0, 1.0) == SHORTS.width / 2
    assert hall.pan(99999, 1.0) == hall.width - SHORTS.width / 2
    assert hall.pan(1300, 1.0) == 1300
    assert hall.pan(0, 2.0) == SHORTS.width / 4  # zoomed in, it can go nearer the edge
    assert LivingRoom().pan(900, 1.0) == SHORTS.width / 2  # no wider than the frame: centred


# ----- drawing -----


@pytest.mark.parametrize("name", ALL)
def test_every_place_draws_and_lights_with_every_state_at_its_ends(name: str) -> None:
    pl = place(name)
    for level in (0.0, 1.0):
        frame = render(pl, dict.fromkeys(pl.states, level))
        assert frame.shape == (SMALL.height, SMALL.width, 3)
        assert 5 < frame.mean() < 200  # a dark room, but not black or blown out


@pytest.mark.parametrize("name", ALL)
def test_the_same_frame_comes_out_the_same(name: str) -> None:
    pl = place(name)
    a, b = render(pl, t=2.0), render(pl, t=2.0)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, render(pl, t=2.5))  # the line boil moves on


def test_options_change_how_a_room_looks() -> None:
    assert not np.array_equal(render(LivingRoom()), render(LivingRoom(moon=False)))
    assert not np.array_equal(render(Bedroom()), render(Bedroom(wallpaper="plain")))
    off, on = Bedroom(), Bedroom(lamp=True)
    lamp = (330, 980, 470, 1150)
    assert (
        region(render(on), *lamp, on, 540).mean() > region(render(off), *lamp, off, 540).mean() + 15
    )


def test_a_flickering_lamp_follows_its_state() -> None:
    room = Bedroom(lamp=True)
    lamp = (330, 980, 470, 1150)
    lit = region(render(room, {"lamp": 1.0}), *lamp, room, 540).mean()
    dimmed = region(render(room, {"lamp": 0.2}), *lamp, room, 540).mean()
    assert lit > dimmed + 10
    assert np.array_equal(render(Bedroom(), {"lamp": 1.0}), render(Bedroom(), {"lamp": 0.0}))


def test_the_hall_door_jumps_on_a_knock_and_feet_break_the_light_under_it() -> None:
    hall, x = Hallway(), 2100
    door = (2020, 520, 2360, 1420)
    still, knocked = render(hall, x=x), render(hall, {"knock": 1.0}, x=x)
    assert not np.array_equal(region(still, *door, hall, x), region(knocked, *door, hall, x))
    under = (2120, 1424, 2280, 1436)
    empty = region(still, *under, hall, x).mean()
    feet = region(render(hall, {"feet": 1.0}, x=x), *under, hall, x).mean()
    assert feet < empty - 5
    dark = render(hall, {"outside": 0.0}, x=x)
    assert region(dark, *under, hall, x).mean() < empty - 10


def test_the_wardrobe_opens_and_eyes_show_only_in_the_gap() -> None:
    room, x = Bedroom(), 1000
    gap = (1176, 640, 1236, 1300)
    shut = region(render(room, x=x), *gap, room, x).mean()
    opened = region(render(room, {"closet": 1.0}, x=x), *gap, room, x).mean()
    assert opened < shut - 5  # the dark inside shows
    assert np.array_equal(render(room, {"eyes": 1.0}, x=x), render(room, x=x))  # shut: no eyes
    eyes = (1180, 868, 1230, 892)
    without = region(render(room, {"closet": 1.0}, x=x), *eyes, room, x).mean()
    with_eyes = region(render(room, {"closet": 1.0, "eyes": 1.0}, x=x), *eyes, room, x).mean()
    assert with_eyes > without + 5


def test_light_comes_through_the_bedroom_door_as_it_opens() -> None:
    room = Bedroom()
    crack = (200, 700, 290, 1300)
    shut = region(render(room), *crack, room, 540).mean()
    ajar = region(render(room, {"door": 0.35}), *crack, room, 540).mean()
    assert ajar > shut + 10
    no_hall = Bedroom(hall_light=False)
    assert region(render(no_hall, {"door": 0.35}), *crack, no_hall, 540).mean() < ajar - 10


def test_feet_break_the_light_under_the_bedroom_door_only_when_the_hall_is_lit() -> None:
    room = Bedroom()
    under = (100, 1344, 240, 1352)
    empty = region(render(room), *under, room, 540).mean()
    feet = region(render(room, {"feet": 1.0}), *under, room, 540).mean()
    assert feet < empty - 5
    dark = Bedroom(hall_light=False)
    assert np.array_equal(render(dark, {"feet": 1.0}), render(dark))
    assert dark.unseen("feet", {}) is not None and room.unseen("feet", {}) is None


def test_a_door_opening_onto_a_dark_hall_still_shows_its_edge() -> None:
    room = Bedroom(hall_light=False)
    ajar = render(room, {"door": 0.15})  # the slab's edge now stands at x 264
    rim = region(ajar, 252, 700, 266, 1300, room, 540).mean()
    crack = region(ajar, 270, 700, 286, 1300, room, 540).mean()
    assert rim > crack + 8  # a lit edge against the dark: the crack reads


def test_the_door_is_a_thing_to_look_at_and_by_door_is_where_to_stand() -> None:
    spots = Bedroom().spots
    assert spots["door"].kind == "thing" and spots["by_door"].kind == "stand"
    assert spots["closet"].kind == "thing" and spots["by_closet"].kind == "stand"
    assert Hallway().spots["front_door"].kind == "thing"
    assert Hallway().spots["by_front_door"].kind == "stand"
