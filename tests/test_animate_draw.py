"""Drawing: shapes, the two inks, light, text, post and encoding, on small frames."""

from pathlib import Path

import numpy as np
import pytest

from pipeline.animate.canvas import Ctx, Frame, Size, Surface, cairo, camera, new_canvas, to_bgr
from pipeline.animate.encode import encode
from pipeline.animate.ink import Ink, contact, resample, subpaths
from pipeline.animate.light import LightMap
from pipeline.animate.post import Effects, Post
from pipeline.animate.rig import REST, Character
from pipeline.animate.shapes import capsule, catmull_rom, ribbon, rrect
from pipeline.animate.text import SafeArea, font, put_text, text_box
from pipeline.animate.timing import back_out, keyed, seg, smooth, typed
from pipeline.media import probe

SMALL = Size(270, 480)


def blank(size: Size = SMALL, grey: float = 0.5) -> tuple[Surface, Ctx]:
    surface, c = new_canvas(size)
    c.set_source_rgb(grey, grey, grey)
    c.paint()
    return surface, c


def scene(ink: Ink, t: float) -> Frame:
    """A character on a plain background, drawn at time t with this ink."""
    surface, c = blank()
    ink.begin(t)
    Character().draw(c, ink, dict(REST, lean=10, sh_n=50, el_n=60), 135, 300, 0.25)
    return to_bgr(surface)


# ----- timing -----


def test_easing_stays_in_range_and_hits_its_ends() -> None:
    assert smooth(-1) == 0 and smooth(2) == 1 and smooth(0.5) == pytest.approx(0.5)
    assert seg(0.0, 1.0, 2.0) == 0 and seg(3.0, 1.0, 2.0) == 1
    assert max(back_out(k / 20) for k in range(21)) > 1  # it overshoots before settling
    assert back_out(1.0) == pytest.approx(1.0)


def test_keyed_poses_hold_before_and_after_and_blend_between() -> None:
    keys = [(1.0, {"a": 0.0}), (2.0, {"a": 10.0})]

    assert keyed(keys, 0.0)["a"] == 0
    assert keyed(keys, 5.0)["a"] == 10
    assert 0 < keyed(keys, 1.5)["a"] < 10


def test_typing_shows_nothing_before_it_starts() -> None:
    assert typed(0.9, 1.0) < 0
    assert typed(1.5, 1.0, chars_per_s=10) == pytest.approx(5)


# ----- shapes -----


def test_a_capsule_covers_both_ends_and_nothing_far_away() -> None:
    _, c = blank()
    capsule(c, (50, 50), 20, (150, 80), 10)

    assert c.in_fill(50, 50) and c.in_fill(150, 80) and c.in_fill(100, 65)
    assert not c.in_fill(100, 140)


def test_catmull_rom_passes_through_every_point() -> None:
    pts = [(0.0, 0.0), (40.0, 30.0), (90.0, 10.0), (120.0, 60.0)]
    samples, where = catmull_rom(pts, samples=8)

    for i, p in enumerate(pts):
        k = int(np.argmin(np.abs(where - i)))
        assert samples[k] == pytest.approx(np.array(p))


def test_a_limb_ribbon_covers_its_joints_even_bent() -> None:
    _, c = blank()
    joints = [(60.0, 60.0), (140.0, 120.0), (80.0, 200.0)]  # a sharp elbow
    ribbon(c, joints, [40.0, 30.0, 26.0])

    for x, y in joints:
        assert c.in_fill(x, y)
    assert not c.in_fill(220, 40)


def test_ribbon_needs_one_width_per_joint() -> None:
    _, c = blank()
    with pytest.raises(ValueError):
        ribbon(c, [(0.0, 0.0), (10.0, 10.0)], [5.0])


def test_resampling_spaces_points_evenly() -> None:
    pts = resample(np.array([[0.0, 0.0], [100.0, 0.0]]), closed=False, step=10)

    gaps = np.diff(pts[:, 0])
    assert np.allclose(gaps, gaps[0]) and 9 <= gaps[0] <= 12


def test_subpaths_reads_a_closed_shape_back() -> None:
    _, c = blank()
    rrect(c, 10, 10, 80, 40, 8)
    subs = subpaths(c)

    assert len(subs) == 1
    pts, closed = subs[0]
    assert closed and pts[:, 0].min() >= 9 and pts[:, 0].max() <= 91


# ----- ink -----


def test_the_clean_ink_is_the_same_every_frame() -> None:
    ink = Ink(sketch=False)

    assert np.array_equal(scene(ink, 0.0), scene(ink, 1.3))


def test_the_sketch_ink_is_the_same_for_the_same_frame() -> None:
    """Renders run in parallel and get redone: a frame must always come out the same."""
    assert np.array_equal(scene(Ink(sketch=True), 0.5), scene(Ink(sketch=True), 0.5))


def test_the_sketch_lines_boil_between_ticks() -> None:
    ink = Ink(sketch=True, boil_fps=12)
    a, b = scene(ink, 0.0), scene(ink, 1.0 / 12)

    assert not np.array_equal(a, b)
    assert np.mean(np.abs(a.astype(int) - b.astype(int))) < 4  # a boil, not a new drawing


def test_sketch_and_clean_draw_the_same_thing_differently() -> None:
    clean, sketch = scene(Ink(sketch=False), 0.0), scene(Ink(sketch=True), 0.0)
    background = clean[2, 2]
    drawn_clean = np.any(clean != background, axis=2)
    drawn_sketch = np.any(sketch != background, axis=2)

    assert not np.array_equal(clean, sketch)
    overlap = np.logical_and(drawn_clean, drawn_sketch).sum() / drawn_clean.sum()
    assert overlap > 0.85  # the same figure in the same place


def test_a_shape_without_outline_draws_no_ink() -> None:
    surface, c = blank(grey=1.0)
    Ink(sketch=True).part(c, lambda c: rrect(c, 60, 60, 120, 120, 10), (1.0, 1.0, 1.0), outline=0)
    frame = to_bgr(surface)

    assert frame.min() > 60  # shading and hatching, but no near-black ink


def test_a_contact_shadow_darkens_only_around_its_spot() -> None:
    surface, c = blank()
    contact(c, 135, 400, 60, 12, 0.8)
    frame = to_bgr(surface)

    assert frame[400, 135, 0] < 100
    assert frame[100, 135, 0] == frame[2, 2, 0]  # untouched


def test_the_camera_maps_its_centre_to_the_middle_of_the_frame() -> None:
    _, c = blank()
    camera(c, SMALL, 2.0, (40.0, 60.0))

    assert c.user_to_device(40, 60) == pytest.approx((135, 240))


# ----- light -----


def test_light_maps_dim_by_the_ambient_and_brighten_near_a_light() -> None:
    frame = np.full((SMALL.height, SMALL.width, 3), 200, np.uint8)
    lm = LightMap((0.25, 0.25, 0.25), SMALL)
    lm.point(200, 100, 120, (1.0, 1.0, 1.0), 1.5)
    out = lm.apply(frame, blur=0)

    assert out[460, 20, 0] == pytest.approx(50, abs=4)  # ambient only: 200 x 0.25
    assert out[100, 200, 0] > 150


def test_a_shadow_in_the_light_map_takes_light_away() -> None:
    frame = np.full((SMALL.height, SMALL.width, 3), 200, np.uint8)
    lm = LightMap((1.0, 1.0, 1.0), SMALL)
    lm.shadow(lambda c: c.rectangle(0, 0, 100, 100), 0.5)
    out = lm.apply(frame, blur=0)

    assert out[50, 50, 0] == pytest.approx(100, abs=4)
    assert out[300, 200, 0] == pytest.approx(200, abs=4)


# ----- text -----


def test_the_shorts_safe_area_leaves_out_the_header_title_and_buttons() -> None:
    safe = SafeArea.shorts(Size())

    assert safe.top == 221 and safe.bottom == 1498 and safe.right == 940
    assert not safe.contains(100, 200, 300, 260)  # under the header
    assert not safe.contains(100, 1500, 300, 1560)  # under the title and channel
    assert safe.contains(100, 300, 600, 380)


def test_typed_text_keeps_its_place_while_it_types() -> None:
    fnt = font("type", 40)
    half = np.full((200, 600, 3), 0, np.uint8)
    whole = half.copy()
    put_text(half, "one of them", fnt, (255, 255, 255), 300, 50, shown=3, shadow=False)
    put_text(whole, "one of them", fnt, (255, 255, 255), 300, 50, shadow=False)
    cols_half = np.where(half.max(axis=(0, 2)) > 100)[0]
    cols_whole = np.where(whole.max(axis=(0, 2)) > 100)[0]

    assert cols_half.min() == pytest.approx(cols_whole.min(), abs=1)  # starts where it will
    assert cols_half.max() < cols_whole.max()


def test_text_lands_inside_its_box_and_nothing_shows_at_zero_alpha() -> None:
    fnt = font("type", 40)
    frame = np.zeros((200, 600, 3), np.uint8)
    x0, y0, x1, y1 = text_box("lying.", fnt, 300, 60)
    put_text(frame, "lying.", fnt, (255, 255, 255), 300, 60, shadow=False)
    ys, xs = np.where(frame.max(axis=2) > 100)

    assert x0 - 2 <= xs.min() and xs.max() <= x1 + 2
    assert y0 - 2 <= ys.min() and ys.max() <= y1 + 2
    empty = np.zeros_like(frame)
    put_text(empty, "lying.", fnt, (255, 255, 255), 300, 60, alpha=0)
    assert not empty.any()


def test_an_unknown_font_name_falls_back_to_a_repo_font() -> None:
    assert font("no-such-font", 20).getlength("abc") > 0


# ----- post -----


def test_post_is_the_same_for_the_same_frame_index() -> None:
    post = Post(SMALL, paper=True)
    frame = np.full((SMALL.height, SMALL.width, 3), 128, np.uint8)

    assert np.array_equal(post(frame, 3), post(frame, 3))
    assert not np.array_equal(post(frame, 3), post(frame, 4))  # the grain moves


def test_a_full_fade_is_black_and_a_flash_is_bright() -> None:
    post = Post(SMALL)
    frame = np.full((SMALL.height, SMALL.width, 3), 128, np.uint8)

    assert post(frame, 0, Effects(fade=0.0)).max() == 0
    centre = (SMALL.height // 2, SMALL.width // 2)
    assert post(frame, 0, Effects(flash=0.9))[centre][0] > post(frame, 0)[centre][0] + 60


def test_effects_change_the_frame() -> None:
    post = Post(SMALL)
    frame = np.zeros((SMALL.height, SMALL.width, 3), np.uint8)
    frame[:, 100:170] = 255
    plain = post(frame, 1)

    assert not np.array_equal(post(frame, 1, Effects(chroma=6)), plain)
    assert not np.array_equal(post(frame, 1, Effects(glitch=1.0)), plain)


# ----- encoding -----


def test_encode_writes_a_playable_clip_of_the_right_size(tmp_path: Path, ffmpeg: None) -> None:
    frames = [np.full((SMALL.height, SMALL.width, 3), k * 8, np.uint8) for k in range(15)]
    path = encode(tmp_path / "shot.mp4", frames, SMALL, fps=30)
    info = probe(path)

    assert info.width == SMALL.width and info.height == SMALL.height
    assert info.duration_s == pytest.approx(0.5, abs=0.05)
    assert not list(tmp_path.glob("*.part*"))  # the temporary name is gone


def test_encode_refuses_a_frame_of_the_wrong_size_and_leaves_nothing(
    tmp_path: Path, ffmpeg: None
) -> None:
    frames = [np.zeros((100, 100, 3), np.uint8)]
    with pytest.raises(ValueError):
        encode(tmp_path / "shot.mp4", frames, SMALL)

    assert not list(tmp_path.iterdir())


def test_cairo_is_importable_here() -> None:
    """The drawing library comes from pycairo (Windows) or cairocffi (Linux)."""
    surface = cairo.ImageSurface(cairo.FORMAT_RGB24, 4, 4)

    assert surface.get_width() == 4
