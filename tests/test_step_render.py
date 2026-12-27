"""Reference tests for render v0 with real FFmpeg: format, timing, text, audio, failures."""

import json
import re
import shutil
import subprocess
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from pipeline import look, music
from pipeline.adapters.images.fake import gradient_png
from pipeline.artifacts import read_meta
from pipeline.ass import LINGER_S, CaptionStyle, build_ass
from pipeline.config import SafeZone, SeriesConfig, load_series
from pipeline.media import MediaError, measure_loudness, probe
from pipeline.steps import captions, render, script, visuals, voice
from pipeline.steps.base import StepContext, StepError
from pipeline.steps.captions import CaptionWord
from pipeline.steps.captions import chunk as caption_chunks
from pipeline.testing import fake_context

pytestmark = pytest.mark.usefixtures("ffmpeg")

NAVY = (46, 64, 87)
RED = (193, 102, 107)
ZONE = SafeZone(top=240, bottom=480, left=60, right=192)


def _solid(path: Path, colour: tuple[int, int, int]) -> Path:
    path.write_bytes(gradient_png(96, 168, colour, colour))
    return path


def _tone(path: Path, seconds: float, *, gaps: bool, volume: float = 1.0, hz: int = 330) -> Path:
    """Beeps with silent gaps (like the fake voice) or a continuous tone (like music)."""
    source = f"sine=f={hz}:d={seconds}"
    graph = "volume='if(lt(mod(t,0.4),0.25),1,0)':eval=frame" if gaps else "anull"
    graph += f",volume={volume}"
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            source,
            "-af",
            graph,
            str(path),
        ],
        check=True,
    )
    return path


def _frame(video: Path, at_s: float) -> bytes:
    """One decoded frame, downscaled to 108x192 RGB."""
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{at_s}", "-i", str(video), "-frames:v", "1",
         "-vf", "scale=108:192", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, check=True,
    )  # fmt: skip
    return result.stdout


def _mean(frame: bytes) -> tuple[float, float, float]:
    n = len(frame) // 3
    return (sum(frame[0::3]) / n, sum(frame[1::3]) / n, sum(frame[2::3]) / n)


def _near(a: tuple[float, ...], b: tuple[int, ...], tol: float = 8) -> bool:
    return all(abs(x - y) <= tol for x, y in zip(a, b, strict=True))


def _white_pixels(frame: bytes) -> int:
    return sum(1 for i in range(0, len(frame), 3) if min(frame[i : i + 3]) > 230)


def _silences(media: Path) -> int:
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-i", str(media),
         "-af", "silencedetect=n=-45dB:d=0.1", "-f", "null", "-"],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    return len(re.findall(r"silence_start", result.stderr))


@pytest.fixture
def two_scenes(tmp_path: Path) -> dict[str, Path]:
    return {
        "a": _solid(tmp_path / "a.png", NAVY),
        "b": _solid(tmp_path / "b.png", RED),
        "voice": _tone(tmp_path / "voice.wav", 4.0, gaps=True),
        "font": render.font_path("Montserrat ExtraBold"),
    }


def _render(
    files: dict[str, Path],
    out: Path,
    *,
    music: Path | None = None,
    hook_at: render.HookPlace = "low",
    voice: Path | None = None,
) -> Path:
    render.render_video(
        frames=[files["a"], files["b"]],
        scene_weights=[1, 1],
        voice=voice or files["voice"],
        duration_s=4.0,
        hook="This one sounds made up.",
        font=files["font"],
        output=out,
        zone=ZONE,
        hook_at=hook_at,
        music=music,
    )
    return out


def test_output_format_is_shorts_ready(two_scenes: dict[str, Path], tmp_path: Path) -> None:
    info = probe(_render(two_scenes, tmp_path / "out.mp4"))

    assert (info.width, info.height) == (1080, 1920)
    assert info.fps == pytest.approx(30)
    assert info.video_codec == "h264"
    assert info.pix_fmt == "yuv420p"
    assert info.audio_codec == "aac"
    assert info.sample_rate == 48000
    assert info.channels == 2
    assert info.duration_s == pytest.approx(4.0, abs=0.07)
    assert not list(tmp_path.glob("*.tmp.mp4"))


def test_scenes_switch_on_time(two_scenes: dict[str, Path], tmp_path: Path) -> None:
    video = _render(two_scenes, tmp_path / "out.mp4")

    assert _near(_mean(_frame(video, 1.9)), NAVY, tol=25)  # scene 1 (with hook text)
    assert _near(_mean(_frame(video, 3.0)), RED)  # scene 2, plain


def test_hook_is_drawn_only_over_the_first_scene(
    two_scenes: dict[str, Path], tmp_path: Path
) -> None:
    video = _render(two_scenes, tmp_path / "out.mp4")

    assert _white_pixels(_frame(video, 0.5)) > 50
    assert _white_pixels(_frame(video, 3.0)) == 0


def _reddish(frame: bytes) -> int:
    return sum(
        1
        for i in range(0, len(frame), 3)
        if frame[i] > 140 and frame[i + 1] < 70 and frame[i + 2] < 70
    )


def test_the_hook_takes_its_own_font_and_colour(
    two_scenes: dict[str, Path], tmp_path: Path
) -> None:
    two_scenes["a"] = _solid(tmp_path / "grey.png", (128, 128, 128))
    out = tmp_path / "out.mp4"
    render.render_video(
        frames=[two_scenes["a"], two_scenes["b"]],
        scene_weights=[1, 1],
        voice=two_scenes["voice"],
        duration_s=4.0,
        hook="This one sounds made up.",
        font=two_scenes["font"],
        output=out,
        zone=ZONE,
        hook_font=render.font_path("Anton"),
        hook_color="#B3121B",
    )

    assert _reddish(_frame(out, 0.5)) > 30
    assert _white_pixels(_frame(out, 0.5)) == 0  # not the default white


def test_music_fills_voice_gaps_but_stays_under_the_voice(
    two_scenes: dict[str, Path], tmp_path: Path
) -> None:
    music = _tone(tmp_path / "music.wav", 2.0, gaps=False)  # shorter than video: must loop
    voice_only = _render(two_scenes, tmp_path / "voice_only.mp4")
    with_music = _render(two_scenes, tmp_path / "with_music.mp4", music=music)

    assert _silences(voice_only) > 3  # gaps between fake words
    assert _silences(with_music) == 0  # music under the whole video
    assert probe(with_music).duration_s == pytest.approx(4.0, abs=0.07)


def _checker(path: Path) -> Path:
    """Fine squares: any move of the picture changes most pixels."""
    ys, xs = np.mgrid[0:1280, 0:720]
    still = np.where(((ys // 40 + xs // 40) % 2)[..., None] == 1, 230, 30).astype(np.uint8)
    ok, png = cv2.imencode(".png", np.repeat(still, 3, axis=2))
    assert ok
    path.write_bytes(png.tobytes())
    return path


def _difference(a: bytes, b: bytes) -> float:
    return sum(abs(x - y) for x, y in zip(a, b, strict=True)) / len(a)


def test_every_scene_moves(two_scenes: dict[str, Path], tmp_path: Path) -> None:
    two_scenes["a"], two_scenes["b"] = _checker(tmp_path / "a.png"), _checker(tmp_path / "b.png")
    video = _render(two_scenes, tmp_path / "out.mp4", hook_at="high")
    # Scene 1 runs 0-2 s, scene 2 2-4 s; look below the hook (it sits up top here).
    early, late = _frame(video, 0.3)[-108 * 60 * 3 :], _frame(video, 1.7)[-108 * 60 * 3 :]
    early2, late2 = _frame(video, 2.3)[-108 * 60 * 3 :], _frame(video, 3.7)[-108 * 60 * 3 :]

    assert _difference(early, late) > 10
    assert _difference(early2, late2) > 10


# Beeps at 330 Hz measure about -24 LUFS at full scale (loudness weighs low notes
# less); at 1 kHz about -5 LUFS. So: turned up 10 dB, up 24 dB, and down 9 dB.
@pytest.mark.parametrize(("hz", "volume"), [(330, 1.0), (330, 0.2), (1000, 1.0)])
def test_the_voice_comes_out_at_youtube_loudness(
    two_scenes: dict[str, Path], tmp_path: Path, hz: int, volume: float
) -> None:
    voice = _tone(tmp_path / "voice.wav", 4.0, gaps=True, volume=volume, hz=hz)
    level = measure_loudness(_render(two_scenes, tmp_path / "out.mp4", voice=voice))

    assert level is not None
    assert level.integrated_lufs == pytest.approx(render.LOUDNESS_LUFS, abs=1.0)
    assert level.true_peak_db < 0


@pytest.mark.parametrize("volume", [1.0, 0.1])
def test_music_sits_duck_db_under_the_voice_target_whatever_its_level(
    two_scenes: dict[str, Path], tmp_path: Path, volume: float
) -> None:
    silent_voice = _tone(tmp_path / "voice.wav", 4.0, gaps=True, volume=0.0)
    music = _tone(tmp_path / "music.wav", 2.0, gaps=False, volume=volume)
    video = _render(two_scenes, tmp_path / "out.mp4", voice=silent_voice, music=music)
    level = measure_loudness(video)

    assert level is not None  # music only: the voice is silent
    assert level.integrated_lufs == pytest.approx(render.LOUDNESS_LUFS - 18.0, abs=1.0)


def test_gain_never_amplifies_silence_or_goes_wild() -> None:
    assert render.gain_db(None, -14.0) == 0.0
    assert render.gain_db(-20.0, -14.0) == pytest.approx(6.0)
    assert render.gain_db(-69.0, -14.0) == render.MAX_GAIN_DB


def test_broken_input_fails_fast_and_leaves_nothing(
    two_scenes: dict[str, Path], tmp_path: Path
) -> None:
    two_scenes["b"].write_bytes(b"definitely not a png")

    started = time.monotonic()
    with pytest.raises(MediaError, match=r"b\.png is not a readable image"):
        _render(two_scenes, tmp_path / "out.mp4")

    assert time.monotonic() - started < 30  # every frame is read before FFmpeg starts

    assert not (tmp_path / "out.mp4").exists()
    assert not list(tmp_path.glob("*.tmp.mp4"))


# --- the step, end to end on fakes ------------------------------------------------
# One full fake video is rendered once per test session; each test gets its own copy.


@pytest.fixture(scope="session")
def rendered_template(ffmpeg: None, tmp_path_factory: pytest.TempPathFactory) -> Path:
    ctx = fake_context(tmp_path_factory.mktemp("template") / "run")
    for step in (script, voice, visuals, captions, render):
        step.run(ctx)
    return ctx.run_dir


@pytest.fixture
def rendered(rendered_template: Path, tmp_path: Path) -> StepContext:
    run_dir = Path(shutil.copytree(rendered_template, tmp_path / "run"))
    return fake_context(run_dir)


def test_step_renders_full_fake_video(rendered: StepContext) -> None:
    video = rendered.run_dir / render.OUTPUT
    info = probe(video)

    assert (info.width, info.height) == (1080, 1920)
    assert info.duration_s == pytest.approx(voice.duration_s(rendered.run_dir), abs=0.07)
    meta = read_meta(video)
    assert meta is not None
    assert meta["scenes"] == len(script.load(rendered.run_dir).scenes)


def test_step_second_run_is_cached(rendered: StepContext) -> None:
    video = rendered.run_dir / render.OUTPUT
    before = video.stat().st_mtime_ns

    again = render.run(rendered)

    assert again.cached
    assert video.stat().st_mtime_ns == before  # not re-encoded


def _no_encode(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Caching tests need to know whether the step renders, not to wait for it."""
    calls: list[str] = []

    def fake_render(*, output: Path, **_: object) -> None:
        calls.append(output.name)
        output.write_bytes(b"re-rendered")

    monkeypatch.setattr(render, "render_video", fake_render)
    return calls


def test_step_rerenders_when_a_frame_changes(
    rendered: StepContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _no_encode(monkeypatch)
    _solid(visuals.frame_paths(rendered.run_dir, 1)[0], RED)

    assert not render.run(rendered).cached
    assert calls == [render.OUTPUT]


def test_step_reports_broken_frame_as_non_retryable(rendered: StepContext) -> None:
    visuals.frame_paths(rendered.run_dir, 1)[0].write_bytes(b"broken")

    with pytest.raises(StepError, match=r"scene_00\.png is not a readable image") as exc:
        render.run(rendered)

    assert not exc.value.retryable
    assert read_meta(rendered.run_dir / render.OUTPUT) is None


def test_step_reports_missing_ffmpeg(
    rendered: StepContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    _solid(visuals.frame_paths(rendered.run_dir, 1)[0], RED)  # force a real render attempt
    monkeypatch.setattr("pipeline.media.shutil.which", lambda _name: None)

    with pytest.raises(StepError, match="not found in PATH"):
        render.run(rendered)


# --- captions drawn by libass -----------------------------------------------------

GRAY = (60, 60, 60)
YELLOW = (244, 211, 94)
W, H = 270, 480  # decoded frame size for caption checks (1/4 of 1080x1920)
CAPTION_STYLE = CaptionStyle(
    font="Montserrat ExtraBold",
    size=render.CAPTION_FONT_SIZE,
    color="#FFFFFF",
    highlight="#F4D35E",
    outline=render.CAPTION_OUTLINE,
    margin_v=ZONE.bottom + render.TEXT_GAP,
    margin_l=ZONE.left + render.TEXT_GAP,
    margin_r=ZONE.right + render.TEXT_GAP,
)
# The safe zone at 1/4 size: what the Shorts player covers. No text may land there.
Q_TOP, Q_BOTTOM = ZONE.top // 4, (1920 - ZONE.bottom) // 4  # 60, 360
COVERED = [
    (0, 0, W, Q_TOP),  # search, menu
    (0, Q_BOTTOM, W, H),  # channel, Subscribe, title
    (0, Q_TOP, ZONE.left // 4, Q_BOTTOM),
    (W - ZONE.right // 4, Q_TOP, W, Q_BOTTOM),  # like, comment, share
]
BAND = (0, Q_BOTTOM - 50, W, Q_BOTTOM)  # where a one-line caption sits, just above the zone


def _frame_rgb(video: Path, at_s: float) -> bytes:
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{at_s}", "-i", str(video),
         "-frames:v", "1", "-vf", f"scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True, check=True,
    )  # fmt: skip
    return result.stdout


def _count(frame: bytes, region: tuple[int, int, int, int], match: Callable[..., bool]) -> int:
    x0, y0, x1, y1 = region
    total = 0
    for y in range(y0, y1):
        row = frame[(y * W + x0) * 3 : (y * W + x1) * 3]
        total += sum(1 for i in range(0, len(row), 3) if match(*row[i : i + 3]))
    return total


def _white(r: int, g: int, b: int) -> bool:
    return min(r, g, b) > 235


def _yellow(r: int, g: int, b: int) -> bool:
    return abs(r - YELLOW[0]) < 40 and abs(g - YELLOW[1]) < 40 and abs(b - YELLOW[2]) < 40


@pytest.fixture
def captioned(tmp_path: Path, ffmpeg: None) -> Path:
    words = [
        CaptionWord("Honey", 2.0, 2.3),
        CaptionWord("outlives", 2.4, 2.7),
        CaptionWord("pharaohs.", 2.8, 3.1),
    ]
    subtitles = build_ass(words, caption_chunks(words, 3), CAPTION_STYLE)
    out = tmp_path / "captioned.mp4"
    render.render_video(
        frames=[_solid(tmp_path / "a.png", GRAY), _solid(tmp_path / "b.png", GRAY)],
        scene_weights=[1, 1],
        voice=_tone(tmp_path / "voice.wav", 4.0, gaps=True),
        duration_s=4.0,
        hook="",  # the hook shares the caption band; these tests look at captions alone
        font=render.font_path("Montserrat ExtraBold"),
        output=out,
        zone=ZONE,
        subtitles=subtitles,
    )
    return out


def test_caption_shows_with_the_spoken_word_highlighted(captioned: Path) -> None:
    frame = _frame_rgb(captioned, 2.5)  # "outlives" is being spoken

    assert _count(frame, BAND, _white) > 30  # the other words of the chunk
    assert _count(frame, BAND, _yellow) > 30  # the current word


def test_no_caption_before_the_first_word_or_after_it_lingers(captioned: Path) -> None:
    assert _count(_frame_rgb(captioned, 1.0), BAND, _white) == 0
    assert _count(_frame_rgb(captioned, 3.8), BAND, _white) == 0  # 3.1 s + 0.3 s linger


def _ink(r: int, g: int, b: int) -> bool:
    return _white(r, g, b) or _yellow(r, g, b)


def test_caption_stays_out_of_what_the_shorts_player_covers(captioned: Path) -> None:
    frame = _frame_rgb(captioned, 2.5)

    assert _count(frame, BAND, _ink) > 60
    assert [_count(frame, region, _ink) for region in COVERED] == [0, 0, 0, 0]


@pytest.mark.parametrize("hook_at", ["low", "high"])
def test_hook_stays_out_of_what_the_shorts_player_covers(
    two_scenes: dict[str, Path], tmp_path: Path, hook_at: render.HookPlace
) -> None:
    frame = _frame_rgb(_render(two_scenes, tmp_path / "out.mp4", hook_at=hook_at), 0.5)

    assert _count(frame, (0, 0, W, H), _white) > 100
    assert [_count(frame, region, _white) for region in COVERED] == [0, 0, 0, 0]


def test_the_hook_sits_where_captions_go_unless_the_subject_is_low(
    two_scenes: dict[str, Path], tmp_path: Path
) -> None:
    """Frames keep their subject in the upper two thirds: the hook goes below it."""
    low = _frame_rgb(_render(two_scenes, tmp_path / "low.mp4"), 0.5)
    high = _frame_rgb(_render(two_scenes, tmp_path / "high.mp4", hook_at="high"), 0.5)
    lower_third = (0, H * 2 // 3 - 40, W, Q_BOTTOM)
    upper_third = (0, Q_TOP, W, H // 3)

    assert _count(low, lower_third, _white) > 100 and _count(low, upper_third, _white) == 0
    assert _count(high, upper_third, _white) > 100 and _count(high, lower_third, _white) == 0


def test_the_hook_goes_up_only_when_the_review_saw_the_subject_low() -> None:
    assert render.hook_place("lower") == "high"
    assert [render.hook_place(p) for p in ("upper", "middle", "none", None)] == ["low"] * 4


@pytest.mark.parametrize("lines", [1, 2, 3])
def test_a_low_hook_ends_above_the_bottom_zone(lines: int) -> None:
    top = render.hook_top(lines, "low", ZONE)
    last_line_bottom = top + (lines - 1) * render.HOOK_FONT_SIZE * render.HOOK_LINE_SPACING
    last_line_bottom += render.HOOK_FONT_SIZE * render.HOOK_LINE_SPACING

    assert last_line_bottom <= 1920 - ZONE.bottom - render.TEXT_GAP
    assert top > 1920 * 2 / 3 - 3 * render.HOOK_FONT_SIZE * render.HOOK_LINE_SPACING


def test_step_draws_captions_but_not_over_the_hook(rendered: StepContext) -> None:
    words, _ = captions.load(rendered.run_dir)
    hook_words = len(script.load(rendered.run_dir).scenes[0].narration.split())
    video = rendered.run_dir / render.OUTPUT
    after_hook = words[hook_words + 1].start + 0.1
    # The hook sits in the caption band now: while it is on screen the band must not
    # change, which it would if captions of the hook's words were drawn over it.
    early, late = (_count(_frame_rgb(video, words[i].start + 0.1), BAND, _white)
                   for i in (1, hook_words - 1))  # fmt: skip

    assert early > 30
    assert abs(early - late) <= early * 0.02
    assert _count(_frame_rgb(video, after_hook), BAND, _white) > 30


def test_step_rerenders_when_captions_change(
    rendered: StepContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _no_encode(monkeypatch)
    path = rendered.run_dir / captions.OUTPUT
    data = json.loads(path.read_text(encoding="utf-8"))
    data["words"][-1]["end"] -= 0.1
    path.write_text(json.dumps(data), encoding="utf-8")

    assert not render.run(rendered).cached
    assert calls == [render.OUTPUT]


def test_ffmpeg_without_libass_is_a_clear_error(
    rendered: StepContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    _solid(visuals.frame_paths(rendered.run_dir, 1)[0], RED)  # force a real render attempt
    monkeypatch.setattr("pipeline.steps.render.has_filter", lambda _name: False)

    with pytest.raises(StepError, match="libass") as exc:
        render.run(rendered)

    assert not exc.value.retryable


# --- music and hook style chosen by the step ---------------------------------------


def _capture_render(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, object]]:
    """What the step hands to render_video (and the music file's bytes while it exists)."""
    calls: list[dict[str, object]] = []

    def fake_render(
        *, output: Path, music: Path | None = None, sfx: Path | None = None, **kwargs: object
    ) -> None:
        heard = music.read_bytes()[:4] if music is not None else None
        static = sfx.read_bytes()[:4] if sfx is not None else None
        calls.append({"music": music, "music_head": heard, "sfx_head": static, **kwargs})
        output.write_bytes(b"rendered")

    monkeypatch.setattr(render, "render_video", fake_render)
    return calls


def _music_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, manifest: str = "") -> Path:
    library = tmp_path / "music"
    library.mkdir()
    if manifest:
        (library / music.MANIFEST).write_text(manifest, encoding="utf-8")
    monkeypatch.setattr(music, "MUSIC_DIR", library)
    return library


def test_a_series_without_a_fitting_track_or_fallback_renders_voice_alone(
    rendered: StepContext, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _music_dir(tmp_path, monkeypatch)
    calls = _capture_render(monkeypatch)
    (rendered.run_dir / render.OUTPUT).unlink()  # the template was rendered the same way

    result = render.run(rendered)  # fact-of-day: fallback none

    assert calls[0]["music"] is None
    assert result.notes == ("music: none (no track in assets/music fits the series moods)",)


def test_a_fitting_library_track_goes_under_the_voice(
    rendered: StepContext, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library = _music_dir(
        tmp_path,
        monkeypatch,
        "tracks:\n  - {file: walk.wav, moods: [curious], licence: youtube-audio-library}\n",
    )
    _tone(library / "walk.wav", 2.0, gaps=False)
    calls = _capture_render(monkeypatch)

    result = render.run(rendered)

    assert calls[0]["music"] == library / "walk.wav"
    assert calls[0]["duck_db"] == rendered.series.music.duck_below_voice_db
    assert "walk.wav" in result.notes[0] and "YouTube only" in result.notes[0]
    meta = read_meta(rendered.run_dir / render.OUTPUT)
    assert meta is not None and "walk.wav" in str(meta["music"])


def test_with_no_fitting_track_a_dark_series_gets_a_generated_drone(
    rendered: StepContext, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _music_dir(tmp_path, monkeypatch)
    calls = _capture_render(monkeypatch)
    horror = load_series("analog-horror")

    result = render.run(_with_series(rendered, horror))

    assert calls[0]["music_head"] == b"RIFF"  # a WAV made for this video
    assert result.notes[0] == "music: generated drone ($0, no licence, any platform)"
    assert calls[0]["hook_font"] == render.font_path("Anton")
    assert calls[0]["hook_color"] == "#B3121B"


def test_a_changed_track_rerenders_the_video(
    rendered: StepContext, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library = _music_dir(
        tmp_path, monkeypatch, "tracks:\n  - {file: walk.wav, moods: [curious], licence: own}\n"
    )
    _tone(library / "walk.wav", 2.0, gaps=False)
    calls = _capture_render(monkeypatch)
    render.run(rendered)
    assert render.run(rendered).cached

    _tone(library / "walk.wav", 3.0, gaps=False)  # replaced by another take

    assert not render.run(rendered).cached
    assert len(calls) == 2


def test_a_broken_library_stops_the_render_with_its_reason(
    rendered: StepContext, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _music_dir(tmp_path, monkeypatch, "tracks:\n  - {file: gone.mp3, moods: [x], licence: own}\n")

    with pytest.raises(StepError, match=r"gone\.mp3") as exc:
        render.run(rendered)

    assert not exc.value.retryable


def _with_series(ctx: StepContext, series: SeriesConfig) -> StepContext:
    return replace(ctx, series=series)


# --- the look and the voice ducking ---------------------------------------------------


def test_a_vhs_series_gets_its_look_and_glitch_static(
    rendered: StepContext, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _music_dir(tmp_path, monkeypatch)
    calls = _capture_render(monkeypatch)

    result = render.run(_with_series(rendered, load_series("analog-horror")))

    assert isinstance(calls[0]["frame_filter"], look.Vhs)
    assert calls[0]["sfx_head"] == b"RIFF"
    assert calls[0]["sfx_db"] == 22
    assert any(note.startswith("look: vhs") for note in result.notes)


def test_a_series_without_a_look_renders_frames_as_drawn(
    rendered: StepContext, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _music_dir(tmp_path, monkeypatch)
    calls = _capture_render(monkeypatch)
    (rendered.run_dir / render.OUTPUT).unlink()

    render.run(rendered)  # fact-of-day

    assert calls[0]["frame_filter"] is None
    assert calls[0]["sfx_head"] is None


def test_a_frame_filter_changes_every_frame(two_scenes: dict[str, Path], tmp_path: Path) -> None:
    out = tmp_path / "out.mp4"
    render.render_video(
        frames=[two_scenes["a"], two_scenes["b"]],
        scene_weights=[1, 1],
        voice=two_scenes["voice"],
        duration_s=4.0,
        hook="",
        font=two_scenes["font"],
        output=out,
        zone=ZONE,
        frame_filter=lambda frame, _n: 255 - frame,
    )

    assert _near(_mean(_frame(out, 3.0)), tuple(255 - c for c in RED))


def _tone_amplitude(media: Path, hz: int, start_s: float, end_s: float) -> float:
    raw = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-ss", f"{start_s}", "-to", f"{end_s}",
         "-i", str(media), "-ac", "1", "-ar", "48000", "-f", "f32le", "-"],
        capture_output=True, check=True,
    ).stdout  # fmt: skip
    samples = np.frombuffer(raw, dtype=np.float32)
    spectrum = np.abs(np.fft.rfft(samples * np.hanning(len(samples))))
    freqs = np.fft.rfftfreq(len(samples), 1 / 48000)
    return float(spectrum[np.abs(freqs - hz) < 15].max())


def test_music_ducks_while_the_voice_speaks(two_scenes: dict[str, Path], tmp_path: Path) -> None:
    """Voice at 330 Hz for a second, silent for a second; music a steady 1 kHz."""
    voice = tmp_path / "speech.wav"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=f=330:d=4",
         "-af", "volume='if(lt(mod(t,2),1),1,0)':eval=frame", str(voice)],
        check=True,
    )  # fmt: skip
    music = _tone(tmp_path / "music.wav", 4.0, gaps=False, hz=1000)
    video = _render(two_scenes, tmp_path / "out.mp4", voice=voice, music=music)

    speaking = _tone_amplitude(video, 1000, 2.3, 2.9)
    pause = _tone_amplitude(video, 1000, 1.6, 1.95)

    assert 20 * np.log10(pause / speaking) > 6  # the music steps back for the voice


def test_glitch_static_sits_well_under_the_voice(
    two_scenes: dict[str, Path], tmp_path: Path
) -> None:
    silent = _tone(tmp_path / "voice.wav", 4.0, gaps=True, volume=0.0)
    static = music.write_wav(
        look.glitch_sound([(30, 37), (80, 86)], 30, 120, seed=1), tmp_path / "static.wav"
    )
    out = tmp_path / "out.mp4"
    render.render_video(
        frames=[two_scenes["a"], two_scenes["b"]],
        scene_weights=[1, 1],
        voice=silent,
        duration_s=4.0,
        hook="",
        font=two_scenes["font"],
        output=out,
        zone=ZONE,
        sfx=static,
        sfx_db=22,
    )
    level = measure_loudness(out)

    assert level is not None  # the static alone: the voice is silent
    assert level.integrated_lufs == pytest.approx(render.LOUDNESS_LUFS - 22, abs=1.5)


# --- pacing: cuts on the voice, pauses ---------------------------------------------------


def _scene_words(ctx: StepContext) -> list[int]:
    return [len(s.narration.split()) for s in script.load(ctx.run_dir).scenes]


def test_each_scene_cuts_just_before_its_first_spoken_word(
    rendered: StepContext, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _music_dir(tmp_path, monkeypatch)
    calls = _capture_render(monkeypatch)
    (rendered.run_dir / render.OUTPUT).unlink()

    render.run(rendered)  # fact-of-day: no pauses

    words, _ = captions.load(rendered.run_dir)
    counts = calls[0]["scene_counts"]
    assert isinstance(counts, list)
    cut_s = np.cumsum(counts[:-1]) / render.FPS
    firsts = np.cumsum(_scene_words(rendered)[:-1])
    for cut, first in zip(cut_s, firsts, strict=True):
        assert words[first].start - 0.1 - 1 / render.FPS <= cut <= words[first].start
    assert sum(counts) == round(voice.duration_s(rendered.run_dir) * render.FPS)


def test_a_series_with_pauses_slows_the_voice_and_moves_the_captions(
    rendered: StepContext, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _music_dir(tmp_path, monkeypatch)
    heard: list[dict[str, object]] = []

    def fake_render(*, output: Path, voice: Path, duration_s: float, **kwargs: object) -> None:
        heard.append({"voice_s": probe(voice).duration_s, "duration_s": duration_s, **kwargs})
        output.write_bytes(b"rendered")

    monkeypatch.setattr(render, "render_video", fake_render)
    horror = load_series("analog-horror")
    spoken_s = voice.duration_s(rendered.run_dir)

    result = render.run(_with_series(rendered, horror))

    meta = read_meta(rendered.run_dir / render.OUTPUT)
    assert meta is not None
    added = float(meta["pauses_s"])
    scenes = len(_scene_words(rendered))
    assert added >= (scenes - 1) * horror.voice.scene_pause_s  # one before every new scene
    assert heard[0]["duration_s"] == pytest.approx(spoken_s + added)
    assert heard[0]["voice_s"] == pytest.approx(spoken_s + added, abs=0.05)
    last_caption = re.findall(r"Dialogue: \d+,([\d:.]+),([\d:.]+)", str(heard[0]["subtitles"]))[-1]
    h, m, s = last_caption[1].split(":")
    caption_end = float(h) * 3600 + float(m) * 60 + float(s)
    assert caption_end > spoken_s  # moved past the spoken end
    hold = float(str(heard[0]["duration_s"])) - caption_end
    assert hold >= horror.voice.end_pause_s - LINGER_S - 0.01  # the last frame, no caption
    assert result.cost_usd == 0


def test_a_paced_video_runs_as_long_as_its_paced_voice(rendered: StepContext) -> None:
    horror = _with_series(rendered, load_series("analog-horror"))

    render.run(horror)

    meta = read_meta(rendered.run_dir / render.OUTPUT)
    assert meta is not None
    expected = voice.duration_s(rendered.run_dir) + float(meta["pauses_s"])
    assert probe(rendered.run_dir / render.OUTPUT).duration_s == pytest.approx(expected, abs=0.07)


def test_the_limiter_works_between_samples() -> None:
    graph = ";".join(render._audio_filters(1, [(2, -18.0)], voice_gain_db=0.0))

    assert (
        f"aresample={render.OVERSAMPLE_HZ},alimiter=limit={render.PEAK_LIMIT}:level=false,"
        "aresample=48000[aout]"
    ) in graph
