"""Step `render` for a drawn series, end to end with real FFmpeg on a short storyboard."""

import json
import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest

from pipeline.artifacts import read_meta
from pipeline.ass import ass_color
from pipeline.media import measure_loudness, probe
from pipeline.steps import captions, drawn, render, storyboard, visuals, voice
from pipeline.steps.base import StepContext
from pipeline.testing import fake_context

SHORT = {
    "structure": "someone_at_the_door",
    "shots": [
        {"narration": "Someone knocks twice.", "place": "hallway", "camera": "close",
         "focus": "under_door", "changes": [
             {"at": 0.2, "set": "knock", "how": "pulse", "times": 2},
             {"at": 0.6, "set": "feet", "to": 1, "how": "snap"}]},
        {"narration": "Sam says it is him.", "show": "phone", "phone": {
            "contact": "Sam", "clock": "2:14", "messages": [{"text": "its me", "at": 0.2}]}},
        {"narration": "It is not.", "show": "black", "highlight": "not",
         "sounds": [{"cue": "boom", "at": 0.3}]},
    ],
}  # fmt: skip


def prepared(run_dir: Path) -> StepContext:
    """A drawn video up to its render: the storyboard, the script, a fake voice, captions."""
    ctx = fake_context(run_dir, series_id="drawn-horror", topic="a knock")
    run_dir.mkdir(parents=True, exist_ok=True)
    board = storyboard.parse_storyboard(json.dumps(SHORT))
    (run_dir / storyboard.OUTPUT).write_text(board.model_dump_json(), encoding="utf-8")
    script = storyboard.to_script(board).model_dump_json()
    (run_dir / "script.json").write_text(script, encoding="utf-8")
    voice.run(ctx)
    captions.run(ctx)
    return ctx


@pytest.fixture(scope="session")
def drawn_template(ffmpeg: None, tmp_path_factory: pytest.TempPathFactory) -> Path:
    ctx = prepared(tmp_path_factory.mktemp("drawn") / "run")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(drawn, "SCALE", 0.25)  # the same frames, a quarter of the drawing
        mp.setattr(drawn, "WORKERS", 1)
        render.run(ctx)
    return ctx.run_dir


@pytest.fixture
def done(
    drawn_template: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[StepContext]:
    monkeypatch.setattr(drawn, "SCALE", 0.25)
    monkeypatch.setattr(drawn, "WORKERS", 1)
    yield fake_context(
        Path(shutil.copytree(drawn_template, tmp_path / "run")), series_id="drawn-horror"
    )


def test_a_drawn_video_comes_out_whole(done: StepContext) -> None:
    video = done.run_dir / render.OUTPUT
    info = probe(video)
    assert (info.width, info.height) == (1080, 1920)
    assert info.audio_codec == "aac" and info.channels == 2
    meta = read_meta(video)
    assert meta is not None and meta["drawn"] is True and meta["scenes"] == 3
    assert info.duration_s == pytest.approx(meta["duration_s"], abs=0.07)
    assert meta["duration_s"] > voice.duration_s(done.run_dir)  # the pauses and the held end
    assert meta["sounds"] >= 4  # two knocks, the message, the boom
    level = measure_loudness(video)
    assert level is not None and level.integrated_lufs is not None


def test_a_second_render_is_free(done: StepContext) -> None:
    again = render.run(done)
    assert again.cached and again.cost_usd == 0


def test_the_image_step_draws_nothing_for_it(done: StepContext) -> None:
    result = visuals.run(done)
    assert result.outputs == () and result.cost_usd == 0


def test_only_the_highlighted_word_is_red(tmp_path: Path) -> None:
    board = storyboard.parse_storyboard(json.dumps(SHORT))
    assert drawn.keywords(board) == frozenset({3 + 5 + 2})  # "not", the third word of shot 3
    ctx = fake_context(tmp_path, series_id="drawn-horror")
    words = [
        captions.CaptionWord(w, k * 0.4, k * 0.4 + 0.3)
        for k, w in enumerate(board.narration.split())
    ]
    chunks = captions.chunk(words, 3)
    text = drawn.captions_file(words, chunks, ctx, board.shots[0].narration, drawn.keywords(board))
    red = ass_color(ctx.series.captions.highlight_color)
    lines = [line for line in text.splitlines() if line.startswith("Dialogue:")]
    coloured = [line for line in lines if red in line]
    assert coloured and all(f"{{\\1c{red}}}not." in line for line in coloured)
    assert not any("Someone" in line for line in lines)  # the hook is drawn large instead
