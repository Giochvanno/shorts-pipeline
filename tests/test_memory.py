"""The series' memory and moods: each video differs from the last finished ones."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from pipeline import director
from pipeline.adapters.llm import LlmRequest
from pipeline.adapters.llm.fake import FakeLlm, fake_director, fake_script
from pipeline.artifacts import write_output
from pipeline.config import MemoryConfig, Mood, load_series
from pipeline.steps import script, visuals
from pipeline.steps.base import StepContext, StepError


@pytest.fixture
def horror(ctx: StepContext) -> StepContext:
    return replace(ctx, series=load_series("analog-horror"), video_id=24)


def _finished(runs: Path, video_id: int, **changes: object) -> None:
    """A past video's script in runs/<id>/, as the script step left it."""
    data: dict[str, object] = {
        "structure": "warning",
        "subject": f"subject of video {video_id}",
        "setting": f"place of video {video_id}",
        "scenes": [
            {"narration": "It waits.", "visual": "a short one", "lighting": "pale dawn"},
            {"narration": "Look.", "visual": "a much longer image description", "shot": None},
        ],
    }
    data |= changes
    write_output(runs / str(video_id) / script.OUTPUT, json.dumps(data).encode(), "k", {})


def _history(*ids: int) -> tuple[tuple[int, str], ...]:
    return tuple((i, f"topic {i}") for i in ids)


def test_the_writer_sees_the_recent_finished_videos(horror: StepContext) -> None:
    runs = horror.run_dir.parent
    for video_id in (16, 17, 18):
        _finished(runs, video_id)
    fake = FakeLlm()

    script.run(replace(horror, history=_history(16, 17, 18), llm_heavy=fake))

    system = fake.calls[0].system
    assert "Recent videos of this series, oldest first. Make this one different" in system
    assert (
        '  - video 17 "topic 17": subject: subject of video 17; place: place of video 17;'
        " light: pale dawn\n" in system
    )
    assert '- In "subject", one line' in system
    assert script.load(horror.run_dir).subject


def test_memory_skips_development_skipped_and_old_videos(horror: StepContext) -> None:
    runs = horror.run_dir.parent
    for video_id in range(10, 24):
        _finished(runs, video_id)
    memory = MemoryConfig(since_video=16, last=3, skip=[22])
    series = horror.series.model_copy(
        update={"script": horror.series.script.model_copy(update={"memory": memory})}
    )

    lines = script.recall(series, horror.run_dir, _history(*range(10, 24)))

    assert [line.split('"')[0] for line in lines] == ["video 20 ", "video 21 ", "video 23 "]


def test_a_script_from_before_subjects_is_remembered_by_its_longest_image(
    horror: StepContext,
) -> None:
    _finished(horror.run_dir.parent, 16, subject=None)

    (line,) = script.recall(horror.series, horror.run_dir, _history(16))

    assert "subject: a much longer image description;" in line


def test_a_missing_folder_is_skipped(horror: StepContext) -> None:
    assert script.recall(horror.series, horror.run_dir, _history(16)) == []


def test_a_series_with_memory_must_name_its_subject(horror: StepContext) -> None:
    fake = FakeLlm(
        responders={
            "script": lambda request: json.dumps(
                json.loads(fake_script(request)) | {"subject": None}
            ),
            "director": fake_director,
        }
    )

    with pytest.raises(StepError, match='no "subject"'):
        script.run(replace(horror, llm_heavy=fake))


def test_a_series_without_memory_keeps_its_prompt(ctx: StepContext, fake_llm: FakeLlm) -> None:
    script.run(replace(ctx, history=_history(1, 2, 3)))

    system = fake_llm.calls[0].system
    assert "Recent videos" not in system and '"subject"' not in system


# --- the director and memory --------------------------------------------------------------


def _verdict(**changes: object) -> str:
    clean = json.loads(fake_director(LlmRequest(task="director", system="", prompt="")))
    return json.dumps(clean | changes)


def test_the_director_sees_the_memory_and_a_retold_video_is_rewritten(
    horror: StepContext,
) -> None:
    runs = horror.run_dir.parent
    _finished(runs, 18)
    verdict = _verdict(similar=[{"video": 18, "what": "the same tall figure at a door"}])
    fake = FakeLlm(responders={"script": fake_script, "director": lambda _r: verdict})

    script.run(replace(horror, history=_history(18), llm_heavy=fake))

    asked, rewrite = fake.calls[1], fake.calls[2]
    assert "Recent videos of this series:\n- video 18" in asked.prompt
    assert "- too close to recent video 18: the same tall figure at a door" in rewrite.prompt


def test_a_similarity_to_a_video_it_was_not_shown_is_dropped() -> None:
    verdict = director.parse_verdict(_verdict(similar=[{"video": 3, "what": "x"}]))

    assert director.problems(verdict, scenes=8, remembered={16, 17}) == []


# --- moods --------------------------------------------------------------------------------


def test_each_video_gets_its_mood_in_turn(horror: StepContext) -> None:
    bible = horror.series.visual_bible
    moods = [bible.mood_for(video_id) for video_id in range(len(bible.moods) * 2)]

    assert moods[: len(bible.moods)] == bible.moods == moods[len(bible.moods) :]
    assert bible.for_video(25).style_prefix == bible.moods[25 % len(bible.moods)].style


def test_the_mood_reaches_the_image_prompt_the_review_and_the_writer(
    horror: StepContext,
) -> None:
    mood = horror.series.visual_bible.mood_for(horror.video_id)
    assert isinstance(mood, Mood)
    fake = FakeLlm()
    ctx = replace(horror, llm_heavy=fake)

    script.run(ctx)
    visuals.run(ctx)

    assert f"  - time and light: {mood.note}\n" in fake.calls[0].system
    images = ctx.images
    assert hasattr(images, "calls")
    assert all(call.prompt.startswith(mood.style) for call in images.calls)
    assert all("lighting: " in call.prompt for call in images.calls)


def test_a_series_without_moods_looks_as_before(horror: StepContext) -> None:
    plain = horror.series.visual_bible.model_copy(update={"moods": []})

    assert plain.for_video(7) is plain
    assert plain.mood_for(7) is None


def test_a_mood_that_names_a_camera_is_refused(horror: StepContext) -> None:
    data = horror.series.visual_bible.model_dump()
    data["moods"] = [*data["moods"], data["moods"][0] | {"style": "grainy security camera still"}]

    with pytest.raises(ValueError, match=r"moods\[6\]\.style names 'security camera'"):
        type(horror.series.visual_bible).model_validate(data)
