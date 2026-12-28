"""Step `package`: the upload text next to the finished video."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from pipeline.adapters.llm.fake import FakeLlm
from pipeline.artifacts import write_output
from pipeline.config import PackageConfig, load_series
from pipeline.steps import package, render, script
from pipeline.steps.base import StepContext, StepError


def _ready(ctx: StepContext, duration_s: float = 34.6) -> StepContext:
    """A context whose script is written and whose video stands in for a render."""
    script.run(ctx)
    write_output(ctx.run_dir / render.OUTPUT, b"video", "stub", {"duration_s": duration_s})
    return ctx


@pytest.fixture
def horror(ctx: StepContext) -> StepContext:
    return _ready(replace(ctx, series=load_series("analog-horror"), topic="streetlights"))


def _answer(**changes: object) -> str:
    good: dict[str, object] = {
        "titles": [
            "If you count FOUR streetlights, stop watching. 💡😳",
            "Count the streetlights. There should be three.",
            "The fourth streetlight was never there",
        ],
        "description": "CAM 2. Rear parking lot. 1:33 AM.\nRule one: count the streetlights.",
        "hashtags": ["#streetlight", "#Horror"],
        "pinned_comment": "How many did you count?",
    }
    return json.dumps(good | changes)


def _llm_saying(text: str) -> FakeLlm:
    return FakeLlm(responders={"package": lambda request: text})


def test_the_package_is_written_for_a_person_and_for_tools(horror: StepContext) -> None:
    ctx = replace(horror, llm_light=_llm_saying(_answer()))

    result = package.run(ctx)

    text = (ctx.run_dir / package.OUTPUT).read_text(encoding="utf-8")
    data = package.load(ctx.run_dir)
    assert not result.cached
    assert result.notes == ("upload text: runs/1/upload.md",)
    assert "1. If you count FOUR streetlights, stop watching. 💡😳" in text
    assert "How many did you count?" in text
    assert "Altered or synthetic content: **Yes**" in text
    assert "runs/1/video.mp4 (34.6 s)" in text
    assert data["hashtags"] == ["#analoghorror", "#horror", "#scary", "#streetlight"]
    assert data["description"] == (
        "CAM 2. Rear parking lot. 1:33 AM.\nRule one: count the streetlights.\n\n"
        "A fictional analog horror story from the HellReam Archives.\n\n"
        "#analoghorror #horror #scary #streetlight"
    )
    assert data["altered_content"] is True


def test_the_prompt_carries_the_series_voice_and_the_script(horror: StepContext) -> None:
    fake = _llm_saying(_answer())

    package.run(replace(horror, llm_light=fake))

    request = fake.calls[0]
    saved = script.load(horror.run_dir)
    assert request.task == "package"
    assert "If you count FOUR streetlights, stop watching." in request.system  # title_style
    assert "#analoghorror #horror #scary" in request.system
    assert f"1. {saved.scenes[0].narration}" in request.prompt
    assert f"Where it happens: {saved.setting}" in request.prompt
    assert "Length: 35 seconds" in request.prompt


def test_a_series_without_a_package_section_gets_a_plain_one(ctx: StepContext) -> None:
    ready = _ready(ctx)
    assert ready.series.package == PackageConfig()

    package.run(ready)  # the fake's own answer

    data = package.load(ready.run_dir)
    assert data["hashtags"] == ["#shorts"]
    description = data["description"]
    assert isinstance(description, str) and description.endswith("\n\n#shorts")
    text = (ready.run_dir / package.OUTPUT).read_text(encoding="utf-8")
    assert "Altered or synthetic content" in text  # disclose_ai defaults to True


def test_the_disclosure_line_can_be_left_out(horror: StepContext) -> None:
    quiet = horror.series.model_copy(update={"package": PackageConfig(disclose_ai=False)})
    ctx = replace(horror, series=quiet, llm_light=_llm_saying(_answer()))

    package.run(ctx)

    assert "Altered" not in (ctx.run_dir / package.OUTPUT).read_text(encoding="utf-8")
    assert package.load(ctx.run_dir)["altered_content"] is False


def test_a_rerun_pays_nothing(horror: StepContext) -> None:
    fake = _llm_saying(_answer())
    ctx = replace(horror, llm_light=fake)
    package.run(ctx)

    again = package.run(ctx)

    assert again.cached and len(fake.calls) == 1


@pytest.mark.parametrize(
    ("changes", "problem"),
    [
        ({"titles": ["x" * 91, "b", "c"]}, "title 1 is 91 characters"),
        ({"titles": ["Same", "same", "c"]}, "two titles are the same"),
        ({"description": "Watch #now"}, "hashtags or links in the description"),
        ({"description": "see https://x.y"}, "hashtags or links in the description"),
        ({"hashtags": ["#two words"]}, "hashtag '#two words'"),
        ({"hashtags": ["#a", "#b", "#c"]}, "3 hashtags of its own"),
    ],
)
def test_a_package_that_breaks_its_rules_is_asked_for_again(
    horror: StepContext, changes: dict[str, object], problem: str
) -> None:
    ctx = replace(horror, llm_light=_llm_saying(_answer(**changes)))

    with pytest.raises(StepError, match="upload package breaks its rules") as raised:
        package.run(ctx)

    assert raised.value.retryable
    assert problem in str(raised.value)
    assert not (ctx.run_dir / package.OUTPUT).exists()


@pytest.mark.parametrize("text", ["no json here", '{"titles": ["only one"]}', "{bad json}"])
def test_an_answer_that_is_not_a_package_is_asked_for_again(horror: StepContext, text: str) -> None:
    with pytest.raises(StepError) as raised:
        package.run(replace(horror, llm_light=_llm_saying(text)))

    assert raised.value.retryable


def test_without_a_video_there_is_nothing_to_package(ctx: StepContext, tmp_path: Path) -> None:
    script.run(ctx)

    with pytest.raises(StepError, match="run the render step first") as raised:
        package.run(ctx)

    assert not raised.value.retryable
