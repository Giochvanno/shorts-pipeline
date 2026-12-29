"""Step `script` for a drawn series, on the fake LLM: the storyboard, the script next to it,
the checks, the director and the cache."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from pipeline.adapters.llm import LlmRequest
from pipeline.adapters.llm.fake import DEFAULT_RESPONDERS, FakeLlm, fake_storyboard
from pipeline.animate import storyboard as sb
from pipeline.config import DrawnConfig, SeriesConfig, load_series
from pipeline.steps import script, storyboard, visuals
from pipeline.steps.base import StepContext, StepError


@pytest.fixture
def drawn() -> SeriesConfig:
    """The horror series, drawn: its format, rules and director, frames in code."""
    return load_series("analog-horror").model_copy(update={"drawn": DrawnConfig()})


@pytest.fixture
def dctx(ctx: StepContext, drawn: SeriesConfig) -> StepContext:
    return replace(ctx, series=drawn, topic="a knock at the door at night")


def test_a_drawn_series_writes_a_storyboard_and_the_script_beside_it(dctx: StepContext) -> None:
    result = script.run(dctx)  # the script step hands a drawn series to the storyboard

    run_dir = dctx.run_dir
    assert result.outputs == (
        run_dir / "storyboard.json",
        run_dir / "script.json",
        run_dir / "storyboard_review.json",
    )
    board = storyboard.load(run_dir)
    assert storyboard.check_storyboard(board, dctx.series, board.structure) == []
    written = script.load(run_dir)
    assert written.narration == board.narration  # the voice and captions read this
    assert [s.visual for s in written.scenes] == [sb.describe(s) for s in board.shots]
    assert written.subject == board.subject is not None  # the series' memory reads this
    assert result.notes == ("director: no problems",)


def test_the_second_run_is_cached_and_a_new_revision_writes_again(
    dctx: StepContext, fake_llm: FakeLlm
) -> None:
    script.run(dctx)
    again = script.run(dctx)
    assert again.cached and again.cost_usd == 0
    assert [c.task for c in fake_llm.calls] == ["storyboard", "director"]
    redo = script.run(replace(dctx, revision=1))
    assert not redo.cached
    assert len(fake_llm.calls) == 4


def test_the_prompt_carries_the_series_and_the_library(dctx: StepContext) -> None:
    system, user = storyboard.build_prompts(dctx.series, dctx.topic, "warning")
    assert dctx.series.script.tone.split()[0] in system
    assert "- 7 to 9 shots." in system
    assert "at most 5 words" in system  # the hook: 2.5 s at 1.6 words a second
    assert "at most 7 words. One line, one shot" in system
    assert sb.vocabulary() in system
    assert "Structure for this video: warning." in system
    assert "sources" not in system  # a storyboard has none: video 24 added the field
    assert "Original fiction" in system
    assert dctx.topic in user
    assert "$" not in system + user
    only = dctx.series.model_copy(update={"drawn": DrawnConfig(places=["hallway"])})
    narrow, _ = storyboard.build_prompts(only, dctx.topic, "warning")
    assert "- hallway:" in narrow and "- bedroom:" not in narrow


def test_photo_prompts_are_word_for_word_what_they_were(series: SeriesConfig) -> None:
    system, user = script.build_prompts(series, "octopus hearts", "question_reveal")
    assert "spoken words" in system and "scenes. Scene 1 is the hook" in system
    assert "$" not in system + user
    assert "shots." not in system  # nothing of the storyboard leaks into photo scripts


def test_the_series_and_the_library_both_check_a_storyboard(drawn: SeriesConfig) -> None:
    good = storyboard.parse_storyboard(
        fake_storyboard(LlmRequest(task="storyboard", system="", prompt="", tags={}))
    )
    good = good.model_copy(update={"structure": "warning", "subject": "a visitor"})
    assert storyboard.check_storyboard(good, drawn, "warning") == []
    assert storyboard.check_storyboard(good, drawn, "subject_file") == [
        "structure is 'warning', expected 'subject_file'"
    ]
    hook = good.shots[0].model_copy(update={"narration": "Your phone lights up again tonight."})
    long = good.model_copy(update={"shots": [hook, *good.shots[1:]], "subject": None})
    found = storyboard.check_storyboard(long, drawn, "warning")
    assert "hook has 6 words, limit is 5" in found
    assert 'no "subject": this series remembers every video by it' in found
    few = good.model_copy(update={"shots": good.shots[:3]})
    assert any(
        "3 shots, expected 7-9" in p for p in storyboard.check_storyboard(few, drawn, "warning")
    )
    hallway_only = drawn.model_copy(update={"drawn": DrawnConfig(places=["hallway"])})
    assert any("bedroom" in p for p in storyboard.check_storyboard(good, hallway_only, "warning"))


@pytest.mark.parametrize(
    ("answer", "text"),
    [
        ("no json here", "contains no JSON object"),
        ('{"structure": "warning", "shots": [}', "bad JSON"),
        ('{"structure": "warning", "shots": [{"narration": "x", "camera": "drone"}]}', "camera"),
    ],
)
def test_bad_answers_are_retried(dctx: StepContext, answer: str, text: str) -> None:
    llm = FakeLlm(responders={"storyboard": lambda _: answer})
    with pytest.raises(StepError, match=text) as caught:
        script.run(replace(dctx, llm_heavy=llm))
    assert caught.value.retryable


def far(request: LlmRequest) -> str:
    data = json.loads(fake_storyboard(request))
    data["shots"][4]["hero"]["action"]["to"] = "keys"  # across the hall from the door
    return json.dumps(data)


def test_a_storyboard_that_cannot_be_drawn_gets_one_repair_then_a_retry(
    dctx: StepContext,
) -> None:
    llm = FakeLlm(responders={"storyboard": far, "director": DEFAULT_RESPONDERS["director"]})
    with pytest.raises(
        StepError, match=r"after one repair: .*out of reach from by_front_door"
    ) as e:
        script.run(replace(dctx, llm_heavy=llm))
    assert e.value.retryable
    assert [c.task for c in llm.calls] == ["storyboard", "storyboard"]


def test_a_near_miss_goes_back_to_the_writer_with_what_is_wrong(dctx: StepContext) -> None:
    answers = iter([far, fake_storyboard])  # the second answer fixes it
    llm = FakeLlm(
        responders={
            "storyboard": lambda r: next(answers)(r),
            "director": DEFAULT_RESPONDERS["director"],
        }
    )
    result = script.run(replace(dctx, llm_heavy=llm))

    assert [c.task for c in llm.calls] == ["storyboard", "storyboard", "director"]
    repair = llm.calls[1].prompt
    assert "Your draft:" in repair and '"keys"' in repair
    assert "out of reach from by_front_door" in repair
    assert result.notes[0].startswith("storyboard: repaired once (shot 5: reach for 'keys'")
    board = storyboard.load(dctx.run_dir)
    assert storyboard.check_storyboard(board, dctx.series, board.structure) == []


def test_a_field_the_schema_does_not_know_is_repaired_too(dctx: StepContext) -> None:
    def with_sources(request: LlmRequest) -> str:  # video 24: the writer added "sources"
        return json.dumps({**json.loads(fake_storyboard(request)), "sources": []})

    answers = iter([with_sources, fake_storyboard])
    llm = FakeLlm(
        responders={
            "storyboard": lambda r: next(answers)(r),
            "director": DEFAULT_RESPONDERS["director"],
        }
    )
    script.run(replace(dctx, llm_heavy=llm))
    assert "sources: Extra inputs are not permitted" in llm.calls[1].prompt
    assert storyboard.load(dctx.run_dir).shots


def test_the_director_gets_one_rewrite_in_its_own_words(dctx: StepContext) -> None:
    def director_finds(_: LlmRequest) -> str:
        return json.dumps(
            {
                "hook": {"ok": True},
                "undrawable": [{"scene": 4, "why": "the feet are lost in the dark"}],
            }
        )

    llm = FakeLlm(responders={"storyboard": fake_storyboard, "director": director_finds})
    result = script.run(replace(dctx, llm_heavy=llm))

    tasks = [c.task for c in llm.calls]
    assert tasks == ["storyboard", "director", "storyboard"]
    assert "Scene 4" in llm.calls[1].prompt and "under_door" in llm.calls[1].prompt
    assert "a viewer will not read this on a phone" in llm.calls[2].prompt
    assert "image models" not in llm.calls[2].prompt
    assert "drawn stories" in llm.calls[1].system  # the drawn questionnaire
    review = json.loads((dctx.run_dir / "storyboard_review.json").read_text())
    assert review["rewritten"] is True
    assert result.notes[0].startswith("director: 1 problem(s), rewritten once")


def test_a_drawn_video_never_pays_for_images(dctx: StepContext) -> None:
    script.run(dctx)
    skipped = visuals.run(dctx)
    assert skipped.outputs == () and skipped.cost_usd == 0
    assert "draws every frame in code" in skipped.notes[0]
    assert not (dctx.run_dir / "frames").exists()


def test_a_photo_series_has_no_storyboard(ctx: StepContext) -> None:
    script.run(ctx)
    assert not (ctx.run_dir / "storyboard.json").exists()
    with pytest.raises(StepError, match="not a drawn series"):
        storyboard.build_prompts(ctx.series, ctx.topic, "question_reveal")
    with pytest.raises(StepError, match="run the script step first"):
        storyboard.load(ctx.run_dir)


def test_the_board_reads_scene_by_scene(tmp_path: Path) -> None:
    board = storyboard.parse_storyboard(
        fake_storyboard(LlmRequest(task="storyboard", system="", prompt="", tags={}))
    )
    text = storyboard.board_text(board)
    assert text.startswith('Scene 1\n  Says: "Your phone lights up again."\n  Shows: bedroom, wide')
    assert text.count("Scene ") == len(board.shots)
