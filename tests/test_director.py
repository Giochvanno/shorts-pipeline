"""The director: a second read of the storyboard, before any frame is paid for."""

import json
from collections.abc import Callable
from dataclasses import replace

import pytest

from pipeline import director
from pipeline.adapters.llm import LlmRequest
from pipeline.adapters.llm.fake import FakeLlm, fake_director, fake_script
from pipeline.config import load_series
from pipeline.steps import script
from pipeline.steps.base import StepContext, StepError


@pytest.fixture
def horror(ctx: StepContext) -> StepContext:
    return replace(ctx, series=load_series("analog-horror"))


def _verdict(**changes: object) -> str:
    clean = json.loads(fake_director(LlmRequest(task="director", system="", prompt="")))
    return json.dumps(clean | changes)


def _drafts(*edits: Callable[[dict[str, object]], None]) -> Callable[[LlmRequest], str]:
    """A writer whose answers are the fake script changed by each edit in turn."""
    calls = {"n": 0}

    def write(request: LlmRequest) -> str:
        data = json.loads(fake_script(request))
        edits[min(calls["n"], len(edits) - 1)](data)
        calls["n"] += 1
        return json.dumps(data)

    return write


def _keep(data: dict[str, object]) -> None:
    pass


def _new_hook(data: dict[str, object]) -> None:
    scenes = data["scenes"]
    assert isinstance(scenes, list)
    scenes[0]["narration"] = "It is already inside."


def _llm(writer: Callable[[LlmRequest], str], verdict: str) -> FakeLlm:
    return FakeLlm(responders={"script": writer, "director": lambda _request: verdict})


def test_a_clean_storyboard_is_kept_as_drafted(horror: StepContext) -> None:
    fake = _llm(_drafts(_keep), _verdict())

    result = script.run(replace(horror, llm_heavy=fake))

    review = json.loads((horror.run_dir / script.REVIEW).read_text(encoding="utf-8"))
    assert [c.task for c in fake.calls] == ["script", "director"]
    assert result.notes == ("director: no problems",)
    assert result.outputs == (horror.run_dir / script.OUTPUT, horror.run_dir / script.REVIEW)
    assert review["rewritten"] is False and review["draft"] is None


def test_problems_get_one_rewrite_with_the_directors_notes(horror: StepContext) -> None:
    verdict = _verdict(
        hook={"ok": False, "why": "a calm room, nothing to fear yet"},
        repeats=[{"scenes": [2, 5], "what": "the same front door"}],
        dull=[{"scene": 3, "why": "protocol talk"}],
    )
    fake = _llm(_drafts(_keep, _new_hook), verdict)

    result = script.run(replace(horror, llm_heavy=fake))

    saved = script.load(horror.run_dir)
    review = json.loads((horror.run_dir / script.REVIEW).read_text(encoding="utf-8"))
    rewrite = fake.calls[2]
    assert [c.task for c in fake.calls] == ["script", "director", "script"]
    assert saved.scenes[0].narration == "It is already inside."
    assert "Your draft:" in rewrite.prompt
    assert "- scene 1 (the hook): a calm room, nothing to fear yet" in rewrite.prompt
    assert "- scenes 2, 5 repeat the same front door" in rewrite.prompt
    assert "- scene 3 explains instead of moving on - protocol talk" in rewrite.prompt
    assert review["rewritten"] is True
    assert review["draft"]["scenes"][0]["narration"] != "It is already inside."
    assert result.notes[0].startswith("director: 2 problem(s), rewritten once")


def test_dull_scenes_alone_never_cost_a_rewrite(horror: StepContext) -> None:
    fake = _llm(_drafts(_keep), _verdict(dull=[{"scene": 2, "why": "slow"}]))

    script.run(replace(horror, llm_heavy=fake))

    assert [c.task for c in fake.calls] == ["script", "director"]


def test_a_rewrite_that_breaks_the_rules_fails_the_step(horror: StepContext) -> None:
    def too_long_hook(data: dict[str, object]) -> None:
        scenes = data["scenes"]
        assert isinstance(scenes, list)
        scenes[0]["narration"] = "This hook goes on far longer than any hook may ever go."

    verdict = _verdict(undrawable=[{"scene": 4, "why": "a knee bent backward"}])
    fake = _llm(_drafts(_keep, too_long_hook), verdict)

    with pytest.raises(StepError, match="rewritten for the director breaks") as raised:
        script.run(replace(horror, llm_heavy=fake))

    assert raised.value.retryable
    assert not (horror.run_dir / script.OUTPUT).exists()


def test_a_rerun_asks_no_one(horror: StepContext) -> None:
    fake = _llm(_drafts(_keep), _verdict())
    ctx = replace(horror, llm_heavy=fake)
    script.run(ctx)

    again = script.run(ctx)

    assert again.cached and len(fake.calls) == 2


def test_a_series_without_a_director_is_not_read_twice(ctx: StepContext, fake_llm: FakeLlm) -> None:
    script.run(ctx)

    assert [c.task for c in fake_llm.calls] == ["script"]
    assert not (ctx.run_dir / script.REVIEW).exists()


def test_the_director_reads_every_scene_with_its_shot_and_the_setting(
    horror: StepContext,
) -> None:
    fake = _llm(_drafts(_keep), _verdict())

    script.run(replace(horror, llm_heavy=fake))

    saved = script.load(horror.run_dir)
    asked = fake.calls[1]
    assert asked.system == director.system_prompt()
    assert f"Where it happens: {saved.setting}" in asked.prompt
    for number, scene in enumerate(saved.scenes, start=1):
        assert f"Scene {number} (shot: {scene.shot})" in asked.prompt
        assert f'  Says: "{scene.narration}"' in asked.prompt


def test_notes_about_scenes_the_draft_does_not_have_are_dropped() -> None:
    verdict = director.parse_verdict(
        _verdict(
            repeats=[{"scenes": [2, 12], "what": "x"}],
            mismatches=[{"scene": 9, "why": "y"}],
            undrawable=[{"scene": 3, "why": "z"}],
        )
    )

    assert director.problems(verdict, scenes=8) == [
        "scene 3: image models cannot draw this well - z"
    ]


@pytest.mark.parametrize("text", ["no json", '{"repeats": []}', '{"hook": {"ok": "maybe"}}'])
def test_an_answer_that_is_not_a_verdict_is_asked_for_again(text: str) -> None:
    with pytest.raises(StepError) as raised:
        director.parse_verdict(text)

    assert raised.value.retryable


def test_a_storyboard_with_nothing_at_stake_is_rewritten(horror: StepContext) -> None:
    verdict = _verdict(stakes={"ok": False, "why": "a radio moves about; nothing threatens"})
    fake = _llm(_drafts(_keep, _new_hook), verdict)

    script.run(replace(horror, llm_heavy=fake))

    assert [c.task for c in fake.calls] == ["script", "director", "script"]
    assert "- the stakes: a radio moves about; nothing threatens" in fake.calls[2].prompt


def test_an_answer_without_stakes_counts_them_as_fine() -> None:
    verdict = director.parse_verdict('{"hook": {"ok": true}}')

    assert verdict.stakes.ok
    assert director.problems(verdict, scenes=8) == []


def test_the_director_is_asked_about_the_stakes() -> None:
    assert '"stakes": {"ok"' in director.system_prompt()
