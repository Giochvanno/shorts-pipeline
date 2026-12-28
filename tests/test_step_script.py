"""Step `script` on the fake LLM: output, validation and caching."""

import json
import math
import re
from dataclasses import replace
from itertools import pairwise

import pytest

from pipeline.adapters.llm import LlmRequest
from pipeline.adapters.llm.fake import FakeLlm, fake_script
from pipeline.config import SeriesConfig, load_series
from pipeline.steps import script
from pipeline.steps.base import StepContext, StepError


def test_writes_a_valid_script(ctx: StepContext) -> None:
    result = script.run(ctx)

    saved = script.load(ctx.run_dir)
    assert result.outputs == (ctx.run_dir / "script.json",)
    assert not result.cached
    assert script.check_script(saved, ctx.series, saved.structure) == []
    assert saved.structure in ctx.series.format.structures


def test_second_run_is_cached_and_free(ctx: StepContext, fake_llm: FakeLlm) -> None:
    script.run(ctx)
    again = script.run(ctx)

    assert again.cached
    assert again.cost_usd == 0
    assert len(fake_llm.calls) == 1  # the LLM was not called (or paid) twice


def test_new_revision_regenerates(ctx: StepContext, fake_llm: FakeLlm) -> None:
    script.run(ctx)
    redo = script.run(replace(ctx, revision=1))  # "redo script" button

    assert not redo.cached
    assert len(fake_llm.calls) == 2


def test_prompt_carries_series_rules(ctx: StepContext, fake_llm: FakeLlm) -> None:
    script.run(ctx)
    request = fake_llm.calls[0]

    assert ctx.series.script.tone.split()[0] in request.system
    assert "health advice" in request.system  # hard-banned topic reaches the model
    assert "hands" in request.system  # hard-forbidden visual reaches the model
    assert ctx.topic in request.prompt
    assert "$" not in request.system + request.prompt  # every placeholder was filled


def test_structures_rotate_between_videos(series: SeriesConfig) -> None:
    picked = [script.choose_structure(series, video_id) for video_id in range(4)]

    assert len(set(picked)) == len(series.format.structures)


def _llm_answering(text: str) -> FakeLlm:
    return FakeLlm(responders={"script": lambda _request: text})


def _fake_script_dict(ctx: StepContext) -> dict[str, object]:
    structure = script.choose_structure(ctx.series, ctx.video_id)
    variety = script.choose_variety(ctx.series, ctx.video_id)
    system, prompt = script.build_prompts(ctx.series, ctx.topic, structure, variety)
    request = LlmRequest(
        task="script",
        system=system,
        prompt=prompt,
        tags={"topic": ctx.topic, "structure": structure},
    )
    data: dict[str, object] = json.loads(fake_script(request))
    return data


def test_json_inside_code_fence_is_accepted(ctx: StepContext) -> None:
    fenced = "Here you go:\n```json\n" + json.dumps(_fake_script_dict(ctx)) + "\n```"

    result = script.run(replace(ctx, llm_heavy=_llm_answering(fenced)))

    assert not result.cached


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        pytest.param("Sorry, I cannot help with that.", "no JSON", id="prose"),
        pytest.param('{"structure": "x"}', "not a valid script", id="missing-fields"),
        pytest.param("{not json}", "not a valid script", id="broken-json"),
    ],
)
def test_garbage_answers_are_retryable_errors(ctx: StepContext, answer: str, message: str) -> None:
    with pytest.raises(StepError, match=message) as exc:
        script.run(replace(ctx, llm_heavy=_llm_answering(answer)))

    assert exc.value.retryable
    assert not (ctx.run_dir / "script.json").exists()  # nothing broken is saved


def test_script_breaking_series_rules_is_rejected(ctx: StepContext) -> None:
    data = _fake_script_dict(ctx)
    scenes = data["scenes"]
    assert isinstance(scenes, list)
    data["scenes"] = scenes[:2]  # too few scenes and far too short

    with pytest.raises(StepError, match="scenes") as exc:
        script.run(replace(ctx, llm_heavy=_llm_answering(json.dumps(data))))

    assert exc.value.retryable
    assert "expected" in str(exc.value)


def test_long_hook_is_rejected(ctx: StepContext) -> None:
    data = _fake_script_dict(ctx)
    scenes = data["scenes"]
    assert isinstance(scenes, list)
    scenes[0]["narration"] = "This is a very long opening line that no viewer will wait for."

    with pytest.raises(StepError, match="hook"):
        script.run(replace(ctx, llm_heavy=_llm_answering(json.dumps(data))))


# --- what a scene's visual may say -------------------------------------------------------


@pytest.mark.parametrize(
    ("visual", "problem"),
    [
        ("an old print with no text", "mentions 'text'"),
        ("a wombat drawn without labels", "says what is absent ('without')"),
        ("a jar, not a bottle", "says what is absent ('not')"),
        ("a botanist holding a leaf in her hands", "mentions 'hands'"),
        ("a close-up human faces study", "mentions 'close-up human faces'"),
        ("a scroll covered in letters", "mentions 'letters'"),
        ("a shop sign with a logo", "mentions 'logo'"),  # series extra_forbidden
    ],
)
def test_visuals_that_would_put_a_forbidden_word_in_the_image_prompt_are_refused(
    series: SeriesConfig, visual: str, problem: str
) -> None:
    assert problem in " ".join(script.visual_problems(visual, series))


@pytest.mark.parametrize(
    "visual",
    [
        "a textured stone wall beside another notebook",  # words inside words do not count
        "a stocky tailless wombat with short legs and small round ears on a log",
        "a north-facing cliff at noon",
    ],
)
def test_plain_descriptions_pass(series: SeriesConfig, visual: str) -> None:
    assert script.visual_problems(visual, series) == []


def test_a_script_with_a_bad_visual_is_retried(ctx: StepContext) -> None:
    data = _fake_script_dict(ctx)
    scenes = data["scenes"]
    assert isinstance(scenes, list)
    scenes[2]["visual"] = "a quiet hall with no people"

    with pytest.raises(StepError, match="scene 3 visual: says what is absent") as exc:
        script.run(replace(ctx, llm_heavy=_llm_answering(json.dumps(data))))

    assert exc.value.retryable  # the LLM gets another go


def test_a_bad_lighting_is_refused_like_a_bad_visual(ctx: StepContext) -> None:
    data = _fake_script_dict(ctx)
    scenes = data["scenes"]
    assert isinstance(scenes, list)
    scenes[1]["lighting"] = "dim light with no shadows"

    with pytest.raises(StepError, match="scene 2 lighting: says what is absent"):
        script.run(replace(ctx, llm_heavy=_llm_answering(json.dumps(data))))


def test_scripts_from_before_scenes_had_light_still_load(ctx: StepContext) -> None:
    data = _fake_script_dict(ctx)
    scenes = data["scenes"]
    assert isinstance(scenes, list)
    for scene in scenes:
        del scene["lighting"]
    (ctx.run_dir / script.OUTPUT).parent.mkdir(parents=True, exist_ok=True)
    (ctx.run_dir / script.OUTPUT).write_text(json.dumps(data), encoding="utf-8")

    assert all(scene.lighting is None for scene in script.load(ctx.run_dir).scenes)


def test_prompt_asks_for_each_scenes_light(ctx: StepContext, fake_llm: FakeLlm) -> None:
    script.run(ctx)
    system = fake_llm.calls[0].system

    assert '"lighting"' in system
    assert "cool moonlight at night" in system


def test_prompt_asks_for_drawable_subjects_described_by_their_look(
    ctx: StepContext, fake_llm: FakeLlm
) -> None:
    script.run(ctx)
    system = fake_llm.calls[0].system

    assert "say what it looks like" in system
    assert "no memory of the others" in system
    assert "Describe only what is in the image" in system


# --- which scenes move ------------------------------------------------------------------


def _keys(ctx: StepContext, *marked: int) -> dict[str, object]:
    data = _fake_script_dict(ctx)
    scenes = data["scenes"]
    assert isinstance(scenes, list)
    for i, scene in enumerate(scenes):
        scene["is_key"] = i in marked
    return data


def test_the_script_marks_where_motion_matters(ctx: StepContext) -> None:
    script.run(ctx)

    assert script.load(ctx.run_dir).key_scenes == [3, 4]


def test_more_than_three_key_scenes_is_retried(ctx: StepContext) -> None:
    data = _keys(ctx, 1, 2, 3, 4)

    with pytest.raises(StepError, match="4 scenes marked is_key, at most 3") as exc:
        script.run(replace(ctx, llm_heavy=_llm_answering(json.dumps(data))))

    assert exc.value.retryable


def test_a_hook_marked_key_does_not_count(ctx: StepContext) -> None:
    """The hook is animated in every mode: marking it takes no place from the others."""
    script.run(replace(ctx, llm_heavy=_llm_answering(json.dumps(_keys(ctx, 0, 1, 2, 3)))))

    assert script.load(ctx.run_dir).key_scenes == [1, 2, 3]


@pytest.mark.parametrize(
    ("mode", "animated"),
    [("all", [0, 1, 2, 3, 4, 5]), ("key", [0, 3, 4]), ("hook_only", [0])],
)
def test_each_mode_animates_its_scenes(
    ctx: StepContext, mode: script.AnimationMode, animated: list[int]
) -> None:
    script.run(ctx)

    assert script.load(ctx.run_dir).animated(mode) == animated


def test_scripts_from_before_key_scenes_animate_only_the_hook(ctx: StepContext) -> None:
    data = _fake_script_dict(ctx)
    scenes = data["scenes"]
    assert isinstance(scenes, list)
    for scene in scenes:
        del scene["is_key"]
    (ctx.run_dir / script.OUTPUT).parent.mkdir(parents=True, exist_ok=True)
    (ctx.run_dir / script.OUTPUT).write_text(json.dumps(data), encoding="utf-8")

    assert script.load(ctx.run_dir).animated("key") == [0]


def test_prompt_asks_for_key_scenes(ctx: StepContext, fake_llm: FakeLlm) -> None:
    script.run(ctx)
    system = fake_llm.calls[0].system

    assert '"is_key"' in system
    assert f"at most {script.MAX_KEY_SCENES} scenes" in system


# --- series kinds and structure descriptions ---------------------------------------


@pytest.fixture
def horror(ctx: StepContext) -> StepContext:
    """The same context on a fiction series whose structures say how to build them."""
    return replace(ctx, series=load_series("analog-horror"))


def test_a_fiction_series_writes_a_valid_script(horror: StepContext) -> None:
    script.run(horror)

    saved = script.load(horror.run_dir)
    assert saved.structure in horror.series.format.structures
    assert script.check_script(saved, horror.series, saved.structure) == []


def test_a_fiction_series_asks_for_original_lore_not_facts(
    horror: StepContext, fake_llm: FakeLlm
) -> None:
    script.run(horror)
    system = fake_llm.calls[0].system

    assert "Original fiction" in system
    assert "existing works" in system  # no borrowed franchises: claims and demonetisation
    assert "checkable facts" not in system
    assert "$" not in system


def test_a_facts_series_still_asks_for_checkable_facts(ctx: StepContext, fake_llm: FakeLlm) -> None:
    script.run(ctx)
    system = fake_llm.calls[0].system

    assert "Only real, checkable facts. List the sources you rely on." in system
    assert "Original fiction" not in system


def test_a_structure_description_reaches_the_prompt(horror: StepContext, fake_llm: FakeLlm) -> None:
    script.run(horror)
    structure = script.choose_structure(horror.series, horror.video_id)
    how = horror.series.format.structures[structure]

    assert how
    assert f"Structure for this video: {structure}. {how}. Follow it." in fake_llm.calls[0].system


def test_a_structure_without_description_reads_as_it_always_did(
    ctx: StepContext, fake_llm: FakeLlm
) -> None:
    """Same prompt, same cache key: videos made before descriptions are not redone."""
    script.run(ctx)
    structure = script.choose_structure(ctx.series, ctx.video_id)

    assert f"Structure for this video: {structure}. Follow it.\n" in fake_llm.calls[0].system


def test_sources_are_required_for_facts_only(ctx: StepContext, horror: StepContext) -> None:
    def without_sources(c: StepContext) -> script.Script:
        data = _fake_script_dict(c)
        data["sources"] = []
        return script.parse_script(json.dumps(data))

    facts, fiction = without_sources(ctx), without_sources(horror)

    assert any("no sources" in p for p in script.check_script(facts, ctx.series, facts.structure))
    assert script.check_script(fiction, horror.series, fiction.structure) == []


# --- shots ------------------------------------------------------------------------------


def test_a_series_with_shots_asks_for_one_per_scene(horror: StepContext, fake_llm: FakeLlm) -> None:
    script.run(horror)
    system = fake_llm.calls[0].system

    for name, camera in horror.series.visual_bible.shots.items():
        assert f"    - {name}: {camera}\n" in system
    assert '"lighting": "...", "shot": "...", "is_key": false' in system
    saved = script.load(horror.run_dir)
    assert {scene.shot for scene in saved.scenes} <= set(horror.series.visual_bible.shots)


def test_a_series_without_shots_gets_the_prompt_it_always_had(
    ctx: StepContext, fake_llm: FakeLlm
) -> None:
    """Same prompt, same cache key: fact-of-day scripts are not redone for shots."""
    script.run(ctx)
    system = fake_llm.calls[0].system

    assert "shot" not in system
    assert "on its own.\n\nMotion\n" in system
    assert '"lighting": "...", "is_key": false}]' in system


@pytest.mark.parametrize(
    ("shot", "problem"),
    [(None, "scene 2 shot is None"), ("drone", "scene 2 shot is 'drone'")],
)
def test_a_missing_or_unknown_shot_is_refused(
    horror: StepContext, shot: str | None, problem: str
) -> None:
    data = _fake_script_dict(horror)
    scenes = data["scenes"]
    assert isinstance(scenes, list)
    scenes[1]["shot"] = shot
    saved = script.parse_script(json.dumps(data))

    problems = script.check_script(saved, horror.series, saved.structure)

    assert [p for p in problems if "shot" in p] == [
        f"{problem}, expected one of: {', '.join(horror.series.visual_bible.shots)}"
    ]


def test_a_shot_is_ignored_where_the_series_has_none(ctx: StepContext) -> None:
    data = _fake_script_dict(ctx)
    scenes = data["scenes"]
    assert isinstance(scenes, list)
    scenes[1]["shot"] = "wide"
    saved = script.parse_script(json.dumps(data))

    assert script.check_script(saved, ctx.series, saved.structure) == []


# --- one setting, words per second --------------------------------------------------------


def test_a_series_with_one_setting_asks_for_it(horror: StepContext, fake_llm: FakeLlm) -> None:
    script.run(horror)
    system = fake_llm.calls[0].system

    assert 'Name the one place where the whole video happens in "setting"' in system
    assert '{"structure": "' in system and '\n "setting": "...",\n "scenes"' in system
    assert script.load(horror.run_dir).setting


def test_a_series_without_one_setting_is_not_asked(ctx: StepContext, fake_llm: FakeLlm) -> None:
    script.run(ctx)

    assert "setting" not in fake_llm.calls[0].system


@pytest.mark.parametrize(
    ("setting", "problem"),
    [(None, 'no "setting"'), ("a road without signs", "setting: says what is absent")],
)
def test_a_missing_or_unusable_setting_is_refused(
    horror: StepContext, setting: str | None, problem: str
) -> None:
    data = _fake_script_dict(horror)
    data["setting"] = setting
    saved = script.parse_script(json.dumps(data))

    problems = script.check_script(saved, horror.series, saved.structure)

    assert any(p.startswith(problem) for p in problems), problems


def test_words_per_second_sets_the_length_and_the_hook(series: SeriesConfig) -> None:
    slow = series.model_copy(
        update={"format": series.format.model_copy(update={"words_per_second": 2.0})}
    )

    system, _ = script.build_prompts(slow, "a topic", next(iter(slow.format.structures)))

    fmt = slow.format
    words = f"{math.ceil(fmt.duration_s.min * 2)} to {math.floor(fmt.duration_s.max * 2)}"
    assert f"- Total length: {words} spoken words" in system
    assert script.hook_word_limit(slow) == math.floor(fmt.hook_max_s * 2) + 1


# --- variety -------------------------------------------------------------------------------


def test_consecutive_videos_get_different_entities(horror: StepContext) -> None:
    entities = horror.series.script.variety["entity"]

    picked = [script.choose_variety(horror.series, video_id)["entity"] for video_id in range(20)]

    assert all(a != b for a, b in pairwise(picked))
    assert set(picked) == set(entities)


def test_the_videos_entity_is_in_its_prompt(horror: StepContext, fake_llm: FakeLlm) -> None:
    script.run(horror)

    chosen = script.choose_variety(horror.series, horror.video_id)["entity"]
    assert f"\n  - entity: {chosen}\n" in fake_llm.calls[0].system
    assert "- This video, so it differs from the last ones" in fake_llm.calls[0].system


def test_a_series_without_variety_is_not_told_about_it(ctx: StepContext, fake_llm: FakeLlm) -> None:
    script.run(ctx)

    assert "This video, so it differs" not in fake_llm.calls[0].system
    assert script.choose_variety(ctx.series, ctx.video_id) == {}


def test_no_series_rule_carries_a_lesson_about_a_past_video() -> None:
    """Lessons belong in the yaml comments: rules reach the prompt word for word, and a
    line about video 16's sleeping mother put a sleeping mother into video 18."""
    for series_id in ("analog-horror", "fact-of-day"):
        rules = load_series(series_id).script.rules
        assert not [r for r in rules if re.search(r"\bvideo \d+", r, re.IGNORECASE)]


# --- shot repeats ------------------------------------------------------------------------


def _with_shots(horror: StepContext, shots: list[str]) -> script.Script:
    data = _fake_script_dict(horror)
    scenes = data["scenes"]
    assert isinstance(scenes, list)
    data["scenes"] = [scenes[i % len(scenes)] | {"shot": s} for i, s in enumerate(shots)]
    return script.parse_script(json.dumps(data))


@pytest.mark.parametrize(
    ("shots", "problem"),
    [
        (["pov", "wide", "pov", "low", "pov"], "shot 'pov' is used 3 times (at most 2)"),
        (["wide", "low", "low", "pov"], "scenes 2 and 3 both use shot 'low'"),
    ],
)
def test_a_shot_used_too_often_or_twice_in_a_row_is_refused(
    horror: StepContext, shots: list[str], problem: str
) -> None:
    saved = _with_shots(horror, shots)

    problems = script.check_script(saved, horror.series, saved.structure)

    assert problem in problems


def test_shots_within_the_limit_pass(horror: StepContext) -> None:
    saved = _with_shots(horror, ["pov", "wide", "pov", "low", "detail"])

    problems = script.check_script(saved, horror.series, saved.structure)

    assert not [p for p in problems if "shot" in p]


def test_the_limit_is_in_the_prompt_only_where_a_series_sets_it(
    horror: StepContext, fake_llm: FakeLlm
) -> None:
    script.run(horror)
    unlimited = horror.series.model_copy(
        update={
            "visual_bible": horror.series.visual_bible.model_copy(update={"max_shot_repeats": None})
        }
    )

    system, _ = script.build_prompts(unlimited, "x", "warning")

    line = "Use each shot at most 2 times in a video, and never the same one twice in a row."
    assert line in fake_llm.calls[0].system
    assert "Use each shot" not in system
