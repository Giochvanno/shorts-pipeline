"""Step `script`: topic + series config -> runs/<id>/script.json, checked against the series rules.

The LLM is asked for JSON; the answer is parsed and validated here in code.
A bad answer (wrong length, too many scenes, long hook) is a retryable error,
so the runner can ask again instead of passing a broken script downstream.
"""

import json
import math
import re
from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path
from string import Template
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from pipeline import director
from pipeline.adapters.llm import LlmRequest
from pipeline.artifacts import input_hash, is_cached, write_output
from pipeline.config import SeriesConfig
from pipeline.steps.base import StepContext, StepError, StepResult

PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"
OUTPUT = "script.json"
REVIEW = "storyboard_review.json"  # the director's verdict, when the series has one

# Rough speaking rate used to check length before paying for TTS.
# The real duration is measured after the voice step.
WORDS_PER_SECOND = 2.5

# Scenes after the hook the script may mark is_key: where motion tells the most. In the
# "key" animation mode only these and the hook go to a video model.
MAX_KEY_SCENES = 3

AnimationMode = Literal["all", "key", "hook_only"]


class Scene(BaseModel):
    model_config = ConfigDict(extra="forbid")
    narration: str = Field(min_length=1)
    visual: str = Field(min_length=1)
    # The light of this scene (dusk, moonlight, a lamp): the script knows the moment, the
    # bible only has a default. None in scripts written before scenes had it.
    lighting: str | None = Field(default=None, min_length=1, max_length=120)
    # One of the series' shots (visual_bible.shots), when it has any: the frame's camera.
    shot: str | None = Field(default=None, min_length=1, max_length=40)
    # Motion matters most here: animated in the "key" mode. False in older scripts.
    is_key: bool = False


class Script(BaseModel):
    model_config = ConfigDict(extra="forbid")
    structure: str
    scenes: list[Scene] = Field(min_length=1)
    sources: list[str] = Field(default_factory=list)  # required for facts: check_script
    # The one place of the whole video, added to every frame (visual_bible.one_setting).
    setting: str | None = Field(default=None, min_length=1, max_length=300)
    # The video's main subject in one line, for the series' memory (script.memory).
    subject: str | None = Field(default=None, min_length=1, max_length=300)

    @property
    def narration(self) -> str:
        return " ".join(scene.narration for scene in self.scenes)

    @property
    def word_count(self) -> int:
        return len(self.narration.split())

    def estimated_duration_s(self, words_per_second: float = WORDS_PER_SECOND) -> float:
        return self.word_count / words_per_second

    @property
    def key_scenes(self) -> list[int]:
        """0-based indexes of the scenes after the hook marked is_key."""
        return [i for i, scene in enumerate(self.scenes) if i > 0 and scene.is_key]

    def animated(self, mode: AnimationMode) -> list[int]:
        """0-based indexes of the scenes a video model animates in this mode."""
        if mode == "all":
            return list(range(len(self.scenes)))
        if mode == "hook_only":
            return [0]
        return [0, *self.key_scenes[:MAX_KEY_SCENES]]


def hook_word_limit(series: SeriesConfig) -> int:
    return math.floor(series.format.hook_max_s * series.format.words_per_second) + 1


def choose_structure(series: SeriesConfig, video_id: int) -> str:
    """Rotate structures so consecutive videos never share one."""
    names = list(series.format.structures)
    return names[video_id % len(names)]


def choose_variety(series: SeriesConfig, video_id: int) -> dict[str, str]:
    """One option per variety axis, rotated by video id like the structures, and the
    time and light of the video's mood if the series has moods."""
    chosen = {axis: opts[video_id % len(opts)] for axis, opts in series.script.variety.items()}
    mood = series.visual_bible.mood_for(video_id)
    if mood is not None:
        chosen["time and light"] = mood.note
    return chosen


MEMORY_PART_MAX = 220  # characters of each part of a remembered video: the gist, not all


def _gist(text: str) -> str:
    text = " ".join(text.split()).rstrip(".")
    if len(text) <= MEMORY_PART_MAX:
        return text
    return text[:MEMORY_PART_MAX].rsplit(" ", 1)[0] + "..."


def recall(series: SeriesConfig, run_dir: Path, history: Sequence[tuple[int, str]]) -> list[str]:
    """One line per earlier finished video the series remembers (script.memory): its
    subject, place and light. A script from before subjects were named gives its longest
    image description instead, where the subject is described in full."""
    memory = series.script.memory
    if memory is None:
        return []
    kept = [
        (video_id, topic)
        for video_id, topic in history
        if video_id >= memory.since_video and video_id not in memory.skip
    ][-memory.last :]
    lines = []
    for video_id, topic in kept:
        try:
            past = load(run_dir.parent / str(video_id))
        except (StepError, ValueError):
            continue  # its folder is gone or unreadable: nothing to remember
        subject = past.subject or max((s.visual for s in past.scenes), key=len)
        light = past.scenes[0].lighting or "-"
        lines.append(
            f'video {video_id} "{topic}": subject: {_gist(subject)}; '
            f"place: {_gist(past.setting or '-')}; light: {_gist(light)}"
        )
    return lines


def _memory_lines(series: SeriesConfig, recent: Sequence[str]) -> str:
    """The prompt lines on the series' memory ("" for a series without one)."""
    if series.script.memory is None:
        return ""
    lines = []
    if recent:
        lines.append(
            "- Recent videos of this series, oldest first. Make this one different from all"
            " of them: another kind of subject, another place, another time of day and light:"
        )
        lines += [f"  - {line}" for line in recent]
    lines.append('- In "subject", one line: what this video\'s main subject is and how it looks.')
    return "\n".join(lines) + "\n"


def _variety_lines(chosen: dict[str, str]) -> str:
    """The prompt lines on this video's variety ("" for a series without it: its prompt,
    and cache keys, stay as they were)."""
    if not chosen:
        return ""
    lines = ["- This video, so it differs from the last ones (where the topic leaves it open):"]
    lines += [f"  - {axis.replace('_', ' ')}: {option}" for axis, option in chosen.items()]
    return "\n".join(lines) + "\n"


# What a script may claim, by the series kind.
CONTENT_RULES = {
    "facts": "Only real, checkable facts. List the sources you rely on.",
    "fiction": (
        "Original fiction: invent your own entities, places and lore. Never use names,"
        " characters or lore from existing works (games, films, books, creepypastas, SCP,"
        ' web series). "sources" stays an empty list.'
    ),
}


def _sentence(how: str) -> str:
    """How to build a structure, ready to sit before "Follow it." ("" adds nothing, so a
    series without descriptions gets the very prompt, and cache keys, it had before)."""
    if not how:
        return ""
    return how.rstrip(".") + ". "


SETTING_RULE = (
    '- Name the one place where the whole video happens in "setting": one line with the'
    " details that keep\n  every frame in that same place (the region, the kind of road,"
    " street or building, its markings,\n  the season). It is added to every image, so"
    ' "visual" says only what this frame shows in it.\n'
)


def _shot_rules(shots: dict[str, str], max_repeats: int | None = None) -> str:
    """The prompt lines on shots ("" for a series without them: its prompt, and cache
    keys, stay as they were)."""
    if not shots:
        return ""
    lines = [
        '- Give each scene its shot in "shot", the framing that tells that moment best,'
        " and vary it across the video. One of:"
    ]
    lines += [f"    - {name}: {camera}" for name, camera in shots.items()]
    if max_repeats is not None:
        times = "once" if max_repeats == 1 else f"at most {max_repeats} times"
        lines.append(f"  Use each shot {times} in a video, and never the same one twice in a row.")
    lines.append('  Keep camera words out of "visual": the image prompt adds the shot on its own.')
    return "\n".join(lines) + "\n"


def shared_values(
    series: SeriesConfig,
    topic: str,
    structure: str,
    variety: dict[str, str] | None = None,
    recent: Sequence[str] = (),
) -> dict[str, str]:
    """What the script prompt and a drawn series' storyboard prompt both say."""
    fmt = series.format
    return {
        "series_title": series.title,
        "tone": series.script.tone,
        "angle": series.script.angle,
        "rules": "\n".join(f"  - {rule}" for rule in series.script.rules),
        "min_words": str(math.ceil(fmt.duration_s.min * fmt.words_per_second)),
        "max_words": str(math.floor(fmt.duration_s.max * fmt.words_per_second)),
        "min_s": f"{fmt.duration_s.min:g}",
        "max_s": f"{fmt.duration_s.max:g}",
        "hook_words": str(hook_word_limit(series)),
        "structure": structure,
        "structure_how": _sentence(series.format.structures.get(structure, "")),
        "content_rule": CONTENT_RULES[series.script.kind],
        "banned_topics": ", ".join(series.script.banned_topics),
        "variety": _variety_lines(variety or {}),
        "memory": _memory_lines(series, recent),
        "subject_field": ' "subject": "...",\n' if series.script.memory else "",
        "topic": topic,
    }


def build_prompts(
    series: SeriesConfig,
    topic: str,
    structure: str,
    variety: dict[str, str] | None = None,
    recent: Sequence[str] = (),
) -> tuple[str, str]:
    fmt = series.format
    system = Template((PROMPTS_DIR / "script_system.md").read_text(encoding="utf-8"))
    user = Template((PROMPTS_DIR / "script_user.md").read_text(encoding="utf-8"))
    values = {
        **shared_values(series, topic, structure, variety, recent),
        "min_scenes": f"{fmt.scenes.min:g}",
        "max_scenes": f"{fmt.scenes.max:g}",
        "max_key": str(MAX_KEY_SCENES),
        "forbidden": ", ".join(series.visual_bible.forbidden),
        "shots": _shot_rules(series.visual_bible.shots, series.visual_bible.max_shot_repeats),
        "shot_field": '"shot": "...", ' if series.visual_bible.shots else "",
        "setting_rule": SETTING_RULE if series.visual_bible.one_setting else "",
        "setting_field": ' "setting": "...",\n' if series.visual_bible.one_setting else "",
    }
    return system.substitute(values), user.substitute(values)


def parse_script(text: str) -> Script:
    """Accept bare JSON or JSON wrapped in prose/code fences; reject anything else."""
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match is None:
        raise StepError("LLM answer contains no JSON object", retryable=True)
    try:
        return Script.model_validate(json.loads(match.group(0)))
    except json.JSONDecodeError as e:
        raise StepError(
            f"LLM answer is not a valid script: bad JSON ({e.msg})", retryable=True
        ) from e
    except ValidationError as e:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in err['loc']) or 'root'}: {err['msg']}"
            for err in e.errors(include_url=False)
        )
        raise StepError(f"LLM answer is not a valid script: {problems}", retryable=True) from e


def _shot_repeats(script: Script, limit: int | None) -> list[str]:
    """A shot used more often than the series allows, or twice in a row."""
    if limit is None:
        return []
    shots = [scene.shot for scene in script.scenes]
    problems = [
        f"shot {shot!r} is used {shots.count(shot)} times (at most {limit})"
        for shot in dict.fromkeys(s for s in shots if s is not None)
        if shots.count(shot) > limit
    ]
    problems += [
        f"scenes {i} and {i + 1} both use shot {a!r}"
        for i, (a, b) in enumerate(pairwise(shots), start=1)
        if a is not None and a == b
    ]
    return problems


def check_script(script: Script, series: SeriesConfig, structure: str) -> list[str]:
    """Series rules a script must satisfy. Empty list = OK."""
    fmt = series.format
    problems: list[str] = []
    if script.structure != structure:
        problems.append(f"structure is {script.structure!r}, expected {structure!r}")
    if series.script.kind == "facts" and not script.sources:
        problems.append("no sources listed: a facts series names what it relies on")
    if not fmt.scenes.min <= len(script.scenes) <= fmt.scenes.max:
        problems.append(
            f"{len(script.scenes)} scenes, expected {fmt.scenes.min:g}-{fmt.scenes.max:g}"
        )
    duration = script.estimated_duration_s(fmt.words_per_second)
    if not fmt.duration_s.min <= duration <= fmt.duration_s.max:
        problems.append(
            f"~{duration:.0f} s ({script.word_count} words),"
            f" expected {fmt.duration_s.min:g}-{fmt.duration_s.max:g} s"
        )
    hook_words = len(script.scenes[0].narration.split())
    if hook_words > hook_word_limit(series):
        problems.append(f"hook has {hook_words} words, limit is {hook_word_limit(series)}")
    if len(script.key_scenes) > MAX_KEY_SCENES:
        problems.append(
            f"{len(script.key_scenes)} scenes marked is_key, at most {MAX_KEY_SCENES}"
            " (the hook is animated anyway)"
        )
    if series.script.memory is not None and script.subject is None:
        problems.append('no "subject": this series remembers every video by it')
    if series.visual_bible.one_setting:
        if script.setting is None:
            problems.append('no "setting": this series keeps every frame in one place')
        else:  # goes into every image prompt word for word
            problems += [f"setting: {p}" for p in visual_problems(script.setting, series)]
    shots = series.visual_bible.shots
    for number, scene in enumerate(script.scenes, start=1):
        if shots and scene.shot not in shots:
            problems.append(
                f"scene {number} shot is {scene.shot!r}, expected one of: {', '.join(shots)}"
            )
        problems += [f"scene {number} visual: {p}" for p in visual_problems(scene.visual, series)]
        if scene.lighting is not None:  # goes into the image prompt word for word as well
            problems += [
                f"scene {number} lighting: {p}" for p in visual_problems(scene.lighting, series)
            ]
    problems += _shot_repeats(script, series.visual_bible.max_shot_repeats)
    return problems


_NEGATION = re.compile(r"\b(no|not|without|never|none|nothing)\b", re.IGNORECASE)


def visual_problems(visual: str, series: SeriesConfig) -> list[str]:
    """What a scene's visual must not say. The visual goes into the image prompt word for
    word, and image models draw what a prompt names: "no text" asks for text, and a frame of
    video 9 got a fake signature."""
    problems = [
        f"mentions {term!r}"
        for term in series.visual_bible.forbidden
        if re.search(rf"\b{re.escape(term)}\b", visual, re.IGNORECASE)
    ]
    negation = _NEGATION.search(visual)
    if negation:
        problems.append(f"says what is absent ({negation.group(0)!r}): describe only what is there")
    return problems


def script_request(system: str, prompt: str, topic: str, structure: str) -> LlmRequest:
    """The request the script step sends (pipeline.watch sends the very same one)."""
    return LlmRequest(
        task="script",
        system=system,
        prompt=prompt,
        tags={"topic": topic, "structure": structure},
    )


def run(ctx: StepContext) -> StepResult:
    if ctx.series.drawn is not None:  # frames drawn in code: the writer writes a storyboard
        from pipeline.steps import storyboard  # here, not at the top: it imports this module

        return storyboard.run(ctx)
    output, review = ctx.run_dir / OUTPUT, ctx.run_dir / REVIEW
    structure = choose_structure(ctx.series, ctx.video_id)
    variety = choose_variety(ctx.series, ctx.video_id)
    recent = recall(ctx.series, ctx.run_dir, ctx.history)
    system, prompt = build_prompts(ctx.series, ctx.topic, structure, variety, recent)
    key = input_hash(
        {
            "step": "script",
            "system": system,  # includes tone, rules, limits: any edit invalidates the cache
            "prompt": prompt,
            "provider": ctx.llm_heavy.provider,
            "model": ctx.llm_heavy.model,
            "revision": ctx.revision,
            # Only where it is on: other series keep their cache keys.
            **({"director": director.system_prompt()} if ctx.series.script.director else {}),
        }
    )
    if is_cached(output, key) and (not ctx.series.script.director or is_cached(review, key)):
        return StepResult(outputs=(output,), cost_usd=0.0, cached=True)

    response = ctx.llm_heavy.complete(script_request(system, prompt, ctx.topic, structure))
    script = parse_script(response.text)
    problems = check_script(script, ctx.series, structure)
    if problems:
        raise StepError("script breaks series rules: " + "; ".join(problems), retryable=True)
    cost = response.cost_usd
    notes: tuple[str, ...] = ()
    if ctx.series.script.director:
        script, spent, notes = _direct(ctx, script, system, prompt, structure, review, key, recent)
        cost += spent

    write_output(
        output,
        script.model_dump_json(indent=2).encode("utf-8"),
        key,
        {
            "provider": response.provider,
            "model": response.model,
            "cost_usd": cost,
            "words": script.word_count,
            "estimated_duration_s": round(
                script.estimated_duration_s(ctx.series.format.words_per_second), 1
            ),
        },
    )
    outputs = (output, review) if ctx.series.script.director else (output,)
    return StepResult(outputs=outputs, cost_usd=cost, cached=False, notes=notes)


def _direct(
    ctx: StepContext,
    draft: Script,
    system: str,
    prompt: str,
    structure: str,
    review: Path,
    key: str,
    recent: Sequence[str] = (),
) -> tuple[Script, float, tuple[str, ...]]:
    """The director reads the draft; on problems the writer gets one rewrite with them.
    Returns the script to keep, what the calls cost and a note for the report."""
    answer = ctx.llm_heavy.complete(director.request(ctx.topic, draft, recent))
    verdict = director.parse_verdict(answer.text)
    remembered = {video_id for video_id, _ in ctx.history}
    found = director.problems(verdict, len(draft.scenes), remembered)
    told = director.notes(verdict, len(draft.scenes))
    cost, final = answer.cost_usd, draft
    if found:
        again = director.rewrite_prompt(prompt, draft.model_dump_json(indent=2), found, told)
        rewritten = ctx.llm_heavy.complete(script_request(system, again, ctx.topic, structure))
        cost += rewritten.cost_usd
        final = parse_script(rewritten.text)
        broken = check_script(final, ctx.series, structure)
        if broken:
            raise StepError(
                "script rewritten for the director breaks series rules: " + "; ".join(broken),
                retryable=True,
            )
    record = {
        "verdict": verdict.model_dump(),
        "problems": found,
        "notes": told,
        "rewritten": bool(found),
        "draft": draft.model_dump() if found else None,
    }
    info = {"provider": answer.provider, "model": answer.model, "cost_usd": answer.cost_usd}
    write_output(review, json.dumps(record, indent=2, ensure_ascii=False).encode(), key, info)
    if not found:
        return final, cost, ("director: no problems",)
    return final, cost, (f"director: {len(found)} problem(s), rewritten once: {'; '.join(found)}",)


def load(run_dir: Path) -> Script:
    """Read the script written by `run` (used by later steps)."""
    path = run_dir / OUTPUT
    try:
        return Script.model_validate_json(path.read_text(encoding="utf-8"))
    except FileNotFoundError as e:
        raise StepError(f"{path} not found: run the script step first", retryable=False) from e
