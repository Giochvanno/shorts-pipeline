"""Step `package`: the finished video -> runs/<id>/upload.md (+ upload.json for tools).

The text a person needs to upload by hand: three titles to pick from, a description
ending in the series' sign-off and hashtags, a question to pin as the first comment, and
a checklist (the AI disclosure, the file). Written by the light LLM from the script, in
the series' voice (`package` in its series file). The video itself is not changed.

upload.json holds the same, structured, for a later upload step.
"""

import json
import re
from pathlib import Path
from string import Template

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from pipeline.adapters.llm import LlmRequest
from pipeline.artifacts import input_hash, is_cached, read_meta, write_output
from pipeline.config import SeriesConfig
from pipeline.steps import render
from pipeline.steps import script as script_step
from pipeline.steps.base import StepContext, StepError, StepResult

OUTPUT = "upload.md"
DATA = "upload.json"
PROMPTS_DIR = Path(__file__).resolve().parents[1] / "prompts"
TITLE_MAX = 90  # YouTube allows 100; the end of a long title is cut in the feed anyway
VIDEO_TAGS = 2  # the video's own hashtags, after the series' ones
MAX_HASHTAGS = 8  # YouTube ignores every hashtag of a video that has more than 15
_HASHTAG = re.compile(r"^#\w+$")
_LANGUAGES = {"en": "English", "ru": "Russian", "es": "Spanish", "pt": "Portuguese"}


class Package(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    titles: list[str] = Field(min_length=3, max_length=3)
    description: str = Field(min_length=1, max_length=2000)
    hashtags: list[str] = Field(default_factory=list, max_length=MAX_HASHTAGS)
    pinned_comment: str = Field(min_length=1, max_length=300)


def build_prompts(
    series: SeriesConfig, script: script_step.Script, topic: str, duration_s: float, language: str
) -> tuple[str, str]:
    pkg = series.package
    style = (
        f"- How titles sound on this channel: {pkg.title_style.strip()}\n"
        if pkg.title_style.strip()
        else ""
    )
    system = Template((PROMPTS_DIR / "package_system.md").read_text(encoding="utf-8"))
    user = Template((PROMPTS_DIR / "package_user.md").read_text(encoding="utf-8"))
    narration = "\n".join(f"{i}. {s.narration}" for i, s in enumerate(script.scenes, start=1))
    return (
        system.substitute(
            language=_LANGUAGES.get(language, language),
            title_max=str(TITLE_MAX),
            title_style=style,
            video_tags=str(VIDEO_TAGS),
            series_tags=" ".join(pkg.hashtags) or "none",
        ),
        user.substitute(
            topic=topic,
            duration=f"{duration_s:.0f}",
            narration=narration,
            setting=f"\nWhere it happens: {script.setting}\n" if script.setting else "",
        ),
    )


def parse_package(text: str) -> Package:
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match is None:
        raise StepError("LLM answer contains no JSON object", retryable=True)
    try:
        return Package.model_validate(json.loads(match.group(0)))
    except (json.JSONDecodeError, ValidationError) as e:
        raise StepError(f"LLM answer is not an upload package: {e}", retryable=True) from e


def check_package(package: Package) -> list[str]:
    """What a package must satisfy. Empty list = OK."""
    problems = [
        f"title {i} is {len(t)} characters (at most {TITLE_MAX})"
        for i, t in enumerate(package.titles, start=1)
        if len(t.strip()) > TITLE_MAX
    ]
    if any(not t.strip() for t in package.titles):
        problems.append("a title is empty")
    if len({t.strip().lower() for t in package.titles}) < len(package.titles):
        problems.append("two titles are the same")
    if "#" in package.description or "http" in package.description.lower():
        problems.append("hashtags or links in the description")
    problems += [
        f"hashtag {t!r}: # and one word" for t in package.hashtags if not _HASHTAG.match(t)
    ]
    if len(package.hashtags) > VIDEO_TAGS:
        problems.append(f"{len(package.hashtags)} hashtags of its own (at most {VIDEO_TAGS})")
    return problems


def hashtags(series: SeriesConfig, package: Package) -> list[str]:
    """The series' hashtags first, then the video's own; no repeats (any case)."""
    chosen: list[str] = []
    for tag in [*series.package.hashtags, *package.hashtags]:
        if tag.lower() not in {c.lower() for c in chosen}:
            chosen.append(tag)
    return chosen[:MAX_HASHTAGS]


def description(series: SeriesConfig, package: Package) -> str:
    """What goes into YouTube's description box, as it is."""
    parts = [package.description.strip()]
    if series.package.sign_off.strip():
        parts.append(series.package.sign_off.strip())
    tags = hashtags(series, package)
    if tags:
        parts.append(" ".join(tags))
    return "\n\n".join(parts)


def markdown(ctx: StepContext, package: Package, duration_s: float) -> str:
    titles = "\n".join(f"{i}. {t.strip()}" for i, t in enumerate(package.titles, start=1))
    checklist = [f"- [ ] Video: runs/{ctx.video_id}/{render.OUTPUT} ({duration_s:.1f} s)"]
    if ctx.series.package.disclose_ai:
        checklist.append(
            "- [ ] Altered or synthetic content: **Yes** (realistic AI frames, synthetic voice)"
        )
    checklist.append("- [ ] Pin the comment below once the video is up")
    return "\n".join(
        [
            f"# Upload: video {ctx.video_id}",
            "",
            f"Topic: {ctx.topic}",
            "",
            "## Titles (pick one)",
            "",
            titles,
            "",
            "## Description",
            "",
            "```",
            description(ctx.series, package),
            "```",
            "",
            "## Pinned comment",
            "",
            package.pinned_comment.strip(),
            "",
            "## Checklist",
            "",
            *checklist,
            "",
        ]
    )


def run(ctx: StepContext) -> StepResult:
    output, data = ctx.run_dir / OUTPUT, ctx.run_dir / DATA
    video = ctx.run_dir / render.OUTPUT
    meta = read_meta(video)
    if meta is None or not video.exists():
        raise StepError(f"{video} not found: run the render step first", retryable=False)
    duration_s = float(meta.get("duration_s", 0.0))
    script = script_step.load(ctx.run_dir)
    system, prompt = build_prompts(ctx.series, script, ctx.topic, duration_s, ctx.language)
    key = input_hash(
        {
            "step": "package",
            "system": system,
            "prompt": prompt,
            "series": ctx.series.package.model_dump(),
            "provider": ctx.llm_light.provider,
            "model": ctx.llm_light.model,
            "revision": ctx.revision,
        }
    )
    if is_cached(output, key) and is_cached(data, key):
        return StepResult(outputs=(output, data), cost_usd=0.0, cached=True)

    response = ctx.llm_light.complete(
        LlmRequest(task="package", system=system, prompt=prompt, tags={"topic": ctx.topic})
    )
    package = parse_package(response.text)
    problems = check_package(package)
    if problems:
        raise StepError("upload package breaks its rules: " + "; ".join(problems), retryable=True)

    info = {"provider": response.provider, "model": response.model, "cost_usd": response.cost_usd}
    structured = {
        "titles": [t.strip() for t in package.titles],
        "description": description(ctx.series, package),
        "hashtags": hashtags(ctx.series, package),
        "pinned_comment": package.pinned_comment.strip(),
        "altered_content": ctx.series.package.disclose_ai,
    }
    write_output(data, json.dumps(structured, indent=2, ensure_ascii=False).encode(), key, info)
    write_output(output, markdown(ctx, package, duration_s).encode("utf-8"), key, info)
    return StepResult(
        outputs=(output, data),
        cost_usd=response.cost_usd,
        cached=False,
        notes=(f"upload text: runs/{ctx.video_id}/{OUTPUT}",),
    )


def load(run_dir: Path) -> dict[str, object]:
    """The structured package (for a later upload step)."""
    try:
        loaded: dict[str, object] = json.loads((run_dir / DATA).read_text(encoding="utf-8"))
    except FileNotFoundError as e:
        raise StepError(
            f"{run_dir / DATA} not found: run the package step first", retryable=False
        ) from e
    return loaded
