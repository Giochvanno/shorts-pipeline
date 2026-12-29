"""The director: a second Claude reads the storyboard before any frame is paid for.

The writer drafts the script; code checks what can be counted (length, scenes, shots and
their repeats, forbidden words). The director answers a questionnaire on what needs
judgement: does the hook read in a second, are rooms or views repeated for no reason,
does each image show its line, does any scene ask the image model for what it cannot
draw. Code turns the answers into problems, as with the frame review, and the writer
gets one rewrite with them. A rewrite that breaks a code check fails the step as usual.

On by series (`script.director`). Videos 16-18 are why: a scene that needed a joint
bent backward failed three frames, a house drawn from the street, and the same front
door in four of nine scenes, all visible in the text before a cent was spent.

A drawn series has its own questionnaire (director_drawn_system.md): its frames are drawn
in code, so "can an image model draw it" becomes "will it read on a phone".
"""

import json
import re
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from pipeline.adapters.llm import LlmRequest
from pipeline.steps.base import StepError

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
SYSTEM_FILE = "director_system.md"
DRAWN_SYSTEM_FILE = "director_drawn_system.md"  # drawn videos: frames in code, not images
CANNOT_DRAW = "image models cannot draw this well"
WILL_NOT_READ = "a viewer will not read this on a phone"


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Hook(_Model):
    ok: bool
    why: str = ""


class Repeat(_Model):
    scenes: list[int] = Field(min_length=2)
    what: str = ""


class SceneNote(_Model):
    scene: int = Field(ge=1)
    why: str = ""


class Similar(_Model):
    video: int
    what: str = ""


class Verdict(_Model):
    hook: Hook
    # Is something at stake for the viewer? Video 21 was a wooden radio that moved about a
    # bright house: well made, nothing to fear. Missing in an answer: taken as ok.
    stakes: Hook = Hook(ok=True)
    similar: list[Similar] = Field(default_factory=list)
    repeats: list[Repeat] = Field(default_factory=list)
    mismatches: list[SceneNote] = Field(default_factory=list)
    undrawable: list[SceneNote] = Field(default_factory=list)
    dull: list[SceneNote] = Field(default_factory=list)  # told to the writer, never decisive


class _Scene(Protocol):
    @property
    def narration(self) -> str: ...
    @property
    def visual(self) -> str: ...
    @property
    def shot(self) -> str | None: ...
    @property
    def lighting(self) -> str | None: ...


class Storyboard(Protocol):
    """What the director reads of a script (pipeline.steps.script.Script)."""

    @property
    def setting(self) -> str | None: ...
    @property
    def scenes(self) -> Sequence[_Scene]: ...


def system_prompt(file: str = SYSTEM_FILE) -> str:
    return (PROMPTS_DIR / file).read_text(encoding="utf-8")


def storyboard(script: Storyboard) -> str:
    """The draft as the director reads it: each scene's line, shot, image and light."""
    lines: list[str] = []
    if script.setting:
        lines += [f"Where it happens: {script.setting}", ""]
    for number, scene in enumerate(script.scenes, start=1):
        shot = f" (shot: {scene.shot})" if scene.shot else ""
        light = f" Light: {scene.lighting}." if scene.lighting else ""
        lines += [
            f"Scene {number}{shot}",
            f'  Says: "{scene.narration}"',
            f"  Image: {scene.visual.rstrip('.')}.{light}",
        ]
    return "\n".join(lines)


def request(topic: str, script: Storyboard, recent: Sequence[str] = ()) -> LlmRequest:
    """`recent`: the series' memory, one line per earlier video (script.recall)."""
    return _request(topic, storyboard(script), recent, SYSTEM_FILE)


def drawn_request(topic: str, board: str, recent: Sequence[str] = ()) -> LlmRequest:
    """The same for a drawn video: `board` is its storyboard as text, scene by scene."""
    return _request(topic, board, recent, DRAWN_SYSTEM_FILE)


def _request(topic: str, board: str, recent: Sequence[str], file: str) -> LlmRequest:
    remembered = (
        "Recent videos of this series:\n" + "\n".join(f"- {line}" for line in recent) + "\n\n"
        if recent
        else ""
    )
    return LlmRequest(
        task="director",
        system=system_prompt(file),
        prompt=f"Topic: {topic}\n\n{remembered}{board}",
        tags={"topic": topic},
    )


def parse_verdict(text: str) -> Verdict:
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match is None:
        raise StepError("the director's answer contains no JSON object", retryable=True)
    try:
        return Verdict.model_validate(json.loads(match.group(0)))
    except (json.JSONDecodeError, ValidationError) as e:
        raise StepError(f"the director's answer is not a verdict: {e}", retryable=True) from e


def problems(
    verdict: Verdict,
    scenes: int,
    remembered: Collection[int] = frozenset(),
    undrawable: str = CANNOT_DRAW,
) -> list[str]:
    """What the writer must fix: decided here in code from the answers. Notes about a
    scene the draft does not have, or a video it was not shown, are dropped (the
    director misread the numbers)."""
    found = [] if verdict.hook.ok else [f"scene 1 (the hook): {verdict.hook.why}"]
    if not verdict.stakes.ok:
        found.append(f"the stakes: {verdict.stakes.why}")
    found += [
        f"too close to recent video {s.video}: {s.what}"
        for s in verdict.similar
        if s.video in remembered
    ]
    found += [
        f"scenes {', '.join(map(str, r.scenes))} repeat {r.what}"
        for r in verdict.repeats
        if all(1 <= s <= scenes for s in r.scenes)
    ]
    found += [
        f"scene {n.scene}: the image does not show the line - {n.why}"
        for n in verdict.mismatches
        if n.scene <= scenes
    ]
    found += [
        f"scene {n.scene}: {undrawable} - {n.why}" for n in verdict.undrawable if n.scene <= scenes
    ]
    return found


def notes(verdict: Verdict, scenes: int) -> list[str]:
    """Worth telling the writer along with the problems, never a reason to rewrite."""
    return [
        f"scene {n.scene} explains instead of moving on - {n.why}"
        for n in verdict.dull
        if n.scene <= scenes
    ]


def rewrite_prompt(prompt: str, draft_json: str, found: list[str], extra: list[str]) -> str:
    """The writer's own prompt, its draft and what the director found."""
    listed = "\n".join(f"- {p}" for p in [*found, *extra])
    return (
        f"{prompt}\n\nYour draft:\n{draft_json}\n\n"
        f"A director read the draft before any image was drawn and found:\n{listed}\n\n"
        "Write the whole script again in the same JSON format. Fix exactly these and keep "
        "everything else that works."
    )
