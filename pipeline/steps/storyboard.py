"""Step `script` for a drawn series: topic -> runs/<id>/storyboard.json and script.json.

The writer answers in the storyboard vocabulary (pipeline/animate/storyboard.py); code
checks what can be counted (length, shots, the hook) and what can be drawn (places, spots,
states, reach, a walk's time), the director reads it as a viewer would, and one rewrite
fixes what it found, as for photo scripts. Next to the storyboard goes the video's script:
one scene per shot with its line and a sentence on what the shot shows, so the voice, the
captions, the upload text and the series' memory work as they do for photo videos.
"""

import json
import math
import re
from collections.abc import Sequence
from pathlib import Path
from string import Template

from pydantic import ValidationError

from pipeline import director
from pipeline.adapters.llm import LlmRequest, LlmResponse
from pipeline.animate import storyboard as sb
from pipeline.artifacts import input_hash, is_cached, write_output
from pipeline.config import DrawnConfig, SeriesConfig
from pipeline.steps import script
from pipeline.steps.base import StepContext, StepError, StepResult

OUTPUT = "storyboard.json"
PROMPTS_DIR = script.PROMPTS_DIR

# What a storyboard may claim. The script's rules ask for "sources"; a storyboard has none,
# and video 24 failed twice when the writer added the field it was told about.
CONTENT_RULES = {
    "facts": "Only real, checkable facts.",
    "fiction": (
        "Original fiction: invent your own characters, places and lore. Never use names,"
        " characters or lore from existing works (games, films, books, creepypastas, SCP,"
        " web series)."
    ),
}


def _drawn(series: SeriesConfig) -> DrawnConfig:
    if series.drawn is None:
        raise StepError(f"series {series.id!r} is not a drawn series", retryable=False)
    return series.drawn


def shot_word_limit(series: SeriesConfig) -> int:
    return math.floor(_drawn(series).max_shot_s * series.format.words_per_second)


def build_prompts(
    series: SeriesConfig,
    topic: str,
    structure: str,
    variety: dict[str, str] | None = None,
    recent: Sequence[str] = (),
) -> tuple[str, str]:
    fmt, drawn = series.format, _drawn(series)
    system = Template((PROMPTS_DIR / "storyboard_system.md").read_text(encoding="utf-8"))
    user = Template((PROMPTS_DIR / "storyboard_user.md").read_text(encoding="utf-8"))
    values = {
        **script.shared_values(series, topic, structure, variety, recent),
        "content_rule": CONTENT_RULES[series.script.kind],
        "min_shots": f"{fmt.scenes.min:g}",
        "max_shots": f"{fmt.scenes.max:g}",
        "shot_words": str(shot_word_limit(series)),
        "places": sb.vocabulary(drawn.places or None),
    }
    return system.substitute(values), user.substitute(values)


def parse_storyboard(text: str) -> sb.Storyboard:
    """Accept bare JSON or JSON wrapped in prose/code fences; reject anything else."""
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if match is None:
        raise StepError("LLM answer contains no JSON object", retryable=True)
    try:
        return sb.Storyboard.model_validate(json.loads(match.group(0)))
    except json.JSONDecodeError as e:
        raise StepError(
            f"LLM answer is not a valid storyboard: bad JSON ({e.msg})", retryable=True
        ) from e
    except ValidationError as e:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in err['loc']) or 'root'}: {err['msg']}"
            for err in e.errors(include_url=False)
        )
        raise StepError(f"LLM answer is not a valid storyboard: {problems}", retryable=True) from e


def check_storyboard(board: sb.Storyboard, series: SeriesConfig, structure: str) -> list[str]:
    """The series' rules and the library's: what is wrong, or nothing."""
    fmt, drawn = series.format, _drawn(series)
    problems: list[str] = []
    if board.structure != structure:
        problems.append(f"structure is {board.structure!r}, expected {structure!r}")
    shots = len(board.shots)
    if not fmt.scenes.min <= shots <= fmt.scenes.max:
        problems.append(f"{shots} shots, expected {fmt.scenes.min:g}-{fmt.scenes.max:g}")
    words = len(board.narration.split())
    duration = words / fmt.words_per_second
    if not fmt.duration_s.min <= duration <= fmt.duration_s.max:
        problems.append(
            f"~{duration:.0f} s ({words} words),"
            f" expected {fmt.duration_s.min:g}-{fmt.duration_s.max:g} s"
        )
    hook = len(board.shots[0].narration.split())
    if hook > script.hook_word_limit(series):
        problems.append(f"hook has {hook} words, limit is {script.hook_word_limit(series)}")
    if series.script.memory is not None and board.subject is None:
        problems.append('no "subject": this series remembers every video by it')
    problems += sb.problems(
        board,
        words_per_second=fmt.words_per_second,
        shot_pause_s=series.voice.scene_pause_s,
        max_shot_s=drawn.max_shot_s,
        allowed=drawn.places,
    )
    return problems


def board_text(board: sb.Storyboard) -> str:
    """The storyboard as the director reads it, scene by scene."""
    lines: list[str] = []
    for number, shot in enumerate(board.shots, start=1):
        lines += [
            f"Scene {number}",
            f'  Says: "{shot.narration}"',
            f"  Shows: {sb.describe(shot)}",
        ]
    return "\n".join(lines)


def to_script(board: sb.Storyboard) -> script.Script:
    """The video's script: what the voice says, and what each shot shows in words."""
    return script.Script(
        structure=board.structure,
        scenes=[
            script.Scene(narration=shot.narration, visual=sb.describe(shot)) for shot in board.shots
        ],
        subject=board.subject,
    )


def read(text: str, series: SeriesConfig, structure: str) -> tuple[sb.Storyboard | None, list[str]]:
    """The storyboard in an answer and what is wrong with it: a bad answer is a problem
    like any other, so the writer can be told about it."""
    try:
        board = parse_storyboard(text)
    except StepError as e:
        return None, [str(e)]
    return board, check_storyboard(board, series, structure)


def repair_prompt(prompt: str, draft: str, found: Sequence[str]) -> str:
    """The writer's own prompt, its draft and what code found wrong with it."""
    listed = "\n".join(f"- {p}" for p in found)
    return (
        f"{prompt}\n\nYour draft:\n{draft}\n\n"
        f"Code checked the draft before any frame was drawn and found:\n{listed}\n\n"
        "Write the whole storyboard again in the same JSON format. Fix exactly these and keep"
        " everything else that works."
    )


def write(
    ctx: StepContext, system: str, prompt: str, structure: str
) -> tuple[sb.Storyboard, float, LlmResponse, tuple[str, ...]]:
    """A storyboard that passes every check: the writer's answer, or one repair of it.

    A near miss (eyes in a wardrobe that is still shut, a field the schema does not know)
    goes back to the writer with what is wrong, instead of asking again from scratch: a
    fresh answer can miss in a new place, a told one fixes the one it missed."""
    first = ctx.llm_heavy.complete(request(system, prompt, ctx.topic, structure))
    board, found = read(first.text, ctx.series, structure)
    if board is not None and not found:
        return board, first.cost_usd, first, ()
    again = repair_prompt(prompt, _json_part(first.text), found)
    fixed = ctx.llm_heavy.complete(request(system, again, ctx.topic, structure))
    board, still = read(fixed.text, ctx.series, structure)
    if board is None or still:
        raise StepError(
            "storyboard breaks its rules after one repair: " + "; ".join(still), retryable=True
        )
    note = f"storyboard: repaired once ({'; '.join(found)})"
    return board, first.cost_usd + fixed.cost_usd, first, (note,)


def _json_part(text: str) -> str:
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    return match.group(0) if match else text


def request(system: str, prompt: str, topic: str, structure: str) -> LlmRequest:
    return LlmRequest(
        task="storyboard",
        system=system,
        prompt=prompt,
        tags={"topic": topic, "structure": structure},
    )


def run(ctx: StepContext) -> StepResult:
    run_dir = ctx.run_dir
    output, script_out, review = run_dir / OUTPUT, run_dir / script.OUTPUT, run_dir / script.REVIEW
    structure = script.choose_structure(ctx.series, ctx.video_id)
    variety = script.choose_variety(ctx.series, ctx.video_id)
    recent = script.recall(ctx.series, run_dir, ctx.history)
    system, prompt = build_prompts(ctx.series, ctx.topic, structure, variety, recent)
    directed = ctx.series.script.director
    key = input_hash(
        {
            "step": "storyboard",
            "system": system,
            "prompt": prompt,
            "provider": ctx.llm_heavy.provider,
            "model": ctx.llm_heavy.model,
            "revision": ctx.revision,
            **(
                {"director": director.system_prompt(director.DRAWN_SYSTEM_FILE)} if directed else {}
            ),
        }
    )
    outputs = (output, script_out, review) if directed else (output, script_out)
    if all(is_cached(path, key) for path in outputs):
        return StepResult(outputs=outputs, cost_usd=0.0, cached=True)

    board, cost, response, notes = write(ctx, system, prompt, structure)
    if directed:
        board, spent, told = _direct(ctx, board, system, prompt, structure, review, key, recent)
        cost += spent
        notes += told

    info = {
        "provider": response.provider,
        "model": response.model,
        "cost_usd": cost,
        "shots": len(board.shots),
        "words": len(board.narration.split()),
    }
    write_output(output, board.model_dump_json(indent=2).encode("utf-8"), key, info)
    write_output(script_out, to_script(board).model_dump_json(indent=2).encode("utf-8"), key, info)
    return StepResult(outputs=outputs, cost_usd=cost, cached=False, notes=notes)


def _direct(
    ctx: StepContext,
    draft: sb.Storyboard,
    system: str,
    prompt: str,
    structure: str,
    review: Path,
    key: str,
    recent: Sequence[str],
) -> tuple[sb.Storyboard, float, tuple[str, ...]]:
    """The director reads the draft; on problems the writer gets one rewrite with them."""
    answer = ctx.llm_heavy.complete(director.drawn_request(ctx.topic, board_text(draft), recent))
    verdict = director.parse_verdict(answer.text)
    remembered = {video_id for video_id, _ in ctx.history}
    found = director.problems(verdict, len(draft.shots), remembered, director.WILL_NOT_READ)
    told = director.notes(verdict, len(draft.shots))
    cost, final = answer.cost_usd, draft
    if found:
        again = director.rewrite_prompt(prompt, draft.model_dump_json(indent=2), found, told)
        final, spent, _, _ = write(ctx, system, again, structure)  # repaired once if need be
        cost += spent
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


def load(run_dir: Path) -> sb.Storyboard:
    """Read the storyboard written by `run` (used by the drawn render)."""
    path = run_dir / OUTPUT
    try:
        return sb.Storyboard.model_validate_json(path.read_text(encoding="utf-8"))
    except FileNotFoundError as e:
        raise StepError(f"{path} not found: run the script step first", retryable=False) from e
