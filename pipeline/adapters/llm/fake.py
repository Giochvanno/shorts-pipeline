"""Fake LLM: deterministic, offline, free. Same request -> same answer.

Each task has a responder that produces a plausible answer for that task.
Chaos options (random failures, latency, garbage) are added with the runner.
"""

import hashlib
import json
import re
from collections.abc import Callable, Mapping
from typing import Any

from pipeline.adapters.llm.base import LlmRequest, LlmResponse

Responder = Callable[[LlmRequest], str]


def _pick(options: list[str], seed: str) -> str:
    digest = int(hashlib.sha256(seed.encode()).hexdigest(), 16)
    return options[digest % len(options)]


# Read from the script prompt, as the real model reads them: the scene count and length
# asked for, the series' shots and whether it keeps one setting
# (pipeline/prompts/script_system.md).
_SCENE_RANGE = re.compile(r"^- (\d+) to \d+ scenes\.", re.MULTILINE)
_MAX_WORDS = re.compile(r"^- Total length: \d+ to (\d+) spoken words", re.MULTILINE)
_SHOT = re.compile(r"^    - ([a-z][a-z0-9_-]*): ", re.MULTILINE)
_SETTING = '"setting": "..."'
_SUBJECT = '"subject": "..."'


def _fit(scenes: list[tuple[str, str]], max_words: int) -> list[tuple[str, str]]:
    """Shorten every line after the hook until the script fits `max_words`."""
    hook, rest = scenes[0], scenes[1:]
    each = max((max_words - len(hook[0].split())) // max(len(rest), 1), 3)
    short = [(" ".join(n.split()[:each]).rstrip(",.") + ".", v) for n, v in rest]
    return [hook, *short]


_SHORT_SCENE = ("It is still out there.", "a long empty corridor at night")


def fake_script(request: LlmRequest) -> str:
    topic = request.tags.get("topic", "this fact")
    structure = request.tags.get("structure", "question_reveal")
    place = _pick(["a quiet museum hall", "an open field at dawn", "a small workshop"], topic)
    scenes = [
        ("This one sounds made up.", f"wide view of {place}"),
        (
            f"Today we look at {topic}, and the real answer is simpler than the myth.",
            "an old map spread on a wooden table",
        ),
        (
            "Scientists measured it again and again, and the numbers kept telling the same story.",
            "a row of glass jars catching soft light",
        ),
        (
            "The surprising part is how close to you this happens, almost every single day.",
            "a city street seen from a rooftop",
        ),
        (
            "Once you know it, you start noticing it everywhere you look around you.",
            "a window with rain drops and a calm sky",
        ),
        (
            "Next time you see it, you will know exactly what is going on there.",
            f"wide view of {place} at dusk",
        ),
    ]
    wanted = _SCENE_RANGE.search(request.system)
    while wanted and len(scenes) < int(wanted.group(1)):
        scenes.insert(-1, _SHORT_SCENE)  # a few words each: the length stays in range
    longest = _MAX_WORDS.search(request.system)
    if longest and sum(len(n.split()) for n, _ in scenes) > int(longest.group(1)):
        scenes = _fit(scenes, int(longest.group(1)))
    shots = _SHOT.findall(request.system)
    setting = (
        {"setting": "a quiet valley road in late autumn"} if _SETTING in request.system else {}
    )
    if _SUBJECT in request.system:
        setting["subject"] = f"the subject of {topic}"
    return json.dumps(
        {
            "structure": structure,
            **setting,
            "scenes": [
                {
                    "narration": n,
                    "visual": v,
                    "lighting": "soft morning light",
                    **({"shot": shots[i % len(shots)]} if shots else {}),
                    "is_key": i in (3, 4),  # the street and the rain: things that move
                }
                for i, (n, v) in enumerate(scenes)
            ],
            "sources": ["Fake Encyclopedia, entry 42"],
        }
    )


# Read from the storyboard prompt (pipeline/prompts/storyboard_system.md).
_SHOT_RANGE = re.compile(r"^- (\d+) to (\d+) shots\.", re.MULTILINE)
_MIN_WORDS = re.compile(r"^- Total length: (\d+) to \d+ spoken words", re.MULTILINE)

# A short story in the library's own words: every place, spot and state exists, the
# hook is five words, no line is longer than five, and no frame repeats the one before.
_BOARD: list[dict[str, Any]] = [
    {"narration": "Your phone lights up again.", "place": "bedroom", "camera": "wide",
     "hero": {"at": "bed", "feeling": "uneasy", "holds": "phone"},
     "sounds": [{"cue": "buzz", "at": 0.1}]},
    {"narration": "Sam wants you downstairs now.", "show": "phone",
     "phone": {"contact": "Sam", "clock": "2:14", "messages": [
         {"text": "are you awake", "at": 0.1}, {"text": "open the door", "at": 0.5}]}},
    {"narration": "You walk to the door.", "place": "hallway", "camera": "wide",
     "hero": {"at": "living_doorway", "feeling": "uneasy",
              "action": {"do": "walk", "to": "by_front_door", "at": 0.05}}},
    {"narration": "Two feet wait outside it.", "place": "hallway", "camera": "close",
     "focus": "under_door", "changes": [{"at": 0.4, "set": "feet", "to": 1, "how": "snap"}],
     "sounds": [{"cue": "creak", "at": 0.4}]},
    {"narration": "Your hand finds the chain.", "place": "hallway", "camera": "medium",
     "focus": "hero", "hero": {"at": "by_front_door", "feeling": "afraid",
                               "action": {"do": "reach", "to": "chain", "at": 0.3}},
     "changes": [{"at": 0.7, "set": "knock", "how": "pulse", "times": 3}]},
    {"narration": "Behind you, the wardrobe opens.", "place": "bedroom", "camera": "close",
     "focus": "closet_gap", "move": "push_in",
     "changes": [{"at": 0.1, "set": "closet", "to": 0.6}, {"at": 0.7, "set": "eyes", "to": 1,
                                                          "how": "snap"}],
     "sounds": [{"cue": "sting", "at": 0.7}]},
    {"narration": "Then Sam texts you again.", "show": "phone",
     "phone": {"contact": "Sam", "clock": "2:15", "messages": [
         {"text": "why are you whispering", "at": 0.2}]}},
    {"narration": "Sam was never outside.", "show": "black",
     "sounds": [{"cue": "boom", "at": 0.2}], "highlight": "never"},
]  # fmt: skip
_QUIET: dict[str, Any] = {
    "narration": "The house is very quiet.",
    "place": "living_room",
    "camera": "wide",
    "hero": {"at": "couch", "feeling": "calm"},
}


def fake_storyboard(request: LlmRequest) -> str:
    topic = request.tags.get("topic", "this story")
    shots = [dict(shot) for shot in _BOARD]
    wanted = _SHOT_RANGE.search(request.system)
    least = _MIN_WORDS.search(request.system)
    low, high = (int(wanted.group(1)), int(wanted.group(2))) if wanted else (len(shots),) * 2
    need = max(low, -(-int(least.group(1)) // 5)) if least else low
    while len(shots) < min(need, high):  # before the last phone shot, framed in turn
        camera = ("wide", "medium")[len(shots) % 2]
        shots.insert(len(shots) - 2, {**_QUIET, "camera": camera})
    del shots[high:-1]
    subject = {"subject": f"the visitor of {topic}"} if _SUBJECT in request.system else {}
    return json.dumps(
        {
            "structure": request.tags.get("structure", ""),
            **subject,
            "look": {"hoodie": "green", "hair": "brown", "skin": "medium"},
            "places": {"bedroom": {"options": {"lamp": True}, "state": {"lamp": 0.8}}},
            "shots": shots,
        }
    )


def fake_package(request: LlmRequest) -> str:
    topic = request.tags.get("topic", "this video")
    return json.dumps(
        {
            "titles": [
                f"Nobody tells you this about {topic}"[:80],
                f"The truth about {topic}"[:80],
                f"Watch this before you think about {topic} again"[:80],
            ],
            "description": f"A short story about {topic}.\nWatch it to the end.",
            "hashtags": ["#shorts"],
            "pinned_comment": "Did you see it coming?",
        }
    )


def fake_director(request: LlmRequest) -> str:
    """A director that finds nothing: tests that need problems pass their own responder."""
    return json.dumps(
        {
            "hook": {"ok": True, "why": "reads at once"},
            "stakes": {"ok": True, "why": "it is coming for the viewer"},
            "repeats": [],
            "mismatches": [],
            "undrawable": [],
            "dull": [],
        }
    )


DEFAULT_RESPONDERS: Mapping[str, Responder] = {
    "script": fake_script,
    "storyboard": fake_storyboard,
    "package": fake_package,
    "director": fake_director,
}


class FakeLlm:
    def __init__(
        self,
        model: str = "fake-llm",
        responders: Mapping[str, Responder] | None = None,
    ) -> None:
        self._model = model
        self._responders = dict(DEFAULT_RESPONDERS if responders is None else responders)
        self.calls: list[LlmRequest] = []  # tests assert on this: "was it called twice?"

    @property
    def provider(self) -> str:
        return "fake"

    @property
    def model(self) -> str:
        return self._model

    def complete(self, request: LlmRequest) -> LlmResponse:
        self.calls.append(request)
        responder = self._responders.get(request.task)
        if responder is None:
            raise ValueError(f"FakeLlm has no responder for task {request.task!r}")
        text = responder(request)
        return LlmResponse(
            text=text,
            provider=self.provider,
            model=self.model,
            input_tokens=len((request.system + request.prompt).split()),
            output_tokens=len(text.split()),
            cost_usd=0.0,
        )
