"""Pacing: silence added to the voice after sentences and between scenes, and scene cuts
placed on the voice. Code only, $0, the same for any voice provider.

Video 15 showed both problems: 66 words in 26 s with 0.1-0.3 s between sentences felt
rushed, and scenes timed by their share of words cut up to 0.9 s off the line they
illustrate (the creature's close-up came during the line before its reveal).

A pause goes in the middle of the gap between a sentence's last word and the next word,
so no breath or word tail is cut. Every timing after it moves by its length: the voice,
the captions and the scene cuts stay together.
"""

import wave
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np

from pipeline.media import decode_pcm16
from pipeline.steps.captions import CaptionWord, Chunk

PACING_VERSION = 1
SAMPLE_RATE = 48_000
SENTENCE_END = (".", "!", "?")
# A scene's picture comes this much before its first word (or half the gap before it, if
# shorter): a cut a few frames ahead of the line reads as cause, one after it as a lag.
CUT_LEAD_S = 0.1


@dataclass(frozen=True, slots=True)
class Pause:
    at_s: float  # in the voice as spoken, between two words
    length_s: float


def _ends_sentence(word: str) -> bool:
    return word.rstrip("\"')]\u201d\u2019").endswith(SENTENCE_END)


def scene_starts(scene_words: Sequence[int]) -> list[int]:
    """The index of each scene's first word in the whole narration."""
    starts, total = [], 0
    for count in scene_words:
        starts.append(total)
        total += count
    return starts


def pauses(
    words: Sequence[CaptionWord],
    scene_words: Sequence[int],
    *,
    sentence_s: float,
    scene_s: float,
) -> list[Pause]:
    """Where silence goes: `scene_s` before each scene after the first, `sentence_s`
    after any other sentence. None after the last word, none if the words do not match
    the scenes (then the voice is kept as it is)."""
    if len(words) != sum(scene_words) or (sentence_s <= 0 and scene_s <= 0):
        return []
    scene_first = set(scene_starts(scene_words)[1:])
    found: list[Pause] = []
    for i, (word, following) in enumerate(pairwise(words)):
        if i + 1 in scene_first:
            length = scene_s
        elif _ends_sentence(word.text):
            length = sentence_s
        else:
            continue
        if length > 0:
            gap_end = max(following.start, word.end)
            found.append(Pause(at_s=(word.end + gap_end) / 2, length_s=length))
    return found


def shift(t: float, found: Sequence[Pause], *, is_end: bool = False) -> float:
    """A time in the voice as spoken -> the same moment in the paced voice. An end that
    falls exactly on a pause stays before it; a start there moves after it."""
    return t + sum(p.length_s for p in found if (p.at_s < t if is_end else p.at_s <= t))


def paced_words(words: Sequence[CaptionWord], found: Sequence[Pause]) -> list[CaptionWord]:
    return [
        CaptionWord(w.text, shift(w.start, found), shift(w.end, found, is_end=True)) for w in words
    ]


def paced_chunks(chunks: Sequence[Chunk], found: Sequence[Pause]) -> list[Chunk]:
    return [
        Chunk(c.text, shift(c.start, found), shift(c.end, found, is_end=True), c.first, c.last)
        for c in chunks
    ]


def total_s(found: Sequence[Pause]) -> float:
    return sum(p.length_s for p in found)


def pace_voice(voice: Path, found: Sequence[Pause], output: Path, *, tail_s: float = 0.0) -> Path:
    """The voice with silence inserted at each pause and `tail_s` of it after the end (the
    last frame holds while the last line lands), as a mono 16-bit WAV."""
    pcm = np.frombuffer(decode_pcm16(voice, sample_rate=SAMPLE_RATE), dtype="<i2")
    pieces, cursor = [], 0
    for pause in sorted(found, key=lambda p: p.at_s):
        cut = min(round(pause.at_s * SAMPLE_RATE), len(pcm))
        pieces += [pcm[cursor:cut], np.zeros(round(pause.length_s * SAMPLE_RATE), dtype="<i2")]
        cursor = max(cursor, cut)
    pieces += [pcm[cursor:], np.zeros(round(tail_s * SAMPLE_RATE), dtype="<i2")]
    with wave.open(str(output), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(SAMPLE_RATE)
        out.writeframes(np.concatenate(pieces).tobytes())
    return output


def scene_counts(
    words: Sequence[CaptionWord], scene_words: Sequence[int], total_s: float, fps: int
) -> list[int] | None:
    """Frames per scene with each cut CUT_LEAD_S before the scene's first word. None when
    the timings cannot place the cuts (words that do not match the scenes, a scene that
    would get no frame): the caller then times scenes by their share of words."""
    if len(words) != sum(scene_words) or not scene_words or min(scene_words) < 1:
        return None
    total_frames = round(total_s * fps)
    bounds = [0]
    for first in scene_starts(scene_words)[1:]:
        gap = max(words[first].start - words[first - 1].end, 0.0)
        cut = words[first].start - min(CUT_LEAD_S, gap / 2)
        bounds.append(round(cut * fps))
    bounds.append(total_frames)
    counts = [b - a for a, b in pairwise(bounds)]
    return counts if all(c >= 1 for c in counts) else None
