"""Pacing: pauses after sentences and scenes, timings moved with them, cuts on the voice."""

import wave
from pathlib import Path

import numpy as np
import pytest

from pipeline import pacing
from pipeline.steps.captions import CaptionWord, Chunk


def _words(*spans: tuple[str, float, float]) -> list[CaptionWord]:
    return [CaptionWord(text, start, end) for text, start, end in spans]


# Two scenes: "Do not stop. It sees you." | "Keep driving."
WORDS = _words(
    ("Do", 0.0, 0.2),
    ("not", 0.25, 0.4),
    ("stop.", 0.45, 0.8),
    ("It", 1.0, 1.1),
    ("sees", 1.15, 1.4),
    ("you.", 1.45, 1.8),
    ("Keep", 2.0, 2.3),
    ("driving.", 2.35, 2.9),
)
SCENES = [6, 2]


def test_a_scene_gets_the_scene_pause_and_a_sentence_the_sentence_pause() -> None:
    found = pacing.pauses(WORDS, SCENES, sentence_s=0.3, scene_s=0.8)

    assert found == [pacing.Pause(at_s=0.9, length_s=0.3), pacing.Pause(at_s=1.9, length_s=0.8)]


def test_no_pause_after_the_last_word_or_inside_a_sentence() -> None:
    found = pacing.pauses(WORDS, SCENES, sentence_s=0.3, scene_s=0.8)

    assert all(p.at_s < WORDS[-1].end for p in found)
    assert len(found) == 2  # "Do not" and "It sees" run on


@pytest.mark.parametrize(
    ("sentence_s", "scene_s", "scenes"),
    [(0.0, 0.0, SCENES), (0.3, 0.8, [5, 2])],  # nothing asked; words that miss the scenes
)
def test_the_voice_stays_as_spoken(sentence_s: float, scene_s: float, scenes: list[int]) -> None:
    assert pacing.pauses(WORDS, scenes, sentence_s=sentence_s, scene_s=scene_s) == []


def test_a_sentence_ending_in_a_quote_still_ends() -> None:
    words = _words(("“Stop.”", 0.0, 0.5), ("Now.", 0.7, 1.0))

    assert pacing.pauses(words, [2], sentence_s=0.4, scene_s=0.0) == [pacing.Pause(0.6, 0.4)]


def test_every_timing_after_a_pause_moves_by_it() -> None:
    found = pacing.pauses(WORDS, SCENES, sentence_s=0.3, scene_s=0.8)

    moved = pacing.paced_words(WORDS, found)

    assert [w.text for w in moved] == [w.text for w in WORDS]
    assert moved[2] == WORDS[2]  # before the first pause
    assert moved[3].start == pytest.approx(1.3)  # after 0.3 s
    assert moved[6].start == pytest.approx(3.1)  # after 0.3 + 0.8 s
    assert all(
        m.end - m.start == pytest.approx(w.end - w.start) for m, w in zip(moved, WORDS, strict=True)
    )


def test_a_pause_on_a_word_boundary_keeps_the_end_before_and_the_start_after() -> None:
    found = [pacing.Pause(at_s=1.0, length_s=0.5)]

    assert pacing.shift(1.0, found, is_end=True) == 1.0
    assert pacing.shift(1.0, found) == 1.5


def test_chunks_move_with_their_words() -> None:
    found = [pacing.Pause(at_s=0.9, length_s=0.3)]
    chunks = [Chunk("Do not stop.", 0.0, 0.8, 0, 2), Chunk("It sees you.", 1.0, 1.8, 3, 5)]

    moved = pacing.paced_chunks(chunks, found)

    assert moved[0] == chunks[0]
    assert (moved[1].start, moved[1].end) == pytest.approx((1.3, 2.1))
    assert (moved[1].first, moved[1].last) == (3, 5)


def test_a_scene_cuts_just_before_its_first_word() -> None:
    counts = pacing.scene_counts(WORDS, SCENES, 3.0, 30)

    assert counts is not None
    assert counts[0] == round((2.0 - pacing.CUT_LEAD_S) * 30)  # "Keep" starts at 2.0 s
    assert sum(counts) == 90


def test_a_short_gap_moves_the_cut_by_half_of_it() -> None:
    words = _words(("Stop.", 0.0, 0.95), ("Go.", 1.0, 1.5))

    assert pacing.scene_counts(words, [1, 1], 1.5, 100) == [98, 52]  # cut at 0.975 s


@pytest.mark.parametrize("scenes", [[5, 2], [8, 0, 0]])
def test_cuts_the_timings_cannot_place_are_left_to_the_share_of_words(scenes: list[int]) -> None:
    assert pacing.scene_counts(WORDS, scenes, 3.0, 30) is None


def _tone_wav(path: Path, seconds: float) -> None:
    t = np.arange(round(seconds * pacing.SAMPLE_RATE)) / pacing.SAMPLE_RATE
    pcm = (np.sin(2 * np.pi * 440 * t) * 16000).astype("<i2")
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(pacing.SAMPLE_RATE)
        out.writeframes(pcm.tobytes())


def _samples(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wav:
        return np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")


@pytest.mark.usefixtures("ffmpeg")
def test_the_paced_voice_holds_silence_where_the_pauses_go(tmp_path: Path) -> None:
    _tone_wav(tmp_path / "voice.wav", 2.0)
    found = [pacing.Pause(at_s=0.5, length_s=0.4), pacing.Pause(at_s=1.5, length_s=0.6)]

    paced = _samples(pacing.pace_voice(tmp_path / "voice.wav", found, tmp_path / "paced.wav"))

    rate = pacing.SAMPLE_RATE
    assert len(paced) == pytest.approx(3.0 * rate, abs=rate * 0.01)
    assert not paced[int(0.55 * rate) : int(0.85 * rate)].any()  # first pause
    assert not paced[int(1.95 * rate) : int(2.45 * rate)].any()  # second, moved by the first
    assert np.abs(paced[int(1.0 * rate) : int(1.8 * rate)]).max() > 10000  # the voice goes on


@pytest.mark.usefixtures("ffmpeg")
def test_the_tail_holds_silence_after_the_last_word(tmp_path: Path) -> None:
    _tone_wav(tmp_path / "voice.wav", 1.0)

    paced = _samples(pacing.pace_voice(tmp_path / "voice.wav", [], tmp_path / "p.wav", tail_s=1.5))

    rate = pacing.SAMPLE_RATE
    assert len(paced) == pytest.approx(2.5 * rate, abs=rate * 0.01)
    assert np.abs(paced[int(0.2 * rate) : int(0.8 * rate)]).max() > 10000
    assert not paced[int(1.05 * rate) :].any()
