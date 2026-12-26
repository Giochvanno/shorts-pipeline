"""Music: the library on disk, choosing a track, and the generated drone."""

import wave
from pathlib import Path

import numpy as np
import pytest

from pipeline import music
from pipeline.media import measure_loudness
from pipeline.music import MusicError, Track


def _library(tmp_path: Path, manifest: str, files: tuple[str, ...] = ()) -> Path:
    for name in files:
        (tmp_path / name).write_bytes(b"audio")
    (tmp_path / music.MANIFEST).write_text(manifest, encoding="utf-8")
    return tmp_path


TWO_TRACKS = """
tracks:
  - file: hall.mp3
    moods: [dark, tense]
    licence: youtube-audio-library
  - file: signal.mp3
    moods: [Ambient]
    licence: cc-by
    credit: "Signal by Someone, CC BY 4.0"
"""


def test_no_manifest_is_an_empty_library(tmp_path: Path) -> None:
    assert music.load_library(tmp_path) == []


def test_tracks_load_with_their_files(tmp_path: Path) -> None:
    tracks = music.load_library(_library(tmp_path, TWO_TRACKS, ("hall.mp3", "signal.mp3")))

    assert [t.file for t in tracks] == ["hall.mp3", "signal.mp3"]
    assert tracks[0].path == tmp_path / "hall.mp3"


@pytest.mark.parametrize(
    ("manifest", "files", "message"),
    [
        pytest.param(TWO_TRACKS, ("hall.mp3",), "signal.mp3 is listed but not", id="missing-file"),
        pytest.param(
            "tracks:\n  - {file: a.mp3, moods: [dark], licence: cc-by}\n",
            ("a.mp3",),
            "needs its credit",
            id="cc-by-without-credit",
        ),
        pytest.param(
            "tracks:\n  - {file: a.mp3, moods: [dark], licence: stolen}\n",
            ("a.mp3",),
            "licence",
            id="unknown-licence",
        ),
        pytest.param(
            "tracks:\n  - {file: a.mp3, moods: [], licence: own}\n",
            ("a.mp3",),
            "moods",
            id="moodless",
        ),
        pytest.param("tracks: [", (), "tracks.yaml", id="broken-yaml"),
    ],
)
def test_a_bad_library_names_what_to_fix(
    tmp_path: Path, manifest: str, files: tuple[str, ...], message: str
) -> None:
    with pytest.raises(MusicError, match=message):
        music.load_library(_library(tmp_path, manifest, files))


def _track(file: str, *moods: str) -> Track:
    return Track(file=file, moods=list(moods), licence="own")


def test_a_track_must_share_a_mood_with_the_series() -> None:
    library = [_track("calm.mp3", "light"), _track("dread.mp3", "Dark")]

    assert music.choose_track(library, ["dark", "tense"], 1) == library[1]  # any case
    assert music.choose_track(library, ["epic"], 1) is None


def test_neighbouring_videos_get_different_tracks() -> None:
    library = [_track(f"{n}.mp3", "dark") for n in "abc"]
    picks = [music.choose_track(library, ["dark"], video).file for video in range(1, 4)]  # type: ignore[union-attr]

    assert sorted(picks) == ["a.mp3", "b.mp3", "c.mp3"]


def test_the_note_says_where_the_video_may_go_and_what_to_credit() -> None:
    audio_library = Track(file="hall.mp3", moods=["dark"], licence="youtube-audio-library")
    cc_by = Track(file="s.mp3", moods=["dark"], licence="cc-by", credit="S by X, CC BY 4.0")

    assert "YouTube only" in audio_library.note()
    assert "any platform" in cc_by.note()
    assert "S by X, CC BY 4.0" in cc_by.note()


# --- the drone --------------------------------------------------------------------


def test_the_drone_fills_the_time_and_fades_at_both_ends() -> None:
    samples = music.drone(3.0, seed=7, moods=["dark"])

    assert samples.dtype == np.float32
    assert len(samples) == 3 * music.SAMPLE_RATE
    assert np.abs(samples).max() <= 0.5 + 1e-6  # -6 dBFS: the render sets its loudness
    assert np.abs(samples[:100]).max() < 0.01 and np.abs(samples[-100:]).max() < 0.01
    assert np.sqrt(np.mean(samples**2)) > 0.05  # clearly audible in the middle


def test_the_same_video_always_gets_the_same_drone_and_others_a_different_one() -> None:
    first = music.drone(2.0, music.drone_seed("analog-horror", 1), ["dark"])
    again = music.drone(2.0, music.drone_seed("analog-horror", 1), ["dark"])
    other = music.drone(2.0, music.drone_seed("analog-horror", 2), ["dark"])

    assert np.array_equal(first, again)
    assert not np.allclose(first, other)


def _high_share(samples: np.ndarray) -> float:
    spectrum = np.abs(np.fft.rfft(samples)) ** 2
    freqs = np.fft.rfftfreq(len(samples), 1 / music.SAMPLE_RATE)
    return float(spectrum[(freqs > 600) & (freqs < 1500)].sum() / spectrum.sum())


def test_a_tense_mood_adds_a_high_trembling_tone() -> None:
    calm = music.drone(2.0, seed=3, moods=["dark"])
    tense = music.drone(2.0, seed=3, moods=["dark", "tense"])

    assert _high_share(tense) > 5 * _high_share(calm)


@pytest.mark.usefixtures("ffmpeg")
def test_the_drone_is_a_wav_ffmpeg_can_measure(tmp_path: Path) -> None:
    path = music.write_wav(music.drone(2.0, seed=1, moods=["dark"]), tmp_path / "d.wav")

    with wave.open(str(path)) as wav:
        assert (wav.getnchannels(), wav.getframerate()) == (1, music.SAMPLE_RATE)
        assert wav.getnframes() == 2 * music.SAMPLE_RATE
    assert measure_loudness(path) is not None
