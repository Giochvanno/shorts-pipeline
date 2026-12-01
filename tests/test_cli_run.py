"""The stage 1 goal, end to end: `python -m pipeline run --series fact-of-day` -> mp4."""

from pathlib import Path

import pytest

from pipeline.artifacts import read_meta
from pipeline.cli import CONTROL_FRAME, DB_NAME, LOG_NAME, main, pick_topic
from pipeline.media import probe
from pipeline.runner import DEFAULT_STEPS
from pipeline.state import StateStore, StepStatus
from pipeline.steps import render


@pytest.mark.usefixtures("ffmpeg")
def test_run_makes_a_shorts_video_even_under_chaos(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runs = tmp_path / "runs"
    code = main(
        ["run", "--series", "fact-of-day", "--runs-dir", str(runs),
         "--chaos", "0.2", "--seed", "3", "--retry-delay", "0"]
    )  # fmt: skip

    out = capsys.readouterr().out
    assert code == 0, out
    video = runs / "1" / "video.mp4"
    info = probe(video)
    assert (info.width, info.height) == (1080, 1920)
    assert "done in" in out
    assert "$0.000" in out
    assert "frame review: " in out  # the fake reviewer looked at every frame
    log = (runs / LOG_NAME).read_text(encoding="utf-8")
    assert log.count('"event": "step_done"') == len(DEFAULT_STEPS)

    assert main(["status", "--runs-dir", str(runs)]) == 0
    assert "done" in capsys.readouterr().out


def test_run_takes_the_next_unused_topic(tmp_path: Path) -> None:
    topics = ["comets", "glass", "honey"]
    with StateStore(tmp_path / DB_NAME) as store:
        store.create_video("fact-of-day", "Comets", ["script"])

        assert pick_topic(store, "fact-of-day", topics) == "glass"
        store.create_video("fact-of-day", "glass", ["script"])
        store.create_video("fact-of-day", "honey", ["script"])
        assert pick_topic(store, "fact-of-day", topics) is None


def test_real_images_without_a_key_stop_at_visuals_and_pay_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)  # no .env here: never read real keys in tests
    monkeypatch.delenv("FAL_KEY", raising=False)
    code = main(["run", "--series", "fact-of-day", "--runs-dir", str(tmp_path), "--real", "images"])

    out = capsys.readouterr().out
    assert code == 1
    assert "FAL_KEY is not set" in out
    with StateStore(tmp_path / DB_NAME) as store:
        (video,) = store.videos()
        assert store.step(video.id, "visuals").status == StepStatus.FAILED
        assert store.video_cost(video.id) == 0.0


def test_real_voice_without_real_timings_is_refused_before_anything_runs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    code = main(["run", "--series", "fact-of-day", "--runs-dir", str(tmp_path), "--real", "tts"])

    assert code == 2
    assert "--real stt" in capsys.readouterr().err
    with StateStore(tmp_path / DB_NAME) as store:
        assert store.videos() == []


def test_a_real_review_of_fake_frames_is_refused_before_anything_runs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fake frames are flat gradients: a real reviewer would turn every one down."""
    monkeypatch.chdir(tmp_path)
    args = ["run", "--series", "fact-of-day", "--runs-dir", str(tmp_path)]

    code = main([*args, "--real", "vision"])

    assert code == 2
    assert "--real images --real vision" in capsys.readouterr().err
    with StateStore(tmp_path / DB_NAME) as store:
        assert store.videos() == []


def test_chaos_is_refused_with_real_ports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["run", "--series", "fact-of-day", "--runs-dir", str(tmp_path)]
    code = main([*args, "--real", "llm", "--chaos", "0.2"])

    assert code == 2
    assert "fake ports only" in capsys.readouterr().err


def test_resume_of_unknown_video_is_a_clear_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["resume", "--video", "42", "--runs-dir", str(tmp_path)]) == 2
    assert "no video with id 42" in capsys.readouterr().err


def test_status_with_no_videos(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["status", "--runs-dir", str(tmp_path)]) == 0
    assert "no videos yet" in capsys.readouterr().out


@pytest.mark.usefixtures("ffmpeg")
def test_recheck_command_reports_each_take(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert (
        main(["run", "--series", "fact-of-day", "--runs-dir", str(tmp_path), "--mode", "fake"]) == 0
    )
    capsys.readouterr()

    code = main(["recheck", "--video", "1", "--runs-dir", str(tmp_path), "--stt", "fake"])

    out = capsys.readouterr().out
    assert code == 0
    assert "(needs 95%)" in out
    assert "voice.wav" in out and "100.0%" in out and "PASS" in out


def test_recheck_of_an_unknown_video_is_an_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["recheck", "--video", "42", "--runs-dir", str(tmp_path), "--stt", "fake"])

    assert code == 2
    assert "42" in capsys.readouterr().err


@pytest.mark.usefixtures("ffmpeg")
def test_layout_rerenders_an_old_video_and_draws_the_control_frame(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    runs = tmp_path / "runs"
    assert main(["run", "--series", "fact-of-day", "--runs-dir", str(runs)]) == 0
    video = runs / "1" / render.OUTPUT
    meta = read_meta(video)
    assert meta is not None
    # Rendered before the safe zone: an older render version in the cache key.
    (video.parent / f"{video.name}.meta.json").write_text('{"input_hash": "old"}', encoding="utf-8")
    capsys.readouterr()

    assert main(["layout", "--video", "1", "--runs-dir", str(runs)]) == 0
    out = capsys.readouterr().out
    assert "re-rendered with today's layout" in out
    frame = probe(runs / "1" / CONTROL_FRAME)
    assert (frame.width, frame.height) == (1080, 960)  # hook + first caption, half size

    assert main(["layout", "--video", "1", "--runs-dir", str(runs)]) == 0
    assert "up to date" in capsys.readouterr().out


def test_layout_of_an_unfinished_video_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with StateStore(tmp_path / DB_NAME) as store:
        store.create_video("fact-of-day", "t", ["script"])

    assert main(["layout", "--video", "1", "--runs-dir", str(tmp_path)]) == 2
    assert "finish the video first" in capsys.readouterr().err
