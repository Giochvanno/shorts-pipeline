"""The video-model experiment on fakes: plan, money, waiting, reviews and the report.

A finished fake video gives the scenes; two fake models stand in for Hailuo and Wan: one
takes a seed, one does not. The clips are real mp4s (a zoom into the frame), the
parallax is the real one on a gradient depth, the review is a fake that answers per clip.
"""

import io
import json
import sqlite3
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path

import pytest

from pipeline import compare_clips
from pipeline.adapters.llm import LlmRequest
from pipeline.adapters.llm.fake import FakeLlm
from pipeline.adapters.video import ClipRequest, VideoClient
from pipeline.adapters.video.fake import FakeVideo
from pipeline.adapters.vision import ClipCheckRequest, ClipVerdict
from pipeline.adapters.vision.fake import FakeClipReviewer, clean_clip
from pipeline.cli import main as pipeline_main
from pipeline.config import ChannelConfig, FalVideoModel, VideoModels, load_channel
from pipeline.parallax import DepthEstimator, GradientDepth

PROFILES = {
    "seeded": FalVideoModel(
        label="Seeded", model="fake/seeded", durations=[2], usd_per_second=0.05, licence="fake"
    ),
    "seedless": FalVideoModel(
        label="Seedless",
        model="fake/seedless",
        durations=[2, 4],
        usd_per_clip={2: 0.12, 4: 0.20},
        takes_seed=False,
        licence="fake",
    ),
}
MODELS = ("seeded", "seedless")


def _channel(max_cash_monthly: float = 20.0) -> ChannelConfig:
    channel = load_channel()
    video = VideoModels(timeout_s=10, fal_models=PROFILES)
    budget = channel.budget.model_copy(update={"max_cash_monthly_usd": max_cash_monthly})
    return channel.model_copy(
        update={"models": channel.models.model_copy(update={"video": video}), "budget": budget}
    )


def _motions(request: LlmRequest) -> str:
    count = int(request.tags["count"])
    return json.dumps({"motions": [f"leaves sway, slow push-in {n}" for n in range(count)]})


@pytest.fixture(scope="module")
def finished(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One finished fake video: its script, frames and database."""
    runs = tmp_path_factory.mktemp("runs")
    assert pipeline_main(["run", "--series", "fact-of-day", "--runs-dir", str(runs)]) == 0
    return runs


@pytest.fixture
def runs(finished: Path, tmp_path: Path) -> Iterator[Path]:
    """A fresh copy per test: experiments write next to the videos."""
    import shutil

    copy = tmp_path / "runs"
    shutil.copytree(finished, copy, ignore=shutil.ignore_patterns("compare-clips"))
    yield copy


class Lab:
    """Everything the tool talks to, kept across runs like a provider's side is."""

    def __init__(self, *, refuse_scene: int | None = None, polls: int = 1) -> None:
        def refuse(request: ClipRequest) -> str | None:
            wanted = refuse_scene is not None and f"push-in {refuse_scene} " in request.prompt
            return "content filter" if wanted else None

        self.clients = {
            name: FakeVideo(
                model=PROFILES[name].model,
                durations=tuple(PROFILES[name].durations),
                usd_per_second=0.05 if name == "seeded" else 0.06,
                polls_to_finish=polls,
                refuse=refuse if name == "seedless" else None,
            )
            for name in MODELS
        }
        self.llm = FakeLlm(responders={"motion": _motions})
        self.reviewer = FakeClipReviewer()
        self.sleeps: list[float] = []

    def factory(self, name: str) -> VideoClient:
        return self.clients[name]

    def run(
        self,
        runs: Path,
        *,
        pay: bool = True,
        max_usd: float = 8.0,
        wait_s: float = 600,
        channel: ChannelConfig | None = None,
        depth: Callable[[], DepthEstimator] = GradientDepth,
    ) -> tuple[int, str]:
        out = io.StringIO()
        code = compare_clips.compare(
            out,
            channel=channel or _channel(),
            runs_dir=runs,
            video_ids=[1],
            models=MODELS,
            max_usd=max_usd,
            pay=pay,
            client_factory=self.factory,
            llm=self.llm,
            reviewer=self.reviewer,
            depth=depth,
            wait_s=wait_s,
            sleep=self.sleeps.append,
            parallax_s=1.0,
        )
        return code, out.getvalue()


def _out(runs: Path) -> Path:
    return runs / compare_clips.OUT_DIR


def _scenes(runs: Path) -> int:
    return len(json.loads((runs / "1" / "script.json").read_text(encoding="utf-8"))["scenes"])


# --- the plan ---------------------------------------------------------------------------


def test_the_plan_prices_every_scene_and_the_seed_check_and_starts_nothing(runs: Path) -> None:
    lab = Lab()

    code, text = lab.run(runs, pay=False)

    scenes = _scenes(runs)
    clips = scenes + 1  # every scene, plus one scene again for the seed check
    expected = clips * (0.05 * 2 + 0.12)
    assert code == 0
    assert f"new ${expected:.3f}" in text
    assert "nothing started: add --pay" in text
    assert all(client.submitted == [] for client in lab.clients.values())
    motions = json.loads((_out(runs) / "motion.json").read_text(encoding="utf-8"))
    assert len(motions) == scenes and motions["v1_s01"].startswith("leaves sway")


def test_a_plan_over_the_limit_is_refused(runs: Path) -> None:
    code, text = Lab().run(runs, max_usd=0.50)

    assert code == 2
    assert "costs more than --max-usd" in text


def test_motion_edited_by_hand_is_kept(runs: Path) -> None:
    lab = Lab()
    lab.run(runs, pay=False)
    path = _out(runs) / "motion.json"
    motions = json.loads(path.read_text(encoding="utf-8"))
    motions["v1_s02"] = "the map unrolls slowly; the camera tilts down"
    path.write_text(json.dumps(motions), encoding="utf-8")

    lab.run(runs, pay=False)

    assert json.loads(path.read_text(encoding="utf-8"))["v1_s02"].startswith("the map unrolls")
    assert len(lab.llm.calls) == 1  # one call for the video, then from disk


def test_the_video_model_gets_the_motion_first_then_the_picture() -> None:
    scene = compare_clips.Scene(
        1,
        0,
        Path("f.png"),
        "a red fox on snow.",
        "a red fox",
        7,
        "The fox turns its head; slow push-in.",
    )

    prompt = compare_clips.clip_prompt(scene)

    assert prompt.startswith("The fox turns its head; slow push-in.")
    assert "The picture: a red fox on snow." in prompt
    assert " no " not in f" {prompt.lower()} "  # what is absent invites it


# --- a paid run -------------------------------------------------------------------------


@pytest.mark.usefixtures("ffmpeg")
def test_a_paid_run_makes_every_clip_reviews_it_and_reports(runs: Path) -> None:
    lab = Lab()

    code, text = lab.run(runs)

    scenes = _scenes(runs)
    out = _out(runs)
    assert code == 0
    for name in MODELS:
        assert len(lab.clients[name].submitted) == scenes + 1
        assert len(list((out / "clips" / name).glob("*.mp4"))) == scenes + 1
        assert len(list((out / "jobs" / name).glob("*.json"))) == scenes + 1  # saved first
    assert len(list((out / "clips" / "parallax").glob("*.mp4"))) == scenes
    assert len(lab.reviewer.calls) == 2 * (scenes + 1)  # every AI clip, not the parallax
    first = lab.reviewer.calls[0]
    assert len(first.frames) == 3 and first.frames_type == "image/jpeg"
    assert first.motion.startswith("leaves sway")
    assert (out / "grid.png").exists() and (out / "view" / "v1.mp4").exists()
    report = (out / "report.md").read_text(encoding="utf-8")
    assert "| Seeded | $0.100 |" in report
    assert "Seeded (takes a seed), v1_s01: the same clip" in report
    with sqlite3.connect(runs / "pipeline.db") as db:
        (rows,) = db.execute("SELECT COUNT(*) FROM costs WHERE step = 'compare_clips'").fetchone()
    assert rows == 2 * (scenes + 1)  # one ledger row per started job, none per poll
    assert "started in total" in text


@pytest.mark.usefixtures("ffmpeg")
def test_clips_still_rendering_are_picked_up_by_the_next_run(runs: Path) -> None:
    lab = Lab(polls=3)

    code, text = lab.run(runs, wait_s=0)

    assert code == 0 and "still rendering" in text
    assert not list((_out(runs) / "clips" / "seeded").glob("*.mp4"))

    lab.run(runs)

    assert len(lab.clients["seeded"].submitted) == _scenes(runs) + 1  # polled, not restarted
    assert len(list((_out(runs) / "clips" / "seeded").glob("*.mp4"))) == _scenes(runs) + 1


@pytest.mark.usefixtures("ffmpeg")
def test_failures_and_turned_down_clips_count_as_defects(runs: Path) -> None:
    lab = Lab(refuse_scene=0)  # the seedless model's filter refuses scene 1 (and its repeat)

    def picky(request: ClipCheckRequest) -> ClipVerdict:
        verdict = clean_clip(request)
        if "push-in 1" in request.motion:  # scene 2
            return replace(verdict, morphing=True, morphing_seen="the jars melt")
        return verdict

    lab.reviewer = FakeClipReviewer(picky)

    lab.run(runs)

    report = (_out(runs) / "report.md").read_text(encoding="utf-8")
    seedless = next(line for line in report.splitlines() if line.startswith("| Seedless |"))
    cells = [c.strip() for c in seedless.strip("|").split("|")]
    scenes = _scenes(runs)
    assert cells[3] == "1"  # failed: scene 1 (the repeat is not counted)
    assert cells[4] == f"1 of {scenes - 1}"  # turned down: scene 2, of those reviewed
    assert cells[5] == f"{2 / scenes:.0%}"
    assert "- Seedless: morphing 1" in report
    assert "morphing: the jars melt" in report


@pytest.mark.usefixtures("ffmpeg")
def test_a_second_run_pays_nothing_and_keeps_the_scores(runs: Path) -> None:
    lab = Lab()
    lab.run(runs)
    started = {name: len(c.submitted) for name, c in lab.clients.items()}
    committed = compare_clips.committed_usd(_out(runs))
    path = _out(runs) / "report.md"
    text = path.read_text(encoding="utf-8")
    row = "| v1_s01 | Seeded | ok |"
    assert row in text
    path.write_text(text.replace(row + " ", row + " partly ", 1), encoding="utf-8")

    code, out = lab.run(runs)

    assert code == 0 and "new $0.000" in out
    assert {name: len(c.submitted) for name, c in lab.clients.items()} == started
    assert compare_clips.committed_usd(_out(runs)) == committed
    assert "| v1_s01 | Seeded | ok | partly |" in path.read_text(encoding="utf-8")


def test_no_job_starts_past_the_months_budget(runs: Path) -> None:
    lab = Lab()

    code, text = lab.run(runs, channel=_channel(max_cash_monthly=0.30), wait_s=0)

    assert code == 0
    assert "stopped starting jobs" in text
    started = sum(len(c.submitted) for c in lab.clients.values())
    assert 0 < started < 2 * (_scenes(runs) + 1)


# --- the arithmetic ---------------------------------------------------------------------


def test_the_price_per_video_counts_second_tries_and_scenes_left_as_parallax() -> None:
    st = compare_clips.ModelStats(
        label="m", price=0.20, clips=10, failed=1, rejected=1, reviewed=9, seconds=60.0,
        reasons=Counter({"morphing": 1}),
    )  # fmt: skip

    paid, parallax_left = st.per_video(4)

    assert st.defect_rate == pytest.approx(0.2)  # 2 of 10
    assert paid == pytest.approx(4 * 0.20 * 1.2)  # a second try for the 20 % that fail
    assert parallax_left == pytest.approx(4 * 0.04)  # 4 % fail twice


def test_motion_answers_that_are_not_the_right_count_are_refused() -> None:
    with pytest.raises(ValueError, match="not 3 sentences"):
        compare_clips.parse_motions('{"motions": ["a", "b"]}', 3)
    assert compare_clips.parse_motions('Sure! {"motions": ["a ", "b"]}', 2) == ["a", "b"]


def test_frames_can_come_from_a_compare_run() -> None:
    assert compare_clips.parse_frames(["10=compare-style3/google__nano-banana-2.1/"]) == {
        10: "compare-style3/google__nano-banana-2.1"
    }
    for bad in ("10", "x=folder", "10=../11/frames"):
        assert isinstance(compare_clips.parse_frames([bad]), str)


def test_frames_from_a_folder_without_every_scene_are_refused(runs: Path) -> None:
    (runs / "1" / "other").mkdir()

    loaded = compare_clips.load_scenes(runs, [1], {1: "other"})

    assert isinstance(loaded, str) and "scene_00.png" in loaded


def test_paying_needs_the_fal_key(
    runs: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)  # no .env here: tests never read the real one
    monkeypatch.delenv("FAL_KEY", raising=False)
    out = io.StringIO()

    code = compare_clips.main(["--videos", "1", "--pay", "--runs-dir", str(runs)], report=out)

    assert code == 2 and "FAL_KEY is not set" in out.getvalue()


@pytest.mark.usefixtures("ffmpeg")
def test_a_broken_parallax_never_keeps_the_paid_clips_away(runs: Path) -> None:
    def no_model() -> DepthEstimator:
        raise OSError("HTTP Error 404: Not Found")

    lab = Lab()

    code, text = lab.run(runs, depth=no_model)

    assert code == 0
    assert "parallax skipped this run: OSError: HTTP Error 404" in text
    assert len(list((_out(runs) / "clips" / "seeded").glob("*.mp4"))) == _scenes(runs) + 1
    assert len(lab.reviewer.calls) == 2 * (_scenes(runs) + 1)


def test_the_camera_is_asked_to_stay_inside_the_frame() -> None:
    request = compare_clips.motion_request(1, ["a"], ["b"])

    assert "pull-back" not in request.prompt
    assert "never pulls back or turns to reveal what is outside it" in request.prompt
