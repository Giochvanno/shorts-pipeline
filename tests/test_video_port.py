"""The video port's promises beyond the contract: waiting, refusals, chaos, money.

The point of the two halves (submit, poll): a clip is paid when its job starts, and a
crash, a timeout or a pause while it renders never starts (and pays for) another one.
"""

import json
import subprocess
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path

import pytest

from pipeline.adapters.chaos import ChaosConfig, ChaosVideo
from pipeline.adapters.errors import TransientAdapterError
from pipeline.adapters.images import ImageRequest
from pipeline.adapters.images.fake import FakeImages
from pipeline.adapters.video import ClipFailed, ClipJob, ClipRequest, ClipResult
from pipeline.adapters.video.fake import FPS, FakeVideo
from pipeline.config import BudgetConfig
from pipeline.costs import BudgetExceeded, Ledger, MeteredVideo
from pipeline.media import find_tool
from pipeline.state import StateStore

FRAME = FakeImages().generate(ImageRequest("a lighthouse at dusk", 7, 72, 128)).image
REQUEST = ClipRequest(FRAME, "image/png", "the beam sweeps slowly", duration_s=4, seed=3)


def _no(_seconds: float) -> None:
    return None


def _chaos(inner: FakeVideo, *, fail: float = 0.0, garbage: float = 0.0) -> ChaosVideo:
    return ChaosVideo(inner, ChaosConfig(fail_rate=fail, garbage_rate=garbage, seed=1), _no)


class PricedVideo(FakeVideo):
    """Charges like a real model: $0.10 a second, committed when the job starts."""

    def submit(self, request: ClipRequest) -> ClipJob:
        job = super().submit(request)
        return ClipJob(job.id, job.provider, job.model, job.duration_s, 0.10 * job.duration_s)


@pytest.fixture
def store(tmp_path: Path) -> Iterator[StateStore]:
    with StateStore(tmp_path / "pipeline.db") as s:
        yield s


# --- the fake ---------------------------------------------------------------------------


@pytest.mark.usefixtures("ffmpeg")
def test_a_job_waits_before_its_clip_is_ready() -> None:
    video = FakeVideo(polls_to_finish=2)
    job = video.submit(REQUEST)

    assert [video.poll(job), video.poll(job)] == [None, None]
    assert isinstance(video.poll(job), ClipResult)


@pytest.mark.usefixtures("ffmpeg")
def test_a_clip_is_made_once_however_often_it_is_polled() -> None:
    video = FakeVideo(polls_to_finish=0)
    job = video.submit(REQUEST)

    clips = {video.poll(job).video for _ in range(3)}  # type: ignore[union-attr]

    assert len(clips) == 1
    assert (len(video.submitted), video.renders) == (1, 1)


def test_a_refused_job_fails_after_its_wait() -> None:
    video = FakeVideo(polls_to_finish=1, refuse=lambda r: "content filter" if r.seed else None)
    job = video.submit(REQUEST)

    assert video.poll(job) is None
    with pytest.raises(ClipFailed, match="content filter"):
        video.poll(job)
    with pytest.raises(ClipFailed):  # and stays failed
        video.poll(job)


def test_a_job_of_another_model_is_a_mistake_not_a_failure() -> None:
    job = FakeVideo(model="other").submit(REQUEST)

    with pytest.raises(ValueError, match="other"):
        FakeVideo().poll(job)


def _frame_rgb(clip: Path, at_s: float) -> bytes:
    command = [
        find_tool("ffmpeg"), "-v", "error", "-ss", f"{at_s:.3f}", "-i", str(clip),
        "-frames:v", "1", "-vf", "scale=36:64", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]  # fmt: skip
    return subprocess.run(command, capture_output=True, check=True, timeout=30).stdout


@pytest.mark.usefixtures("ffmpeg")
def test_the_fake_clip_moves_and_starts_from_the_frame(tmp_path: Path) -> None:
    video = FakeVideo(polls_to_finish=0)
    result = video.poll(video.submit(REQUEST))
    assert result is not None
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(result.video)

    first, last = _frame_rgb(clip, 0), _frame_rgb(clip, REQUEST.duration_s - 2 / FPS)

    assert first != last  # a slow zoom, not a still
    assert len(first) == 36 * 64 * 3


@pytest.mark.usefixtures("ffmpeg")
def test_the_fake_takes_a_jpeg_frame(tmp_path: Path) -> None:
    png, jpeg = tmp_path / "frame.png", tmp_path / "frame.jpg"
    png.write_bytes(FRAME)
    subprocess.run(
        [find_tool("ffmpeg"), "-v", "error", "-i", str(png), str(jpeg)], check=True, timeout=30
    )
    video = FakeVideo(polls_to_finish=0)
    request = ClipRequest(jpeg.read_bytes(), "image/jpeg", "waves", duration_s=4, seed=None)

    result = video.poll(video.submit(request))

    assert result is not None and result.seed is None


# --- chaos ------------------------------------------------------------------------------


def test_a_failed_submit_costs_nothing() -> None:
    inner = FakeVideo()

    with pytest.raises(TransientAdapterError, match="outage"):
        _chaos(inner, fail=1.0).submit(REQUEST)

    assert inner.submitted == []


def test_a_lost_job_id_is_paid_and_counted() -> None:
    inner = FakeVideo()
    chaos = _chaos(inner, garbage=1.0)

    with pytest.raises(TransientAdapterError, match="id was lost"):
        chaos.submit(REQUEST)

    assert len(inner.submitted) == 1  # the provider started it
    assert chaos.orphans == 1


@pytest.mark.usefixtures("ffmpeg")
def test_a_failed_poll_leaves_the_job_alone() -> None:
    inner = FakeVideo(polls_to_finish=0)
    job = inner.submit(REQUEST)

    with pytest.raises(TransientAdapterError):
        _chaos(inner, fail=1.0).poll(job)

    assert inner.poll(job) is not None
    assert len(inner.submitted) == 1


@pytest.mark.usefixtures("ffmpeg")
def test_a_garbled_download_is_returned_for_the_caller_to_catch() -> None:
    inner = FakeVideo(polls_to_finish=0)
    job = inner.submit(REQUEST)
    good = inner.poll(job)
    assert good is not None

    bad = _chaos(inner, garbage=1.0).poll(job)

    assert bad is not None and len(bad.video) < len(good.video)
    assert bad.video[4:8] == good.video[4:8]  # looks like an mp4 at a glance: probe it


def test_chaos_passes_waiting_through_untouched() -> None:
    inner = FakeVideo(polls_to_finish=3)
    chaos = _chaos(inner, garbage=1.0)
    job = inner.submit(REQUEST)

    assert chaos.poll(job) is None  # nothing to garble yet
    assert chaos.durations == inner.durations


# --- money ------------------------------------------------------------------------------


def _scope(store: StateStore, budget: BudgetConfig | None = None) -> tuple[Ledger, int]:
    video_id = store.create_video("fact-of-day", "t", ["clips"])
    return Ledger(store, budget), video_id


@pytest.mark.usefixtures("ffmpeg")
def test_a_clip_is_recorded_once_when_its_job_starts(store: StateStore) -> None:
    ledger, video_id = _scope(store)
    metered = MeteredVideo(PricedVideo(polls_to_finish=2), ledger)

    with ledger.scope(video_id, "clips"):
        job = metered.submit(REQUEST)
        while metered.poll(job) is None:
            pass
        metered.poll(job)

    (row,) = store.costs(video_id)
    assert (row.unit, row.units, row.billing) == ("seconds", 4, "fake")  # counted like cash
    assert row.cost_usd == pytest.approx(0.40)


@pytest.mark.usefixtures("ffmpeg")
def test_a_crash_while_the_clip_renders_never_pays_twice(store: StateStore, tmp_path: Path) -> None:
    """The step saves the job before waiting. The next run polls it, never submits."""
    provider = PricedVideo(polls_to_finish=5)  # the provider's side outlives our process
    ledger, video_id = _scope(store)
    saved = tmp_path / "scene_00.job.json"

    with ledger.scope(video_id, "clips"):
        job = MeteredVideo(provider, ledger).submit(REQUEST)
        saved.write_text(json.dumps(asdict(job)), encoding="utf-8")
        assert provider.poll(job) is None
    # -- crash. A new run, a new wrapper, the job read back from disk:
    with ledger.scope(video_id, "clips"):
        again = MeteredVideo(provider, ledger)
        job = ClipJob(**json.loads(saved.read_text(encoding="utf-8")))
        result = None
        while result is None:
            result = again.poll(job)

    assert len(provider.submitted) == 1
    assert len(store.costs(video_id)) == 1
    assert result.duration_s == REQUEST.duration_s


def test_no_job_starts_over_the_limit(store: StateStore) -> None:
    budget = BudgetConfig(
        max_cash_per_video_usd=0.30,
        max_image_cash_per_video_usd=0.30,
        max_cash_monthly_usd=10,
        max_subscription_credit_monthly_usd=10,
        subscription_credit_warn_at=0.8,
    )
    ledger, video_id = _scope(store, budget)
    provider = PricedVideo()
    metered = MeteredVideo(provider, ledger)

    with ledger.scope(video_id, "clips"):
        metered.submit(REQUEST)  # $0.40: under the limit when it starts
        with pytest.raises(BudgetExceeded):
            metered.submit(REQUEST)

    assert len(provider.submitted) == 1
