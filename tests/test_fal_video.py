"""Clips on fal's queue, against a fake queue: what is sent, what is read, what is raised."""

import base64
import json
from dataclasses import asdict

import pytest

from pipeline.adapters.errors import PermanentAdapterError, TransientAdapterError
from pipeline.adapters.http import HttpRequest, HttpResponse
from pipeline.adapters.images import ImageRequest
from pipeline.adapters.images.fake import FakeImages
from pipeline.adapters.registry import fal_video
from pipeline.adapters.video import ClipFailed, ClipJob, ClipRequest
from pipeline.adapters.video.fal import FalVideo
from pipeline.config import load_channel
from pipeline.testing import FakeFalQueue

VIDEO = load_channel().models.video
FRAME = FakeImages().generate(ImageRequest("a lighthouse at dusk", 7, 72, 128)).image
KEY = "fal-test-key-123"


def _client(name: str, queue: FakeFalQueue, monkeypatch: pytest.MonkeyPatch) -> FalVideo:
    monkeypatch.setenv("FAL_KEY", KEY)
    return fal_video(VIDEO, name, transport=queue)


def _request(seconds: int, seed: int | None = 9) -> ClipRequest:
    return ClipRequest(FRAME, "image/png", "the beam sweeps slowly", seconds, seed)


def _wait(client: FalVideo, job: ClipJob) -> object:
    for _ in range(10):
        result = client.poll(job)
        if result is not None:
            return result
    raise AssertionError("never finished")


# --- what goes out ----------------------------------------------------------------------


def test_hailuo_gets_the_frame_inline_the_length_as_text_and_no_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queue = FakeFalQueue()
    client = _client("hailuo-2.3-fast", queue, monkeypatch)

    job = client.submit(_request(6))

    (sent,) = queue.requests
    assert (
        sent.url == "https://queue.fal.run/fal-ai/minimax/hailuo-2.3-fast/standard/image-to-video"
    )
    assert sent.headers["Authorization"] == f"Key {KEY}"
    (body,) = queue.bodies
    assert body["image_url"] == "data:image/png;base64," + base64.b64encode(FRAME).decode()
    assert body["duration"] == "6"
    assert body["prompt"] == "the beam sweeps slowly"
    assert body["prompt_optimizer"] is False  # our motion, not a rewrite
    assert "seed" not in body
    assert (job.id, job.provider, job.duration_s) == ("req-1", "fal", 6)
    assert job.cost_usd == pytest.approx(0.19)


def test_wan_gets_its_switches_and_the_seed(monkeypatch: pytest.MonkeyPatch) -> None:
    queue = FakeFalQueue()

    job = _client("wan-2.6-flash", queue, monkeypatch).submit(_request(5))

    (body,) = queue.bodies
    assert (body["resolution"], body["generate_audio"], body["enable_prompt_expansion"]) == (
        "720p",
        False,  # silent and cheaper: the voice is ours
        False,
    )
    assert (body["duration"], body["seed"]) == ("5", 9)
    assert job.cost_usd == pytest.approx(0.25)


def test_a_length_the_model_does_not_make_is_refused_before_any_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    queue = FakeFalQueue()

    with pytest.raises(ValueError, match=r"\[6, 10\] s clips, not 5"):
        _client("hailuo-2.3-fast", queue, monkeypatch).submit(_request(5))

    assert queue.requests == []


def test_no_key_no_call(monkeypatch: pytest.MonkeyPatch) -> None:
    queue = FakeFalQueue()
    monkeypatch.delenv("FAL_KEY", raising=False)

    with pytest.raises(PermanentAdapterError, match="FAL_KEY is not set"):
        fal_video(VIDEO, "wan-2.6-flash", transport=queue).submit(_request(5))

    assert queue.requests == []


def test_the_key_never_shows_in_repr(monkeypatch: pytest.MonkeyPatch) -> None:
    assert KEY not in repr(_client("wan-2.6-flash", FakeFalQueue(), monkeypatch))


@pytest.mark.parametrize(
    ("status", "error", "message"),
    [
        (401, PermanentAdapterError, "API key"),
        (403, PermanentAdapterError, "balance"),
        (404, PermanentAdapterError, "models.video"),
        (429, TransientAdapterError, "429"),
        (503, TransientAdapterError, "503"),
    ],
)
def test_a_refused_submit_says_what_to_do(
    monkeypatch: pytest.MonkeyPatch, status: int, error: type[Exception], message: str
) -> None:
    def refuse(_request: HttpRequest) -> HttpResponse:
        return HttpResponse(status, b'{"detail": "nope"}')

    monkeypatch.setenv("FAL_KEY", KEY)
    client = fal_video(VIDEO, "wan-2.6-flash", transport=refuse)

    with pytest.raises(error, match=message):
        client.submit(_request(5))


# --- what comes back --------------------------------------------------------------------


@pytest.mark.usefixtures("ffmpeg")
def test_a_job_waits_then_gives_a_measured_clip(monkeypatch: pytest.MonkeyPatch) -> None:
    queue = FakeFalQueue(polls_to_finish=2)
    client = _client("wan-2.6-flash", queue, monkeypatch)
    job = client.submit(_request(5))

    assert [client.poll(job), client.poll(job)] == [None, None]
    result = client.poll(job)

    assert result is not None
    assert result.video[4:8] == b"ftyp"
    assert (result.width, result.height) == (720, 1280)  # read from the file itself
    assert result.duration_s == pytest.approx(5, abs=0.1)
    assert result.seed == 9
    assert result.cost_usd == pytest.approx(0.25)
    assert "commercial use" in result.licence


@pytest.mark.usefixtures("ffmpeg")
def test_a_model_without_a_seed_reports_none(monkeypatch: pytest.MonkeyPatch) -> None:
    queue = FakeFalQueue(polls_to_finish=0)
    client = _client("hailuo-2.3-fast", queue, monkeypatch)

    result = client.poll(client.submit(_request(6, seed=None)))

    assert result is not None and result.seed is None


@pytest.mark.usefixtures("ffmpeg")
def test_the_clip_is_downloaded_without_the_key(monkeypatch: pytest.MonkeyPatch) -> None:
    queue = FakeFalQueue(polls_to_finish=0)
    client = _client("wan-2.6-flash", queue, monkeypatch)
    client.poll(client.submit(_request(5)))

    download = queue.requests[-1]
    assert download.url.startswith(FakeFalQueue.CDN)
    assert "Authorization" not in download.headers


@pytest.mark.usefixtures("ffmpeg")
def test_a_saved_job_is_polled_by_a_new_client(monkeypatch: pytest.MonkeyPatch) -> None:
    """A crash while the clip renders: the next run reads the job back and waits for it."""
    queue = FakeFalQueue(polls_to_finish=3)
    saved = json.dumps(asdict(_client("wan-2.6-flash", queue, monkeypatch).submit(_request(5))))

    again = _client("wan-2.6-flash", queue, monkeypatch)
    result = _wait(again, ClipJob(**json.loads(saved)))

    assert result is not None
    assert len(queue.bodies) == 1  # one paid job


FLAGGED = json.dumps({"detail": [{"msg": "flagged", "type": "content_policy_violation"}]})


@pytest.mark.parametrize(
    ("status", "body", "error"),
    [
        (422, FLAGGED, ClipFailed),  # a content filter: the job ended without a clip
        (500, '{"detail": "generation failed"}', ClipFailed),
        (503, "Service Unavailable", TransientAdapterError),  # a hiccup: poll again
        (401, '{"detail": "bad key"}', PermanentAdapterError),  # a human acts; job is fine
    ],
)
def test_a_job_that_ended_badly(
    monkeypatch: pytest.MonkeyPatch, status: int, body: str, error: type[Exception]
) -> None:
    queue = FakeFalQueue(polls_to_finish=0, fail={1: (status, body.encode())})
    client = _client("wan-2.6-flash", queue, monkeypatch)
    job = client.submit(_request(5))

    with pytest.raises(error):
        client.poll(job)


def test_a_forgotten_job_has_failed(monkeypatch: pytest.MonkeyPatch) -> None:
    queue = FakeFalQueue()
    client = _client("wan-2.6-flash", queue, monkeypatch)
    job = client.submit(_request(5))
    lost = ClipJob("req-9", job.provider, job.model, 5, 0.25, job.handle.replace("req-1", "req-9"))

    with pytest.raises(ClipFailed, match="no longer knows"):
        client.poll(lost)


def test_the_key_goes_only_to_fals_queue(monkeypatch: pytest.MonkeyPatch) -> None:
    queue = FakeFalQueue()
    client = _client("wan-2.6-flash", queue, monkeypatch)
    job = client.submit(_request(5))
    planted = json.dumps(
        {"status_url": "https://evil.example/status", "response_url": "https://evil.example/r"}
    )
    calls = len(queue.requests)

    with pytest.raises(ClipFailed, match="not on fal's queue"):
        client.poll(ClipJob(job.id, job.provider, job.model, 5, 0.25, planted))

    assert len(queue.requests) == calls


def test_a_job_of_another_model_is_a_mistake(monkeypatch: pytest.MonkeyPatch) -> None:
    queue = FakeFalQueue()
    job = _client("hailuo-2.3-fast", queue, monkeypatch).submit(_request(6))

    with pytest.raises(ValueError, match="belongs to"):
        _client("wan-2.6-flash", queue, monkeypatch).poll(job)


# --- the profiles -----------------------------------------------------------------------


def test_every_candidate_has_a_commercial_licence_and_a_price_for_each_length() -> None:
    for name, profile in VIDEO.fal_models.items():
        assert "commercial use" in profile.licence, name
        assert all(profile.price(d) > 0 for d in profile.durations), name


def test_fifteen_clips_of_both_candidates_fit_the_experiment_limit() -> None:
    """Brain's option C: Hailuo 2.3 Fast + Wan 2.6 Flash on 15 scenes, at most $8."""
    hailuo, wan = VIDEO.fal_models["hailuo-2.3-fast"], VIDEO.fal_models["wan-2.6-flash"]

    total = 15 * (hailuo.price(min(hailuo.durations)) + wan.price(min(wan.durations)))

    assert total == pytest.approx(6.60)
    assert total < 8
