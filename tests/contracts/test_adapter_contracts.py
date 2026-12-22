"""Contract tests: every implementation of a port must pass the same checks.

Today only the fakes are listed. Real adapters join these lists when they land
(marked to run only with API keys), so fake and real can never drift apart.
"""

import base64
import io
import itertools
import json
import subprocess
import wave
from collections.abc import Callable, Iterable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from pipeline.adapters.chaos import ChaosConfig, ChaosVideo
from pipeline.adapters.http import HttpRequest, HttpResponse
from pipeline.adapters.images import ImageClient, ImageRequest
from pipeline.adapters.images.fake import FakeImages, gradient_png
from pipeline.adapters.images.fal import FalImages
from pipeline.adapters.llm import LlmClient, LlmRequest
from pipeline.adapters.llm.claude_cli import ClaudeCliLlm
from pipeline.adapters.llm.fake import FakeLlm
from pipeline.adapters.stt import Transcriber
from pipeline.adapters.stt.fake import FakeTranscriber
from pipeline.adapters.stt.whisper import WhisperTranscriber
from pipeline.adapters.tts import TtsClient, TtsRequest
from pipeline.adapters.tts.elevenlabs import ElevenLabsTts
from pipeline.adapters.tts.fake import FakeTts
from pipeline.adapters.video import ClipFailed, ClipJob, ClipRequest, VideoClient
from pipeline.adapters.video.fake import FakeVideo
from pipeline.adapters.video.fal import FalVideo
from pipeline.adapters.vision import FrameCheckRequest, FrameReviewer, media_type_of
from pipeline.adapters.vision.claude_cli import ClaudeCliReviewer
from pipeline.adapters.vision.fake import FakeReviewer
from pipeline.config import load_channel
from pipeline.media import probe
from pipeline.testing import FakeFalQueue


def ClaudeCliOnFakeProcess() -> LlmClient:
    """The real adapter with subprocess replaced: CI has no CLI and no login."""
    answer = {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "result": '{"ok": true}',
        "total_cost_usd": 0.001,
        "usage": {"input_tokens": 20, "output_tokens": 5},
    }

    def run(args: list[str], **_kwargs: object) -> "subprocess.CompletedProcess[bytes]":
        return subprocess.CompletedProcess(args, 0, json.dumps(answer).encode(), b"")

    return ClaudeCliLlm("model-from-config", run=run, which=lambda _name: "claude")


def ElevenLabsOnFakeHttp() -> TtsClient:
    """The real adapter with the network replaced: CI has no key and must not pay."""

    def transport(_request: HttpRequest) -> HttpResponse:
        answer = {"audio_base64": base64.b64encode(b"ID3audio").decode(), "alignment": None}
        return HttpResponse(200, json.dumps(answer).encode(), {"character-cost": "43"})

    return ElevenLabsTts(
        "model-from-config",
        api_key="test-key",
        usd_per_credit=0.0002,
        transport=transport,
        measure=lambda _audio: 2.5,
    )


LLM_IMPLEMENTATIONS: list[Callable[[], LlmClient]] = [FakeLlm, ClaudeCliOnFakeProcess]
TTS_IMPLEMENTATIONS: list[Callable[[], TtsClient]] = [FakeTts, ElevenLabsOnFakeHttp]

TTS_REQUEST = TtsRequest(
    text="Octopuses have three hearts and blue blood.",
    voice_id="test-voice",
    stability=0.5,
    similarity_boost=0.75,
    speed=1.0,
)


@pytest.fixture(params=LLM_IMPLEMENTATIONS, ids=lambda f: f.__name__)
def llm(request: pytest.FixtureRequest) -> LlmClient:
    factory: Callable[[], LlmClient] = request.param
    return factory()


@pytest.fixture(params=TTS_IMPLEMENTATIONS, ids=lambda f: f.__name__)
def tts(request: pytest.FixtureRequest) -> TtsClient:
    factory: Callable[[], TtsClient] = request.param
    return factory()


def test_llm_returns_text_usage_and_cost(llm: LlmClient) -> None:
    response = llm.complete(
        LlmRequest(task="script", system="Answer with JSON.", prompt="Topic: octopus")
    )

    assert response.text.strip()
    assert response.provider == llm.provider
    assert response.model == llm.model
    assert response.input_tokens > 0
    assert response.output_tokens > 0
    assert response.cost_usd >= 0


def test_tts_returns_playable_audio(tts: TtsClient) -> None:
    result = tts.synthesize(TTS_REQUEST)

    assert result.audio
    assert result.format in {"mp3", "wav"}
    assert result.duration_s > 0
    assert result.characters == len(TTS_REQUEST.text)
    assert result.cost_usd >= 0
    if result.format == "wav":
        with wave.open(io.BytesIO(result.audio)) as wav:
            assert wav.getnframes() / wav.getframerate() == pytest.approx(result.duration_s)


def test_tts_rejects_empty_text(tts: TtsClient) -> None:
    empty = TtsRequest(text="  ", voice_id="v", stability=0.5, similarity_boost=0.5, speed=1.0)

    with pytest.raises(ValueError, match="empty"):
        tts.synthesize(empty)


# --- images ---------------------------------------------------------------------


def FalOnFakeHttp() -> ImageClient:
    """The real fal adapter with the network replaced: CI has no key and must not pay."""
    png = gradient_png(64, 112, (46, 64, 87), (232, 216, 176))

    def transport(request: HttpRequest) -> HttpResponse:
        body = json.loads(request.body or b"")
        image = {"url": "data:image/png;base64," + base64.b64encode(png).decode()}
        return HttpResponse(200, json.dumps({"images": [image], "seed": body["seed"]}).encode())

    return FalImages(
        "acme/flux-test",
        api_key="test-key",
        usd_per_megapixel=0.025,
        licence="test licence",
        transport=transport,
    )


IMAGE_IMPLEMENTATIONS: list[Callable[[], ImageClient]] = [FakeImages, FalOnFakeHttp]

IMAGE_REQUEST = ImageRequest(prompt="a lighthouse at dusk", seed=7, width=64, height=112)

_SIGNATURES = {"png": b"\x89PNG", "jpg": b"\xff\xd8\xff", "webp": b"RIFF"}


@pytest.fixture(params=IMAGE_IMPLEMENTATIONS, ids=lambda f: f.__name__)
def images(request: pytest.FixtureRequest) -> ImageClient:
    factory: Callable[[], ImageClient] = request.param
    return factory()


def test_images_return_a_real_image_with_seed_and_licence(images: ImageClient) -> None:
    result = images.generate(IMAGE_REQUEST)

    assert result.image.startswith(_SIGNATURES[result.format])
    assert result.seed == IMAGE_REQUEST.seed
    assert result.width > 0
    assert result.height > 0
    assert result.licence.strip()
    assert result.cost_usd >= 0


# --- speech-to-text ---------------------------------------------------------------


def WhisperOnFakeModel() -> Transcriber:
    """The real adapter with the model replaced: CI has no faster-whisper and no network."""

    class Model:
        def transcribe(self, audio: Any, **_kwargs: Any) -> tuple[Iterable[Any], Any]:
            words = [
                SimpleNamespace(word=f" {w}", start=i * 0.4, end=i * 0.4 + 0.3, probability=0.9)
                for i, w in enumerate(["octopuses", "have", "three", "hearts"])
            ]
            return iter([SimpleNamespace(words=words)]), SimpleNamespace(duration=1.6)

    return WhisperTranscriber("small.en", load=lambda _name: Model(), decode=lambda _p: "samples")


TRANSCRIBER_IMPLEMENTATIONS: list[Callable[[], Transcriber]] = [FakeTranscriber, WhisperOnFakeModel]


@pytest.fixture(params=TRANSCRIBER_IMPLEMENTATIONS, ids=lambda f: f.__name__)
def stt(request: pytest.FixtureRequest) -> Transcriber:
    factory: Callable[[], Transcriber] = request.param
    return factory()


def test_transcriber_returns_ordered_words_inside_the_audio(
    stt: Transcriber, tmp_path: Path
) -> None:
    audio = tmp_path / "voice.wav"
    audio.write_bytes(FakeTts().synthesize(TTS_REQUEST).audio)

    transcript = stt.transcribe(audio, language="en", hint=TTS_REQUEST.text)

    assert transcript.words
    assert all(w.word.strip() == w.word and w.word for w in transcript.words)
    assert all(0 <= w.start <= w.end <= transcript.duration_s + 0.25 for w in transcript.words)
    assert all(a.start <= b.start for a, b in itertools.pairwise(transcript.words))
    assert transcript.provider == stt.provider
    assert transcript.model == stt.model
    assert transcript.cost_usd >= 0
    assert 0 <= transcript.no_speech_prob <= 1


def test_transcriber_accepts_expected_words_for_a_clip(stt: Transcriber, tmp_path: Path) -> None:
    audio = tmp_path / "voice.wav"
    audio.write_bytes(FakeTts().synthesize(TTS_REQUEST).audio)

    transcript = stt.transcribe(audio, language="en", expect=TTS_REQUEST.text)

    assert 0 <= transcript.no_speech_prob <= 1


# --- frame review -----------------------------------------------------------------


def ClaudeCliReviewerOnFakeProcess() -> FrameReviewer:
    """The real reviewer with subprocess replaced: CI has no CLI and no login."""
    answer = {
        "subject_seen": "a lighthouse on a cliff",
        "right_subject": True,
        "extra_seen": "",
        "extra_object": False,
        "text_seen": "",
        "has_text": False,
        "subject_position": "upper",
        "style_matches": True,
        "unwanted_seen": "",
        "unwanted": False,
    }
    events = [
        {"type": "system", "subtype": "init", "tools": ["StructuredOutput"]},
        {
            "type": "result",
            "subtype": "success",
            "structured_output": answer,
            "total_cost_usd": 0.02,
        },
    ]
    stdout = "\n".join(json.dumps(e) for e in events).encode() + b"\n"

    def run(args: list[str], **_kwargs: object) -> "subprocess.CompletedProcess[bytes]":
        return subprocess.CompletedProcess(args, 0, stdout, b"")

    return ClaudeCliReviewer("model-from-config", run=run, which=lambda _name: "claude")


REVIEWER_IMPLEMENTATIONS: list[Callable[[], FrameReviewer]] = [
    FakeReviewer,
    ClaudeCliReviewerOnFakeProcess,
]


@pytest.fixture(params=REVIEWER_IMPLEMENTATIONS, ids=lambda f: f.__name__)
def reviewer(request: pytest.FixtureRequest) -> FrameReviewer:
    factory: Callable[[], FrameReviewer] = request.param
    return factory()


def test_reviewer_answers_every_field_the_visuals_step_reads(reviewer: FrameReviewer) -> None:
    frame = FakeImages().generate(IMAGE_REQUEST).image
    request = FrameCheckRequest(
        image=frame,
        media_type=media_type_of(frame),
        scene="a lighthouse on a cliff. Light: dusk",
        style="clean digital painting",
    )

    verdict = reviewer.review(request)

    assert verdict.accepted == (verdict.problems() == [])
    assert verdict.accepted  # both answer "clean" for a clean frame
    assert verdict.subject_position in {"upper", "middle", "lower", "none"}
    assert verdict.provider == reviewer.provider
    assert verdict.model == reviewer.model
    assert verdict.cost_usd >= 0


# --- video ------------------------------------------------------------------------


def ChaosVideoAtRest() -> VideoClient:
    """The chaos wrapper with every rate at zero must be invisible."""
    return ChaosVideo(FakeVideo(), ChaosConfig(fail_rate=0, garbage_rate=0), lambda _s: None)


def FalVideoOnFakeQueue() -> VideoClient:
    """The real adapter with fal's queue replaced: CI has no key and pays nothing."""
    profile = load_channel().models.video.fal_models["wan-2.6-flash"]
    return FalVideo(profile, api_key="test-key", transport=FakeFalQueue(polls_to_finish=1))


VIDEO_IMPLEMENTATIONS: list[Callable[[], VideoClient]] = [
    FakeVideo,
    ChaosVideoAtRest,
    FalVideoOnFakeQueue,
]


@pytest.fixture(params=VIDEO_IMPLEMENTATIONS, ids=lambda f: f.__name__)
def video(request: pytest.FixtureRequest) -> VideoClient:
    factory: Callable[[], VideoClient] = request.param
    return factory()


def _clip_request(video: VideoClient, seed: int | None = 11) -> ClipRequest:
    frame = FakeImages().generate(IMAGE_REQUEST).image
    return ClipRequest(
        image=frame,
        media_type="image/png",
        prompt="the lighthouse beam sweeps slowly, waves roll in",
        duration_s=min(video.durations),
        seed=seed,
    )


def _wait(video: VideoClient, job: ClipJob, polls: int = 20) -> Any:
    for _ in range(polls):
        result = video.poll(job)
        if result is not None:
            return result
    raise AssertionError(f"job {job.id} not done after {polls} polls")


def test_video_offers_clip_lengths(video: VideoClient) -> None:
    assert video.durations
    assert all(d > 0 for d in video.durations)
    assert list(video.durations) == sorted(set(video.durations))


def test_submit_returns_a_job_with_its_cost_at_once(video: VideoClient) -> None:
    request = _clip_request(video)

    job = video.submit(request)

    assert job.id
    assert (job.provider, job.model) == (video.provider, video.model)
    assert job.duration_s == request.duration_s
    assert job.cost_usd >= 0


@pytest.mark.usefixtures("ffmpeg")
def test_a_finished_job_is_a_playable_clip_of_the_asked_length(
    video: VideoClient, tmp_path: Path
) -> None:
    request = _clip_request(video)

    result = _wait(video, video.submit(request))

    assert result.format == "mp4" and result.video[4:8] == b"ftyp"
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(result.video)
    info = probe(clip)
    assert (info.width, info.height) == (result.width, result.height)
    assert result.height > result.width  # vertical, for Shorts
    assert info.duration_s == pytest.approx(request.duration_s, abs=0.5)
    assert result.duration_s == pytest.approx(info.duration_s, abs=0.5)
    assert (result.provider, result.model) == (video.provider, video.model)
    assert result.seed in (request.seed, None)  # None: the model takes no seed
    assert result.cost_usd >= 0
    assert result.licence


@pytest.mark.usefixtures("ffmpeg")
def test_a_finished_job_gives_the_same_clip_again(video: VideoClient) -> None:
    """A crash between download and save must not cost a new job."""
    job = video.submit(_clip_request(video))
    first = _wait(video, job)

    assert video.poll(job) == first


def test_a_length_the_model_does_not_make_is_refused(video: VideoClient) -> None:
    request = _clip_request(video)
    odd = max(video.durations) + 1

    with pytest.raises(ValueError, match=str(odd)):
        video.submit(ClipRequest(request.image, request.media_type, request.prompt, odd, 1))


def test_an_unknown_job_has_failed(video: VideoClient) -> None:
    lost = ClipJob("no-such-job", video.provider, video.model, min(video.durations), 0.0)

    with pytest.raises(ClipFailed):
        video.poll(lost)
