"""Helpers for tests, demos and soak runs. Fakes only: nothing here spends money."""

import base64
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from pipeline.adapters.http import HttpRequest, HttpResponse
from pipeline.adapters.images.fake import FakeImages
from pipeline.adapters.llm.fake import FakeLlm
from pipeline.adapters.stt.fake import FakeTranscriber
from pipeline.adapters.tts import Alignment, AudioFormat, TtsRequest, TtsResult
from pipeline.adapters.tts.fake import BEEP_S, GAP_S, FakeTts
from pipeline.adapters.video.fake import zoom_clip
from pipeline.config import load_series
from pipeline.steps.base import StepContext

DEMO_TOPIC = "why octopuses have three hearts"


def fake_context(
    run_dir: Path, *, video_id: int = 1, topic: str = DEMO_TOPIC, series_id: str = "fact-of-day"
) -> StepContext:
    """A step context wired to fresh fakes and the real series config."""
    return StepContext(
        video_id=video_id,
        topic=topic,
        series=load_series(series_id),
        run_dir=run_dir,
        llm_heavy=FakeLlm(),
        llm_light=FakeLlm(),
        tts=FakeTts(),
        images=FakeImages(),
        stt=FakeTranscriber(),
    )


class TimedFakeTts(FakeTts):
    """FakeTts that also reports per-character timings, like ElevenLabs does.

    The timings match its beeps exactly (each word's characters spread over the
    word's beep), shifted by `offset_s` to simulate a provider whose clock is off.
    `audio_format="mp3"` only renames the file: the bytes stay WAV, which the fake
    transcriber reads by content, so the voice check still hears the beeps.
    """

    def __init__(
        self, *, offset_s: float = 0.0, audio_format: AudioFormat = "wav", provider: str = "timed"
    ) -> None:
        super().__init__()
        self.offset_s = offset_s
        self.audio_format: AudioFormat = audio_format
        self._provider = provider

    @property
    def provider(self) -> str:
        return self._provider

    def synthesize(self, request: TtsRequest) -> TtsResult:
        result = super().synthesize(request)
        text = request.text.strip()
        chars, starts, ends = [], [], []
        word, position, length = 0, 0, 0
        for i, char in enumerate(text):
            if char.isspace():
                if position:  # first space after a word: the word is over
                    word, position = word + 1, 0
                begin = word * (BEEP_S + GAP_S) - GAP_S
                start, end = begin, begin + GAP_S
            else:
                if position == 0:
                    length = len(text[i:].split(maxsplit=1)[0])
                begin = word * (BEEP_S + GAP_S)
                start = begin + BEEP_S * position / length
                end = begin + BEEP_S * (position + 1) / length
                position += 1
            chars.append(char)
            starts.append(round(start + self.offset_s, 4))
            ends.append(round(end + self.offset_s, 4))
        return replace(
            result,
            format=self.audio_format,
            provider=self._provider,
            alignment=Alignment(tuple(chars), tuple(starts), tuple(ends)),
        )


class FakeFalQueue:
    """fal's queue API as a transport: submit, status, result and the CDN download.

    A job waits `polls_to_finish` status calls, then serves a real mp4 (a zoom into the
    submitted frame, at the asked length). `fail` maps a job number (1-based) to the
    HTTP status and body its result answers with instead of a clip.
    """

    QUEUE = "https://queue.fal.run"
    CDN = "https://v3b.fal.media/files"

    def __init__(
        self, *, polls_to_finish: int = 1, fail: dict[int, tuple[int, bytes]] | None = None
    ) -> None:
        self.requests: list[HttpRequest] = []
        self.bodies: list[dict[str, Any]] = []  # submitted JSON bodies
        self._polls_to_finish = polls_to_finish
        self._fail = fail or {}
        self._waits: dict[str, int] = {}
        self._clips: dict[str, bytes] = {}

    def __call__(self, request: HttpRequest) -> HttpResponse:
        self.requests.append(request)
        url = request.url
        if request.method == "POST" and url.startswith(self.QUEUE):
            return self._submit(url.removeprefix(self.QUEUE + "/"), request)
        if url.startswith(self.CDN):
            name = url.rsplit("/", 1)[-1].removesuffix(".mp4")
            return HttpResponse(200, self._clip(name), {"content-type": "video/mp4"})
        job = url.split("/requests/", 1)[-1].split("/", 1)[0]
        if url.endswith("/status"):
            if job not in self._waits:
                return HttpResponse(404, b'{"detail": "Request not found"}')
            if self._waits[job] > 0:
                self._waits[job] -= 1
                return HttpResponse(200, json.dumps({"status": "IN_PROGRESS"}).encode())
            return HttpResponse(200, json.dumps({"status": "COMPLETED"}).encode())
        number = int(job.split("-")[1])
        if number in self._fail:
            status, body = self._fail[number]
            return HttpResponse(status, body)
        seed = self.bodies[number - 1].get("seed", 1234)
        answer = {"video": {"url": f"{self.CDN}/{job}.mp4"}, "seed": seed}
        return HttpResponse(200, json.dumps(answer).encode())

    def _submit(self, model: str, request: HttpRequest) -> HttpResponse:
        body = json.loads(request.body or b"{}")
        self.bodies.append(body)
        job = f"req-{len(self.bodies)}"
        self._waits[job] = self._polls_to_finish
        app = "/".join(model.split("/")[:2])
        answer = {
            "request_id": job,
            "status_url": f"{self.QUEUE}/{app}/requests/{job}/status",
            "response_url": f"{self.QUEUE}/{app}/requests/{job}",
        }
        return HttpResponse(200, json.dumps(answer).encode())

    def _clip(self, job: str) -> bytes:
        if job not in self._clips:
            body = self.bodies[int(job.split("-")[1]) - 1]
            uri = str(body.get("image_url") or body.get("start_image_url"))
            kind, data = uri.removeprefix("data:").split(";base64,", 1)
            suffix = {"image/png": ".png", "image/jpeg": ".jpg"}.get(kind, ".png")
            self._clips[job] = zoom_clip(base64.b64decode(data), suffix, int(body["duration"]))
        return self._clips[job]
