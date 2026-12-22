"""Real clips on fal's queue API: submit a job, then poll it by the URLs fal returned.

- submit: `POST https://queue.fal.run/{model}` with the frame as a data URI. fal answers
  at once with a request id, a status URL and a response URL; the job keeps both URLs
  in its handle, so any later run can find it.
- poll: `GET status_url`. IN_QUEUE or IN_PROGRESS: not yet. COMPLETED: `GET
  response_url` gives the clip's link on fal's CDN, downloaded without the key.
- A job that ended without a clip (a filter, a broken frame) is COMPLETED too; its
  response is an error. That is ClipFailed: a new job may work, polling will not.
- Money: the profile's price for the clip's length, committed when the job starts.
- Models differ (`models.video.fal_models` in config/channel.yaml): the image field's
  name, the length as "6" or 6, a seed or none, switches such as audio off.

Checked against fal's queue docs and the model pages of Hailuo 2.3 Fast and Wan 2.6
Flash (December 2026).
"""

import base64
import json
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pipeline.adapters.errors import PermanentAdapterError, TransientAdapterError
from pipeline.adapters.http import HttpRequest, HttpResponse, Transport, send, urllib_transport
from pipeline.adapters.images.fal import API_KEY_ENV, classify_failure
from pipeline.adapters.video.base import ClipFailed, ClipJob, ClipRequest, ClipResult
from pipeline.config import FalVideoModel
from pipeline.media import MediaError, probe

PROVIDER = "fal"
QUEUE_URL = "https://queue.fal.run"
_WAITING = frozenset({"IN_QUEUE", "IN_PROGRESS"})
_MODEL_HINT = "fal does not know this video model: check models.video in config/channel.yaml"


def _json(response: HttpResponse, what: str) -> dict[str, Any]:
    try:
        data = json.loads(response.body)
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise TransientAdapterError(f"{what}: unreadable JSON: {e}") from e
    if not isinstance(data, dict):
        raise TransientAdapterError(f"{what}: JSON without an object")
    return data


def _failure(status: int, body: bytes) -> Exception:
    if status == 404:
        return PermanentAdapterError(f"{_MODEL_HINT} (HTTP 404)")
    return classify_failure(status, body)


class FalVideo:
    def __init__(
        self,
        profile: FalVideoModel,
        *,
        api_key: str | None,
        timeout_s: float = 60,
        queue_url: str = QUEUE_URL,
        transport: Transport = urllib_transport,
    ) -> None:
        self._profile = profile
        self._api_key = api_key
        self._timeout_s = timeout_s
        self._queue_url = queue_url.rstrip("/")
        self._transport = transport

    def __repr__(self) -> str:  # never show the key, even in a debugger or a log line
        return f"FalVideo(model={self._profile.model!r})"

    @property
    def provider(self) -> str:
        return PROVIDER

    @property
    def model(self) -> str:
        return self._profile.model

    @property
    def durations(self) -> tuple[int, ...]:
        return tuple(self._profile.durations)

    @property
    def takes_seed(self) -> bool:
        return self._profile.takes_seed

    def price(self, duration_s: int) -> float:
        return self._profile.price(duration_s)

    def _headers(self) -> Mapping[str, str]:
        return {
            "Authorization": f"Key {self._api_key or ''}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    def request_for(self, request: ClipRequest) -> HttpRequest:
        profile = self._profile
        image = f"data:{request.media_type};base64,{base64.b64encode(request.image).decode()}"
        length: str | int = (
            str(request.duration_s) if profile.duration_as == "string" else request.duration_s
        )
        seed = {"seed": request.seed} if profile.takes_seed and request.seed is not None else {}
        body = {
            **profile.params,
            "prompt": request.prompt,
            profile.image_field: image,
            "duration": length,
            **seed,
        }
        return HttpRequest(
            "POST",
            f"{self._queue_url}/{profile.model}",
            headers=self._headers(),
            body=json.dumps(body).encode(),
            timeout_s=self._timeout_s,
        )

    def submit(self, request: ClipRequest) -> ClipJob:
        if request.duration_s not in self._profile.durations:
            raise ValueError(
                f"{self._profile.label} makes {self._profile.durations} s clips,"
                f" not {request.duration_s}"
            )
        if not request.image:
            raise ValueError("a clip needs its first frame")
        if not self._api_key:
            raise PermanentAdapterError(
                f"{API_KEY_ENV} is not set: add `{API_KEY_ENV}=...` to .env in the repo root"
            )
        response = send(self._transport, self.request_for(request), what="fal video submit")
        if not 200 <= response.status < 300:
            raise _failure(response.status, response.body)
        data = _json(response, "fal video submit")
        job_id, status_url, response_url = (
            data.get("request_id"),
            data.get("status_url"),
            data.get("response_url"),
        )
        if not all(isinstance(v, str) and v for v in (job_id, status_url, response_url)):
            raise TransientAdapterError("fal video submit: no request id or URLs in the answer")
        assert isinstance(job_id, str)
        return ClipJob(
            id=job_id,
            provider=PROVIDER,
            model=self._profile.model,
            duration_s=request.duration_s,
            cost_usd=self._profile.price(request.duration_s),
            handle=json.dumps({"status_url": status_url, "response_url": response_url}),
        )

    def poll(self, job: ClipJob) -> ClipResult | None:
        if (job.provider, job.model) != (PROVIDER, self._profile.model):
            raise ValueError(f"job {job.id} belongs to {job.provider}/{job.model}")
        try:
            urls = json.loads(job.handle)
            status_url, response_url = str(urls["status_url"]), str(urls["response_url"])
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            raise ClipFailed(f"job {job.id} has no fal URLs to poll") from e
        for url in (status_url, response_url):  # the key goes only to fal's queue
            if not url.startswith(self._queue_url + "/"):
                raise ClipFailed(f"job {job.id}: {url!r} is not on fal's queue")
        status = send(
            self._transport,
            HttpRequest("GET", status_url, headers=self._headers(), timeout_s=self._timeout_s),
            what="fal video status",
        )
        if status.status == 404:
            raise ClipFailed(f"fal no longer knows job {job.id}")
        if not 200 <= status.status < 300:
            raise _failure(status.status, status.body)
        state = _json(status, "fal video status").get("status")
        if state in _WAITING:
            return None
        if state != "COMPLETED":
            raise TransientAdapterError(f"fal video status: unexpected state {state!r}")
        return self._result(job, response_url)

    def _result(self, job: ClipJob, response_url: str) -> ClipResult:
        got = send(
            self._transport,
            HttpRequest("GET", response_url, headers=self._headers(), timeout_s=self._timeout_s),
            what="fal video result",
        )
        if not 200 <= got.status < 300:
            error = _failure(got.status, got.body)
            if got.status in (401, 402, 403):
                raise error  # the key or the balance: a human acts, the job is fine
            if isinstance(error, TransientAdapterError) and got.status not in (422, 500):
                raise error  # a hiccup fetching it: the clip is still there
            raise ClipFailed(f"job {job.id} ended without a clip: {error}")
        data = _json(got, "fal video result")
        video = data.get("video")
        url = video.get("url") if isinstance(video, dict) else None
        if not isinstance(url, str) or not url.startswith("https://"):
            raise ClipFailed(f"job {job.id} ended without a clip link")
        # The CDN link needs no key: never send it to another host.
        clip = send(
            self._transport,
            HttpRequest("GET", url, timeout_s=max(self._timeout_s, 120)),
            what="fal clip download",
        )
        if clip.status != 200 or clip.body[4:8] != b"ftyp":
            raise TransientAdapterError(f"fal clip download failed: HTTP {clip.status}")
        width, height, duration = _measure(clip.body)
        seed = data.get("seed")
        return ClipResult(
            video=clip.body,
            format="mp4",
            width=width,
            height=height,
            duration_s=duration,
            seed=seed if self._profile.takes_seed and isinstance(seed, int) else None,
            provider=PROVIDER,
            model=self._profile.model,
            cost_usd=job.cost_usd,
            licence=self._profile.licence,
        )


def _measure(clip: bytes) -> tuple[int, int, float]:
    """Width, height and length as the file says, not as the model promised."""
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "clip.mp4"
        path.write_bytes(clip)
        try:
            info = probe(path)
        except MediaError as e:
            raise TransientAdapterError(f"fal clip is not a readable video: {e}") from e
    if not info.width or not info.height or info.duration_s <= 0:
        raise TransientAdapterError("fal clip has no picture")
    return info.width, info.height, info.duration_s
