"""Fake video: a slow zoom into the frame through FFmpeg. A real mp4, no network, no cost.

A job is ready after `polls_to_finish` polls, so callers exercise their waiting loop.
`refuse` decides per request whether the job ends without a clip, like a provider's
content filter does.
"""

import hashlib
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from pipeline.adapters.video.base import ClipFailed, ClipJob, ClipRequest, ClipResult
from pipeline.media import run_ffmpeg

WIDTH, HEIGHT, FPS = 720, 1280, 24
DURATIONS = (4, 6, 8)
_SUFFIX = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp"}

Refuse = Callable[[ClipRequest], str | None]  # a reason, or None to make the clip


@dataclass(slots=True)
class _Job:
    request: ClipRequest
    polls_left: int
    refused: str | None
    clip: bytes | None = None


def zoom_clip(image: bytes, suffix: str, duration_s: int) -> bytes:
    """A clip that zooms slowly into the frame, cropped to 9:16."""
    frames = duration_s * FPS
    with tempfile.TemporaryDirectory() as scratch:
        frame, clip = Path(scratch) / f"frame{suffix}", Path(scratch) / "clip.mp4"
        frame.write_bytes(image)
        motion = (
            f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=increase,crop={WIDTH}:{HEIGHT},"
            f"zoompan=z='min(1+0.0015*on,1.2)':d=1:s={WIDTH}x{HEIGHT}:fps={FPS}"
        )
        args = [
            "-loop", "1", "-i", str(frame), "-vf", motion, "-frames:v", str(frames),
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            "-threads", "1", "-an", str(clip),
        ]  # fmt: skip
        run_ffmpeg(args, timeout_s=120)
        return clip.read_bytes()


class FakeVideo:
    def __init__(
        self,
        model: str = "fake-video",
        *,
        polls_to_finish: int = 1,
        refuse: Refuse | None = None,
        durations: tuple[int, ...] = DURATIONS,
        usd_per_second: float = 0.0,
    ) -> None:
        self._model = model
        self._durations = durations
        self._usd_per_second = usd_per_second
        self._polls_to_finish = polls_to_finish
        self._refuse = refuse
        self._jobs: dict[str, _Job] = {}
        self.submitted: list[ClipRequest] = []  # paid jobs, in order
        self.renders = 0  # clips actually made: once per job, however often it is polled

    @property
    def provider(self) -> str:
        return "fake"

    @property
    def model(self) -> str:
        return self._model

    @property
    def durations(self) -> tuple[int, ...]:
        return self._durations

    def submit(self, request: ClipRequest) -> ClipJob:
        if request.duration_s not in self._durations:
            raise ValueError(
                f"{self._model} makes {self._durations} s clips, not {request.duration_s}"
            )
        if not request.image:
            raise ValueError("a clip needs its first frame")
        self.submitted.append(request)
        digest = hashlib.sha256(request.image + request.prompt.encode()).hexdigest()[:12]
        job_id = f"fake-{len(self.submitted)}-{digest}"
        refused = self._refuse(request) if self._refuse else None
        self._jobs[job_id] = _Job(request, self._polls_to_finish, refused)
        cost = round(self._usd_per_second * request.duration_s, 6)
        return ClipJob(job_id, self.provider, self._model, request.duration_s, cost_usd=cost)

    def poll(self, job: ClipJob) -> ClipResult | None:
        if (job.provider, job.model) != (self.provider, self._model):
            raise ValueError(f"job {job.id} belongs to {job.provider}/{job.model}")
        state = self._jobs.get(job.id)
        if state is None:
            raise ClipFailed(f"job {job.id} is not known")
        if state.polls_left > 0:
            state.polls_left -= 1
            return None
        if state.refused is not None:
            raise ClipFailed(f"job {job.id} refused: {state.refused}")
        request = state.request
        if state.clip is None:
            state.clip = zoom_clip(request.image, _SUFFIX[request.media_type], request.duration_s)
            self.renders += 1
        return ClipResult(
            video=state.clip,
            format="mp4",
            width=WIDTH,
            height=HEIGHT,
            duration_s=float(request.duration_s),
            seed=request.seed,
            provider=self.provider,
            model=self._model,
            cost_usd=round(self._usd_per_second * request.duration_s, 6),
            licence="fake: test only, never publish",
        )
