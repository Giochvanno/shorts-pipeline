"""Video port: animate one reviewed frame into a short clip.

A clip takes a video model from half a minute to several minutes, and it is paid when
it starts. So the port has two halves: `submit` starts the job and returns its id at
once, `poll` asks how it is going. The caller saves the job before it waits; after a
crash, a timeout or a pause it polls the saved job again instead of starting (and
paying for) a new one. Providers keep a finished result for a while and answer for a
job id from any process (fal does), which is what makes this safe.

The one window left: the provider started the job but its answer to `submit` never
arrived. That job is paid and its id unknown. ChaosVideo simulates it so tests can
count such clips instead of pretending they cannot happen.
"""

from dataclasses import dataclass
from typing import Literal, Protocol

ClipFormat = Literal["mp4"]
FrameType = Literal["image/png", "image/jpeg", "image/webp"]


@dataclass(frozen=True, slots=True)
class ClipRequest:
    image: bytes  # the first frame: a scene frame the review accepted
    media_type: FrameType
    prompt: str  # what moves and how the camera goes; the frame already shows the scene
    duration_s: int  # one of the client's `durations`
    seed: int | None  # None for models that take no seed


@dataclass(frozen=True, slots=True)
class ClipJob:
    """A started job. Its cost is committed at submit, so polling it never pays again."""

    id: str  # the provider's request id
    provider: str
    model: str
    duration_s: int
    cost_usd: float  # what the provider charges for this clip
    handle: str = ""  # what else the adapter needs to find the job again (fal: its URLs)


@dataclass(frozen=True, slots=True)
class ClipResult:
    video: bytes
    format: ClipFormat
    width: int
    height: int
    duration_s: float  # as made: the step trims it to the scene
    seed: int | None
    provider: str
    model: str
    cost_usd: float
    licence: str  # recorded per asset: we publish only what we may publish


class ClipFailed(Exception):
    """The job ended without a clip: refused by the provider's filter, broken input,
    or no longer known (results expire). Polling it again will not help; a new job,
    perhaps with another seed or prompt, may. Neither a hiccup nor a reason to stop."""


class VideoClient(Protocol):
    @property
    def provider(self) -> str: ...

    @property
    def model(self) -> str: ...

    @property
    def durations(self) -> tuple[int, ...]:
        """Clip lengths in seconds the model makes; a request asks for one of them."""
        ...

    def submit(self, request: ClipRequest) -> ClipJob:
        """Start a paid job and return at once."""
        ...

    def poll(self, job: ClipJob) -> ClipResult | None:
        """None while the job waits or runs; the clip once it is done, and the same clip
        on every later poll. Raises ClipFailed if the job ended without a clip and
        TransientAdapterError for a hiccup on the way (the job itself is fine)."""
        ...
