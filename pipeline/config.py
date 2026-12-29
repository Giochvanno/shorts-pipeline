"""Typed, validated configuration: config/channel.yaml and config/series/*.yaml.

Rules from the plan that must never be switched off live here as constants.
A series can add to them, but cannot remove them.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Annotated, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

DEFAULT_CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"

# Never in a generated image: text is drawn by FFmpeg, human faces and hands break most
# often. An animal's or a creature's face up close is allowed: a series may need it.
HARD_FORBIDDEN_VISUALS: tuple[str, ...] = (
    "text",
    "letters",
    "numbers",
    "close-up human faces",
    "hands",
    "fingers",
)

# YouTube rule from the plan: no AI "experts" giving this kind of advice.
HARD_BANNED_TOPICS: tuple[str, ...] = (
    "health advice",
    "financial advice",
    "legal advice",
    "politics",
)

HexColor = Annotated[str, Field(pattern=r"^#[0-9A-Fa-f]{6}$")]
Unit = Annotated[float, Field(ge=0.0, le=1.0)]

_SERIES_ID = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
_SHOT_NAME = re.compile(r"^[a-z][a-z0-9_-]{0,39}$")


class ConfigError(Exception):
    """A config file is missing, is not valid YAML, or breaks the schema."""


class _Strict(BaseModel):
    # extra="forbid": a typo like `stabilty:` is an error, not a silently ignored key.
    model_config = ConfigDict(extra="forbid", frozen=True)


# --- channel.yaml ---------------------------------------------------------------


class ChannelInfo(_Strict):
    name: str = Field(min_length=1)
    language: str = Field(pattern=r"^[a-z]{2}$")
    timezone: str = Field(min_length=1)


class UploadConfig(_Strict):
    privacy: Literal["private", "unlisted", "public"]
    category_id: str = Field(pattern=r"^\d+$")
    made_for_kids: bool
    synthetic_media: bool


class BudgetConfig(_Strict):
    """Two accounts (pipeline/costs.py): cash, and the subscription's credit."""

    max_cash_per_video_usd: float = Field(gt=0)
    max_image_cash_per_video_usd: float = Field(gt=0)  # stops a loop that redraws frames
    max_cash_monthly_usd: float = Field(gt=0)
    max_subscription_credit_monthly_usd: float = Field(gt=0)
    subscription_credit_warn_at: float = Field(default=0.8, gt=0, lt=1)  # share of the limit
    # Clips from a video model. None until the video experiment sets it: no clip is
    # ordered without a limit written down.
    max_video_cash_per_video_usd: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _limits_nest(self) -> Self:
        if self.max_cash_monthly_usd < self.max_cash_per_video_usd:
            raise ValueError("max_cash_monthly_usd must be at least max_cash_per_video_usd")
        if self.max_image_cash_per_video_usd > self.max_cash_per_video_usd:
            raise ValueError("max_image_cash_per_video_usd cannot exceed max_cash_per_video_usd")
        return self


class ModelRef[P: str](_Strict):
    provider: P
    model: str = Field(min_length=1)


LlmProvider = Literal["claude_cli", "anthropic_api"]
TtsProvider = Literal["elevenlabs"]
ImageProvider = Literal["fal", "replicate"]
SttProvider = Literal["faster_whisper"]


class LlmChain(_Strict):
    primary: ModelRef[LlmProvider]
    fallback: ModelRef[LlmProvider] | None


class TtsChain(_Strict):
    timeout_s: float = Field(gt=0, le=600)
    # Plan price / plan credits. Credits per call come from the provider's answer.
    usd_per_credit: float = Field(ge=0, le=0.01)
    primary: ModelRef[TtsProvider]
    fallback: ModelRef[TtsProvider] | None


FalParam = str | int | float | bool
# Set by the adapter for every model: a profile may not override them.
FAL_RESERVED_PARAMS = frozenset(
    {"prompt", "seed", "image_size", "aspect_ratio", "num_images", "output_format", "sync_mode"}
)


class FalModel(_Strict):
    """How one fal model is called and what it costs. Models differ in all three."""

    label: str = Field(min_length=1, max_length=40)  # short name for reports and grids
    # pixels: `image_size: {width, height}` (FLUX); aspect_ratio: "9:16" (Gemini models)
    size: Literal["pixels", "aspect_ratio"]
    # Exactly one price. Per megapixel is rounded up to whole megapixels (fal's billing).
    usd_per_megapixel: float | None = Field(default=None, gt=0, le=1)
    usd_per_image: float | None = Field(default=None, gt=0, le=1)
    params: dict[str, FalParam] = Field(default_factory=dict)  # model-specific: safety etc.
    # false: the model has no seed (Seedream 5.5). A retry is then simply a new draw, and the
    # same prompt gives a new frame on every call.
    takes_seed: bool = True
    licence: str = Field(min_length=1)  # recorded with every frame: we publish what we may

    @model_validator(mode="after")
    def _one_price_and_no_reserved_params(self) -> Self:
        if (self.usd_per_megapixel is None) == (self.usd_per_image is None):
            raise ValueError("set exactly one of usd_per_megapixel and usd_per_image")
        reserved = sorted(FAL_RESERVED_PARAMS & set(self.params))
        if reserved:
            raise ValueError(f"params may not set {', '.join(reserved)}: the adapter does")
        return self


class ImageChain(_Strict):
    timeout_s: float = Field(gt=0, le=600)
    primary: ModelRef[ImageProvider]
    fallback: ModelRef[ImageProvider] | None
    # Every fal model we may call, by model id. `pipeline.compare_images` draws with each.
    fal_models: dict[str, FalModel] = Field(min_length=1)

    @model_validator(mode="after")
    def _fal_models_have_a_profile(self) -> Self:
        for role, ref in (("primary", self.primary), ("fallback", self.fallback)):
            if ref is not None and ref.provider == "fal" and ref.model not in self.fal_models:
                raise ValueError(f"no fal_models entry for the {role} model {ref.model!r}")
        return self


class SttChain(_Strict):
    primary: ModelRef[SttProvider]
    fallback: ModelRef[SttProvider] | None


class FalVideoModel(_Strict):
    """How one fal image-to-video model is called and what it costs."""

    label: str = Field(min_length=1, max_length=40)  # short name for reports
    model: str = Field(min_length=3)  # the fal endpoint id
    durations: list[int] = Field(min_length=1)  # clip lengths in seconds the model makes
    # Exactly one price: per second of clip, or a fixed price per length.
    usd_per_second: float | None = Field(default=None, gt=0, le=2)
    usd_per_clip: dict[int, float] | None = None
    duration_as: Literal["string", "integer"] = "string"  # "6" (Hailuo, Wan) or 6
    image_field: str = Field(default="image_url", min_length=1)
    params: dict[str, FalParam] = Field(default_factory=dict)  # resolution, audio off, ...
    takes_seed: bool = True
    licence: str = Field(min_length=1)

    @model_validator(mode="after")
    def _one_price_for_every_length(self) -> Self:
        if sorted(set(self.durations)) != self.durations or self.durations[0] < 1:
            raise ValueError("durations must be positive, sorted and unique")
        if (self.usd_per_second is None) == (self.usd_per_clip is None):
            raise ValueError("give exactly one price: usd_per_second or usd_per_clip")
        if self.usd_per_clip is not None and set(self.usd_per_clip) != set(self.durations):
            raise ValueError("usd_per_clip needs a price for every duration, and only those")
        return self

    def price(self, duration_s: int) -> float:
        if self.usd_per_clip is not None:
            return self.usd_per_clip[duration_s]
        assert self.usd_per_second is not None
        return round(self.usd_per_second * duration_s, 6)


class DepthModel(_Strict):
    """The depth model behind the free 2.5D parallax (pipeline/parallax.py)."""

    url: str = Field(pattern=r"^https://")
    file: str = Field(min_length=1)  # where it is kept, relative to the repo root
    licence: str = Field(min_length=1)


class VideoModels(_Strict):
    timeout_s: float = Field(gt=0, le=300)  # one HTTP call; a clip itself takes minutes
    fal_models: dict[str, FalVideoModel] = Field(min_length=1)  # keyed by a short name


class LlmModels(_Strict):
    timeout_s: float = Field(gt=0, le=900)
    api_fallback: bool
    heavy: LlmChain
    light: LlmChain


class ModelsConfig(_Strict):
    llm: LlmModels
    tts: TtsChain
    stt: SttChain
    images: ImageChain
    video: VideoModels
    depth: DepthModel


Mode = Literal["fake", "real"]


PORTS = ("llm", "tts", "images", "stt", "vision")


class ModeConfig(_Strict):
    llm: Mode
    tts: Mode
    images: Mode
    stt: Mode
    vision: Mode = "fake"  # the frame review; fake accepts every frame

    @model_validator(mode="after")
    def _voice_and_its_check_go_together(self) -> Self:
        # The voice is checked by listening to it. The fake transcriber only hears FakeTts
        # beeps, and whisper hears nothing in beeps: either way every take would fail.
        if self.tts != self.stt:
            raise ValueError(
                "tts and stt are switched together: whisper checks the real voice,"
                " the fake transcriber checks the fake one (--real tts --real stt)"
            )
        # Fake frames are flat gradients: a real reviewer would reject every one of them.
        if self.vision == "real" and self.images != "real":
            raise ValueError("a real frame review needs real frames (--real images --real vision)")
        return self

    @property
    def real_ports(self) -> tuple[str, ...]:
        return tuple(port for port in PORTS if getattr(self, port) == "real")


class ChannelConfig(_Strict):
    mode: ModeConfig
    channel: ChannelInfo
    upload: UploadConfig
    budget: BudgetConfig
    models: ModelsConfig


# --- series/*.yaml --------------------------------------------------------------


class Range(_Strict):
    min: float = Field(gt=0)
    max: float = Field(gt=0)

    @model_validator(mode="after")
    def _min_not_above_max(self) -> Self:
        if self.min > self.max:
            raise ValueError(f"min ({self.min}) must not be greater than max ({self.max})")
        return self


class FormatConfig(_Strict):
    duration_s: Range
    hook_max_s: float = Field(gt=0, le=3)
    scenes: Range
    # Spoken words per second of the finished video, pauses included: turns duration_s and
    # hook_max_s into word counts for the script. 2.5 fits a voice at speed 1 without
    # added pauses; a slower voice with pauses needs less.
    words_per_second: float = Field(default=2.5, ge=1.5, le=3.5)
    # Structure name -> how to build it, one line for the script prompt ("" when the name
    # says it all). A plain list of names is accepted too.
    structures: dict[str, str] = Field(min_length=3)

    @field_validator("duration_s")
    @classmethod
    def _shorts_length(cls, v: Range) -> Range:
        if v.min < 15 or v.max > 60:
            raise ValueError("Shorts v1 must be 15-60 s long")
        return v

    @field_validator("structures", mode="before")
    @classmethod
    def _names_or_names_with_how(cls, v: object) -> object:
        if isinstance(v, list):
            if len(set(v)) != len(v):
                raise ValueError("structures must be unique")
            return {name: "" for name in v}
        return v

    @field_validator("structures")
    @classmethod
    def _clean_structures(cls, v: dict[str, str]) -> dict[str, str]:
        if any(not name.strip() for name in v):
            raise ValueError("structure names must not be empty")
        return {name.strip(): how.strip() for name, how in v.items()}


class MemoryConfig(_Strict):
    """Which earlier videos of the series the writer and the director are shown, so a new
    video does not retell a recent one. Only finished videos (render done) count."""

    since_video: int = Field(default=1, ge=1)  # earlier ones were development
    last: int = Field(default=6, ge=1, le=12)  # the most recent this many
    skip: list[int] = Field(default_factory=list)  # finished but not to learn from


class ScriptConfig(_Strict):
    # facts: real, checkable facts with sources. fiction: original stories, entities and lore
    # (never borrowed from existing works), no sources.
    kind: Literal["facts", "fiction"] = "facts"
    tone: str = Field(min_length=1)
    angle: str = Field(min_length=1)
    rules: list[str]
    extra_banned_topics: list[str]
    # Optional axes of variety: axis -> options. Each video gets one option per axis, in
    # rotation by video id, so consecutive videos differ where a model would repeat itself
    # (videos 16-18 drew the same long-necked figure: rules with examples get copied).
    variety: dict[str, list[str]] = Field(default_factory=dict)
    # A second Claude reads the storyboard before any frame is paid for and the writer gets
    # one rewrite with what it finds (pipeline/director.py). Subscription credit, no cash.
    director: bool = False
    # Earlier videos of the series reach the writer and the director (see MemoryConfig);
    # each script then names its subject in one line. None: every video starts blank.
    memory: MemoryConfig | None = None

    @property
    def banned_topics(self) -> tuple[str, ...]:
        return HARD_BANNED_TOPICS + tuple(self.extra_banned_topics)

    @field_validator("variety")
    @classmethod
    def _options_per_axis(cls, v: dict[str, list[str]]) -> dict[str, list[str]]:
        for axis, options in v.items():
            cleaned = [o.strip() for o in options]
            if len(cleaned) < 2 or any(not o for o in cleaned):
                raise ValueError(f"variety.{axis}: at least two options, none empty")
            if len(set(cleaned)) != len(cleaned):
                raise ValueError(f"variety.{axis}: an option is listed twice")
        return {axis: [o.strip() for o in options] for axis, options in v.items()}


class VoiceConfig(_Strict):
    voice_id: str = Field(min_length=1)
    stability: Unit
    similarity_boost: Unit
    speed: float = Field(ge=0.7, le=1.2)
    # Silence the render adds after each sentence and before each new scene (pacing.py:
    # code, $0, any provider). 0: the voice as the provider spoke it.
    sentence_pause_s: float = Field(default=0.0, ge=0.0, le=2.0)
    scene_pause_s: float = Field(default=0.0, ge=0.0, le=3.0)
    # Silence after the last word, the last frame held: the ending lands instead of the
    # video stopping on the word (video 16).
    end_pause_s: float = Field(default=0.0, ge=0.0, le=3.0)


# Words that make image models draw a device's on-screen text into the frame ("CAM 02",
# a date, a battery icon), which the frame review then turns down. A look (look.py)
# draws such text in code, crisp and in the safe zone. Learned on video 13.
SCREEN_TEXT_CUES = (
    "found footage", "found-footage", "security camera", "security cam", "cctv",
    "surveillance", "trail cam", "trail camera", "bodycam", "dashcam", "camcorder", "vhs",
    "timestamp", "date stamp", "viewfinder", "screenshot", "hud", "interface",
)  # fmt: skip


class Mood(_Strict):
    """One video's look: its photo style, default light and colours, and when it happens."""

    style: str = Field(min_length=1)  # in place of style_prefix
    lighting: str = Field(min_length=1)  # in place of the default lighting
    colours: str | None = Field(default=None, min_length=1, max_length=200)
    note: str = Field(min_length=1)  # told to the writer: the time of day and its light


class VisualBible(_Strict):
    style_prefix: str = Field(min_length=1)
    palette: list[HexColor] = Field(min_length=2, max_length=6)  # for captions and code
    # The palette in words for image prompts: to an image model "#2E4057" is text to draw.
    # None: the hex codes go into the prompt (how videos up to 10 were made).
    colours: str | None = Field(default=None, min_length=1, max_length=200)
    lighting: str = Field(min_length=1)  # the default, for scenes that name no light
    camera: str = Field(min_length=1)  # for every frame, or for scenes with no shot
    # Optional shot name -> the camera for it. When set, the script picks a shot per scene,
    # so the frames of a video are framed differently (one camera line for all drew six
    # alike frames in video 14). Empty: every frame gets `camera`, as before.
    shots: dict[str, str] = Field(default_factory=dict)
    # With shots: how often one shot may frame a video, and then never twice in a row
    # (video 18 used "pov" three times in nine scenes). None: no limit, as before.
    max_shot_repeats: int | None = Field(default=None, ge=1)
    # True: the script names one place for the whole video ("setting") and every frame
    # gets it, so the frames do not jump between countries (video 15: three kinds of road
    # markings in eight frames). False: each scene describes its own place, as before.
    one_setting: bool = False
    extra_forbidden: list[str]
    max_attempts_per_scene: int = Field(ge=1, le=3)
    # Optional looks, one per video in rotation by video id: each replaces style_prefix,
    # lighting and colours for that video and tells the writer when it happens. Empty:
    # every video looks the same, as before (videos 14-20 were all dark and night-time).
    moods: list[Mood] = Field(default_factory=list)

    def mood_for(self, video_id: int) -> Mood | None:
        return self.moods[video_id % len(self.moods)] if self.moods else None

    def for_video(self, video_id: int) -> VisualBible:
        """This bible as one video sees it: its mood's style, light and colours."""
        mood = self.mood_for(video_id)
        if mood is None:
            return self
        changes: dict[str, str] = {"style_prefix": mood.style, "lighting": mood.lighting}
        if mood.colours:
            changes["colours"] = mood.colours
        return self.model_copy(update=changes)

    @property
    def forbidden(self) -> tuple[str, ...]:
        return HARD_FORBIDDEN_VISUALS + tuple(self.extra_forbidden)

    def camera_for(self, shot: str | None) -> str:
        """The camera line of a scene's shot; the bible's camera for no or an unknown shot."""
        return self.shots.get(shot, self.camera) if shot else self.camera

    @field_validator("shots")
    @classmethod
    def _clean_shots(cls, v: dict[str, str]) -> dict[str, str]:
        for name, camera in v.items():
            if not _SHOT_NAME.match(name):
                raise ValueError(f"shot name {name!r}: lowercase letters, digits, - or _")
            if not camera.strip():
                raise ValueError(f"shot {name!r} has no camera line")
        return {name: camera.strip() for name, camera in v.items()}

    @model_validator(mode="after")
    def _no_screen_text_cues(self) -> Self:
        lines = {f: getattr(self, f) for f in ("style_prefix", "camera", "lighting")}
        lines |= {f"shots.{name}": camera for name, camera in self.shots.items()}
        for i, mood in enumerate(self.moods):
            lines |= {f"moods[{i}].style": mood.style, f"moods[{i}].lighting": mood.lighting}
            lines |= {f"moods[{i}].colours": mood.colours} if mood.colours else {}
        for field, line in lines.items():
            words = re.sub(r"[^a-z0-9-]+", " ", line.lower())
            for cue in SCREEN_TEXT_CUES:
                if re.search(rf"\b{re.escape(cue)}\b", words):
                    raise ValueError(
                        f"visual_bible.{field} names {cue!r}: image models then draw its "
                        "on-screen text (CAM 02, a date) into the frame and the review turns "
                        "it down. Describe the scene, and let a look draw such text"
                    )
        return self


class CaptionsConfig(_Strict):
    font: str = Field(min_length=1)
    words_per_chunk: int = Field(ge=1, le=6)
    highlight_color: HexColor
    # tts: when each word is spoken, as reported by the voice provider (whisper if it
    # reports nothing); whisper: as heard by speech recognition.
    timing_source: Literal["tts", "whisper"]
    # The hook over scene 1: its own font and colour, or the captions font in white.
    hook_font: str | None = Field(default=None, min_length=1)
    hook_color: HexColor | None = None


class SafeZone(_Strict):
    """What the Shorts player covers on a 1080x1920 frame, in px from each edge.

    No hook or caption text goes there. Check a video with `pipeline layout --video N`.
    """

    top: int = Field(ge=0, le=600)  # search, menu
    bottom: int = Field(ge=0, le=900)  # channel, Subscribe, title, sound
    left: int = Field(ge=0, le=300)
    right: int = Field(ge=0, le=400)  # like, dislike, comment, share, remix

    @model_validator(mode="after")
    def _room_for_text(self) -> Self:
        if 1080 - self.left - self.right < 600:
            raise ValueError("left + right leave less than 600 px for text")
        if 1920 - self.top - self.bottom < 800:
            raise ValueError("top + bottom leave less than 800 px for text")
        return self


class QaConfig(_Strict):
    voice_min_match: float = Field(ge=0.5, le=1.0)  # share of script words whisper must hear
    voice_max_redos: int = Field(ge=0, le=5)  # new takes before the video fails
    # Missed stretches are heard again only if at most this share of words is missing.
    voice_relisten_max_missed: float = Field(ge=0.0, le=0.3)
    rejected_takes_max_mb: float = Field(ge=0, le=500)  # per video, oldest go first
    rejected_frames_max_mb: float = Field(default=30, ge=0, le=500)  # the same, for frames


class MusicConfig(_Strict):
    moods: list[str] = Field(min_length=1)  # a library track must share one (assets/music)
    duck_below_voice_db: float = Field(ge=6, le=40)
    # With no fitting track: none (silence under the voice) or drone (generated here, $0,
    # no licence; dark and droning, so for dark series).
    fallback: Literal["none", "drone"] = "none"


class LookConfig(_Strict):
    """How frames look on top of the camera move (pipeline/look.py, code only, $0).

    none: the frames as drawn. vhs: old tape, with its own tint, grain and on-screen text
    in every video, glitches on the cuts and a quiet burst of static on each glitch.
    """

    style: Literal["none", "vhs"] = "none"
    osd: bool = True  # vhs: the camcorder's label, clock and date in the top corners
    glitches: Literal["off", "cuts", "cuts_and_random"] = "cuts_and_random"
    # The static on a glitch sits this many dB under the voice (and ducks under it).
    glitch_sound_below_voice_db: float = Field(default=22, ge=10, le=40)


class AnimationConfig(_Strict):
    """PLANNED, not used by the render yet: which scenes a video model will animate.

    all: every scene. key: the hook and the scenes the script marks is_key (at most 3).
    hook_only: the hook alone. Today every scene is a still with a camera move; the video
    adapter (adapters/video) and the parallax (parallax.py) are built and tested, the render
    does not call them yet. `check-config` says so.
    """

    mode: Literal["all", "key", "hook_only"] = "key"


class DrawnConfig(_Strict):
    """Drawn videos (pipeline/animate, docs/decisions/drawn-renderer.md): the frames are
    drawn in code from a storyboard the script step writes, not by an image model."""

    places: list[str] = Field(default_factory=list)  # the places it may use; empty: all
    max_shot_s: float = Field(default=4.5, ge=2.0, le=8.0)  # the longest line, spoken


_HASHTAG = re.compile(r"^#\w+$")
MAX_SERIES_HASHTAGS = 5


class PackageConfig(_Strict):
    """The upload text the `package` step writes next to the video (runs/<id>/upload.md):
    titles, description, hashtags and a pinned comment, in this series' voice."""

    hashtags: list[str] = Field(default_factory=list)  # always used, before the video's own
    sign_off: str = ""  # the description's last line, e.g. what the channel is
    title_style: str = ""  # how titles sound here, best with an example that worked
    disclose_ai: bool = True  # remind the uploader to mark the video as altered or synthetic

    @field_validator("hashtags")
    @classmethod
    def _clean_hashtags(cls, v: list[str]) -> list[str]:
        if len(v) > MAX_SERIES_HASHTAGS:
            raise ValueError(f"at most {MAX_SERIES_HASHTAGS} series hashtags")
        for tag in v:
            if not _HASHTAG.match(tag):
                raise ValueError(f"hashtag {tag!r}: # and one word, no spaces")
        return v


class SeriesConfig(_Strict):
    id: str
    title: str = Field(min_length=1)
    format: FormatConfig
    script: ScriptConfig
    voice: VoiceConfig
    visual_bible: VisualBible
    captions: CaptionsConfig
    safe_zone: SafeZone
    animation: AnimationConfig = AnimationConfig()
    look: LookConfig = LookConfig()
    music: MusicConfig
    qa: QaConfig
    package: PackageConfig = PackageConfig()
    drawn: DrawnConfig | None = None  # set: the frames are drawn in code from a storyboard

    @field_validator("id")
    @classmethod
    def _kebab_case_id(cls, v: str) -> str:
        if not _SERIES_ID.match(v):
            raise ValueError("id must be kebab-case, e.g. fact-of-day")
        return v

    @model_validator(mode="after")
    def _shots_can_fill_a_video(self) -> Self:
        limit, shots = self.visual_bible.max_shot_repeats, self.visual_bible.shots
        if limit is None:
            return self
        if not shots:
            raise ValueError("visual_bible.max_shot_repeats needs visual_bible.shots")
        if len(shots) * limit < self.format.scenes.max:
            raise ValueError(
                f"{len(shots)} shots used at most {limit} times each cannot frame "
                f"{self.format.scenes.max:g} scenes: add shots or raise max_shot_repeats"
            )
        if len(shots) < 2:
            raise ValueError("with max_shot_repeats, at least two shots (never twice in a row)")
        return self

    @model_validator(mode="after")
    def _captions_match_palette(self) -> Self:
        palette = {c.upper() for c in self.visual_bible.palette}
        if self.captions.highlight_color.upper() not in palette:
            raise ValueError("captions.highlight_color must be one of visual_bible.palette")
        return self


class TopicsFile(_Strict):
    """config/topics/<series>.yaml: stand-in for the `ideas` table until stage 2,
    and the fixed set for comparing script quality across models and prompts."""

    topics: list[str] = Field(min_length=1)

    @field_validator("topics")
    @classmethod
    def _unique_topics(cls, v: list[str]) -> list[str]:
        cleaned = [t.strip() for t in v]
        if any(not t for t in cleaned):
            raise ValueError("topics must not be empty")
        if len({t.lower() for t in cleaned}) != len(cleaned):
            raise ValueError("topics must be unique")
        return cleaned


# --- loading --------------------------------------------------------------------


def _read_yaml(path: Path) -> object:
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError as e:
        raise ConfigError(f"{path}: file not found") from e
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise ConfigError(f"{path}: invalid YAML: {e}") from e


def _validate[M: BaseModel](model: type[M], path: Path) -> M:
    data = _read_yaml(path)
    try:
        return model.model_validate(data)
    except ValidationError as e:
        lines = [
            f"  {'.'.join(str(part) for part in err['loc'])}: {err['msg']}"
            for err in e.errors(include_url=False)
        ]
        raise ConfigError(f"{path}: {len(lines)} error(s)\n" + "\n".join(lines)) from e


def load_channel(config_dir: Path = DEFAULT_CONFIG_DIR) -> ChannelConfig:
    return _validate(ChannelConfig, config_dir / "channel.yaml")


def list_series(config_dir: Path = DEFAULT_CONFIG_DIR) -> list[str]:
    return sorted(p.stem for p in (config_dir / "series").glob("*.yaml"))


def load_series(series_id: str, config_dir: Path = DEFAULT_CONFIG_DIR) -> SeriesConfig:
    path = config_dir / "series" / f"{series_id}.yaml"
    series = _validate(SeriesConfig, path)
    if series.id != series_id:
        raise ConfigError(f"{path}: id is {series.id!r}, but the file name says {series_id!r}")
    return series


def load_topics(series_id: str, config_dir: Path = DEFAULT_CONFIG_DIR) -> list[str]:
    return _validate(TopicsFile, config_dir / "topics" / f"{series_id}.yaml").topics
