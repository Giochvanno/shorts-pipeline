"""Step `render`: frames + voice (+ music) + hook + captions -> runs/<id>/video.mp4, 1080x1920.

Each scene's frame comes just before its first spoken word (the voice's word timings;
the share of words if they cannot place the cuts). The series' pauses go into the voice
first (pipeline/pacing.py), and the captions and cuts move with them. Each frame moves
slowly (Ken Burns, see pipeline/motion.py: generated here and piped into FFmpeg), the hook
drawn over scene 1, word-by-word captions (current word highlighted) from the captions
step, optional music ducked under the voice. The voice is brought to LOUDNESS_LUFS and the music to
duck_db under it, both measured first and scaled linearly; a limiter catches the peaks.

Captions skip the hook's words: the hook is already on screen in large type.

Text stays out of the series' safe zone (what the Shorts player covers). The hook sits
where captions go later, above the bottom zone: frames keep their subject in the upper
two thirds. If the frame review saw scene 1's subject low, the hook goes up top instead.

Text is drawn by FFmpeg, never by the image model. FFmpeg runs in a scratch
folder with the font and text files next to it, so filter arguments only hold
plain relative names: no Windows path escaping ("C\\:/...") anywhere.
"""

import shutil
import tempfile
import textwrap
from collections.abc import Buffer, Callable, Iterable, Iterator, Sequence
from itertools import pairwise
from pathlib import Path
from typing import Literal

from pipeline import motion, pacing
from pipeline import music as music_module
from pipeline.artifacts import (
    file_hash,
    input_hash,
    invalidate,
    is_cached,
    read_meta,
    write_meta,
)
from pipeline.ass import CaptionStyle, build_ass
from pipeline.config import SafeZone
from pipeline.look import (
    LOOK_VERSION,
    Vhs,
    glitch_sound,
    glitch_windows,
    vhs_settings,
    video_seed,
)
from pipeline.media import (
    MediaError,
    check_image,
    has_filter,
    measure_loudness,
    run_ffmpeg,
)
from pipeline.music import (
    DRONE_VERSION,
    MusicError,
    Track,
    choose_track,
    drone,
    drone_seed,
    load_library,
    write_wav,
)
from pipeline.pacing import PACING_VERSION
from pipeline.steps import captions as captions_step
from pipeline.steps import script as script_step
from pipeline.steps import visuals as visuals_step
from pipeline.steps import voice as voice_step
from pipeline.steps.base import StepContext, StepError, StepResult

OUTPUT = "video.mp4"
FONTS_DIR = Path(__file__).resolve().parents[2] / "assets" / "fonts"

WIDTH, HEIGHT, FPS = 1080, 1920, 30
CRF = 20  # visually clean, reasonable size
# Bump when the filter graph or the timing changes, so cached videos are rebuilt.
# 6: scene cuts on the voice's word timings instead of the share of words.
RENDER_VERSION = 6

FrameFilter = Callable[[motion.Image, int], motion.Image]  # (frame, frame number) -> frame

LOUDNESS_LUFS = -14.0  # what YouTube plays at: louder uploads are turned down to it
# The limiter's ceiling, about -2.5 dBFS, applied at 4x the sample rate so it also catches
# the peaks between samples. AAC still adds its own overshoot on top, more at low bitrates:
# video 16 measured +0.8 dB true peak with a plain -1.5 dBFS limiter, video 18 +1.0 dB at
# -2 dBFS oversampled and 160 kb/s. Now -2.5 dBFS and 256 kb/s.
PEAK_LIMIT = 0.75
AUDIO_BITRATE = "256k"
OVERSAMPLE_HZ = 192_000
MAX_GAIN_DB = 30.0  # never amplify a near-silent take into a wall of noise

CAPTION_FONT_SIZE = 96  # readable on a phone; three words still fit one line
CAPTION_OUTLINE = 6
TEXT_GAP = 24  # px between text and the safe zone (outlines included)

HOOK_FONT_SIZE = 84
HOOK_LINE_CHARS = 15  # ~780 px at this size: fits between the side zones (828 px)
HOOK_LINE_SPACING = 1.25

HookPlace = Literal["low", "high"]


def font_path(font_name: str) -> Path:
    """'Montserrat ExtraBold' -> assets/fonts/Montserrat-ExtraBold.ttf"""
    path = FONTS_DIR / f"{font_name.replace(' ', '-')}.ttf"
    if not path.exists():
        raise StepError(f"font {font_name!r} not found at {path}", retryable=False)
    return path


def frame_counts(weights: Sequence[int], total_s: float, fps: int = FPS) -> list[int]:
    """Split the video's frames between scenes by weight (words per scene).

    Boundaries are rounded once, cumulatively, so the counts always add up to
    exactly the video length; every scene gets at least one frame.
    """
    if not weights or any(w <= 0 for w in weights):
        raise ValueError("every scene needs a positive weight")
    total_frames = max(round(total_s * fps), len(weights))
    total_weight = sum(weights)
    bounds = [0]
    acc = 0
    for w in weights:
        acc += w
        bounds.append(round(total_frames * acc / total_weight))
    counts = [b - a for a, b in pairwise(bounds)]
    # Rounding can leave a very short scene with 0 frames: borrow from the longest one.
    for i, count in enumerate(counts):
        if count == 0:
            donor = counts.index(max(counts))
            counts[donor] -= 1
            counts[i] = 1
    return counts


def wrap_hook(text: str) -> list[str]:
    return textwrap.wrap(text.strip(), width=HOOK_LINE_CHARS, break_long_words=False) or [""]


def hook_place(subject_position: str | None) -> HookPlace:
    """Low (where captions go later) unless the review saw scene 1's subject low."""
    return "high" if subject_position == "lower" else "low"


def hook_top(lines: int, place: HookPlace, zone: SafeZone) -> int:
    """y of the hook's first line."""
    if place == "high":
        return zone.top + TEXT_GAP
    return round(HEIGHT - zone.bottom - TEXT_GAP - lines * HOOK_FONT_SIZE * HOOK_LINE_SPACING)


def _video_filters(
    hook_lines: Sequence[str],
    hook_end_s: float,
    *,
    subtitles: bool,
    zone: SafeZone,
    place: HookPlace,
    hook_color: str = "#FFFFFF",
) -> list[str]:
    """Input 0 is the moving picture, already WIDTH x HEIGHT at FPS (piped in)."""
    line_height = HOOK_FONT_SIZE * HOOK_LINE_SPACING
    top = hook_top(len(hook_lines), place, zone)
    text_width = WIDTH - zone.left - zone.right
    draws = ["setsar=1", "format=yuv420p"]
    draws += [
        f"drawtext=fontfile=hook.ttf:textfile=hook_{n}.txt:expansion=none"
        f":fontsize={HOOK_FONT_SIZE}:fontcolor=0x{hook_color[1:]}:borderw=6"
        ":bordercolor=black@0.85"
        f":x={zone.left}+({text_width}-text_w)/2:y={top + n * line_height:.0f}"
        f":enable='lt(t,{hook_end_s:.3f})'"
        for n in range(len(hook_lines))
    ]
    if subtitles:
        # libass loads every file in fontsdir as a font: keep only the font in there.
        draws.append("ass=captions.ass:fontsdir=fonts")
    return ["[0:v]" + ",".join(draws) + "[vout]"]


def gain_db(measured_lufs: float | None, target_lufs: float) -> float:
    """Linear gain that brings a measured file to the target; 0 for silence."""
    if measured_lufs is None:
        return 0.0
    return max(-MAX_GAIN_DB, min(MAX_GAIN_DB, target_lufs - measured_lufs))


# Music and glitch static duck further while the voice speaks: about 10 dB at speech level,
# back up in the pauses. The voice always stays on top, whatever a track does.
DUCK = "sidechaincompress=threshold=0.03:ratio=6:attack=15:release=350"


def _audio_filters(
    voice_input: int,
    beds: Sequence[tuple[int, float]],
    *,
    voice_gain_db: float,
    over: Sequence[tuple[int, float]] = (),
) -> list[str]:
    """`beds`: (input, gain dB) of what plays under the voice (music, glitch static).
    `over`: the same for sounds that are never ducked (a drawn video's knocks and stings)."""
    stereo = "aformat=sample_rates=48000:channel_layouts=stereo"
    limiter = f"aresample={OVERSAMPLE_HZ},alimiter=limit={PEAK_LIMIT}:level=false,aresample=48000"
    voice = f"[{voice_input}:a]{stereo},volume={voice_gain_db:.2f}dB"
    extra = [
        f"[{index}:a]{stereo},volume={gain:.2f}dB[over{k}]" for k, (index, gain) in enumerate(over)
    ]
    tops = "".join(f"[over{k}]" for k in range(len(over)))
    mix = "amix=inputs={n}:duration=first:dropout_transition=0:normalize=0"
    if not beds:
        if not over:
            return [f"{voice},{limiter}[aout]"]
        return [
            f"{voice}[voice]",
            *extra,
            f"[voice]{tops}{mix.format(n=1 + len(over))},{limiter}[aout]",
        ]
    graph = [f"{voice},asplit=2[voice][key]"]
    labels = []
    for k, (index, gain) in enumerate(beds):
        graph.append(f"[{index}:a]{stereo},volume={gain:.2f}dB[bed{k}]")
        labels.append(f"[bed{k}]")
    bed = labels[0]
    if len(labels) > 1:
        graph.append(
            f"{''.join(labels)}amix=inputs={len(labels)}:duration=longest"
            ":dropout_transition=0:normalize=0[beds]"
        )
        bed = "[beds]"
    graph.append(f"{bed}[key]{DUCK}[ducked]")
    graph += extra
    graph.append(f"[voice][ducked]{tops}{mix.format(n=2 + len(over))},{limiter}[aout]")
    return graph


def render_video(
    *,
    frames: Sequence[Path],
    scene_weights: Sequence[int],
    voice: Path,
    duration_s: float,
    hook: str,
    font: Path,
    output: Path,
    zone: SafeZone,
    hook_at: HookPlace = "low",
    music: Path | None = None,
    duck_db: float = 18.0,
    subtitles: str | None = None,
    hook_font: Path | None = None,
    hook_color: str = "#FFFFFF",
    frame_filter: FrameFilter | None = None,
    sfx: Path | None = None,
    sfx_db: float = 22.0,
    scene_counts: Sequence[int] | None = None,
) -> None:
    """Pure FFmpeg assembly; knows nothing about steps or caching.

    `subtitles` is the text of an ASS file (see pipeline/ass.py). The hook is drawn in
    `hook_font` (the captions font when None) and `hook_color`. `frame_filter` changes
    each moving frame (a look); `sfx` plays `sfx_db` under the voice (glitch static).
    `scene_counts` (frames per scene) replaces timing by `scene_weights`.
    """
    _need_libass(subtitles)
    if len(frames) != len(scene_weights):
        raise ValueError("one frame per scene is required")
    counts = list(scene_counts) if scene_counts else frame_counts(scene_weights, duration_s)
    if len(counts) != len(frames):
        raise ValueError("one frame count per scene is required")
    stills = [motion.load_still(frame) for frame in frames]  # fail before FFmpeg starts
    encode(
        feed=_moving_frames(stills, counts, frame_filter),
        counts=counts,
        voice=voice,
        duration_s=duration_s,
        hook=hook,
        font=font,
        output=output,
        zone=zone,
        hook_at=hook_at,
        music=music,
        duck_db=duck_db,
        subtitles=subtitles,
        hook_font=hook_font,
        hook_color=hook_color,
        sfx=sfx,
        sfx_db=sfx_db,
        # Moving frames cost more to draw and encode than stills: a 45 s Short takes
        # well under a minute on a desktop; 8x its length is a generous backstop.
        timeout_s=max(120.0, 8 * duration_s),
    )


def _need_libass(subtitles: str | None) -> None:
    if subtitles is not None and not has_filter("ass"):
        raise MediaError(
            "this FFmpeg has no libass (the `ass` filter) for captions: install a full build"
            " (on Windows: the 'full' build from gyan.dev)"
        )


def encode(
    *,
    feed: Iterable[Buffer],
    counts: Sequence[int],
    voice: Path,
    duration_s: float,
    hook: str,
    font: Path,
    output: Path,
    zone: SafeZone,
    hook_at: HookPlace = "low",
    music: Path | None = None,
    duck_db: float = 18.0,
    subtitles: str | None = None,
    hook_font: Path | None = None,
    hook_color: str = "#FFFFFF",
    sfx: Path | None = None,
    sfx_db: float = 22.0,
    effects: Path | None = None,
    timeout_s: float = 600.0,
) -> None:
    """Frames already drawn (`feed`: WIDTH x HEIGHT rgb24, one per item, counts per scene)
    + voice, music, sounds, hook and captions -> the video. `effects` plays at its own level,
    never ducked under the voice (a drawn video's knocks and stings)."""
    _need_libass(subtitles)
    hook_lines = wrap_hook(hook)
    voice_level = measure_loudness(voice)
    voice_gain = gain_db(voice_level.integrated_lufs if voice_level else None, LOUDNESS_LUFS)
    music_gain = -duck_db  # an unmeasurable track keeps its own level, ducked
    if music is not None and (music_level := measure_loudness(music)) is not None:
        music_gain = gain_db(music_level.integrated_lufs, LOUDNESS_LUFS - duck_db)
    sfx_level = measure_loudness(sfx) if sfx is not None else None  # None: nothing to hear

    args = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}"]
    args += ["-framerate", str(FPS), "-i", "-"]
    voice_input = 1
    args += ["-i", str(voice.resolve())]
    beds: list[tuple[int, float]] = []
    if music is not None:
        beds.append((voice_input + 1 + len(beds), music_gain))
        args += ["-stream_loop", "-1", "-i", str(music.resolve())]
    if sfx is not None and sfx_level is not None:
        sfx_gain = gain_db(sfx_level.integrated_lufs, LOUDNESS_LUFS - sfx_db)
        beds.append((voice_input + 1 + len(beds), sfx_gain))
        args += ["-i", str(sfx.resolve())]
    over: list[tuple[int, float]] = []
    if effects is not None:
        over.append((voice_input + 1 + len(beds), 0.0))
        args += ["-i", str(effects.resolve())]

    graph = _video_filters(
        hook_lines,
        counts[0] / FPS,
        subtitles=bool(subtitles),
        zone=zone,
        place=hook_at,
        hook_color=hook_color,
    )
    graph += _audio_filters(voice_input, beds, voice_gain_db=voice_gain, over=over)
    tmp = output.with_name(output.stem + ".tmp" + output.suffix)  # FFmpeg needs the .mp4 suffix
    args += [
        "-filter_complex", ";".join(graph),
        "-map", "[vout]", "-map", "[aout]",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", str(CRF),
        "-pix_fmt", "yuv420p", "-r", str(FPS),
        "-c:a", "aac", "-b:a", AUDIO_BITRATE, "-ar", "48000",
        "-t", f"{sum(counts) / FPS:.6f}",
        "-movflags", "+faststart",
        str(tmp.resolve()),
    ]  # fmt: skip

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="render_") as scratch_name:
        scratch = Path(scratch_name)
        (scratch / "fonts").mkdir()
        shutil.copyfile(font, scratch / "fonts" / "font.ttf")
        shutil.copyfile(hook_font or font, scratch / "hook.ttf")  # outside fonts/: libass
        if subtitles is not None:
            (scratch / "captions.ass").write_text(subtitles, encoding="utf-8")
        for n, line in enumerate(hook_lines):
            (scratch / f"hook_{n}.txt").write_text(line, encoding="utf-8")
        try:
            run_ffmpeg(args, cwd=scratch, timeout_s=timeout_s, feed=feed)
        except MediaError:
            tmp.unlink(missing_ok=True)
            raise
    tmp.replace(output)


def _moving_frames(
    stills: Sequence[motion.Image], counts: Sequence[int], frame_filter: FrameFilter | None
) -> Iterator[memoryview]:
    """Every frame of the video in order, one at a time (never all in memory)."""
    n = 0
    for scene, (still, count) in enumerate(zip(stills, counts, strict=True)):
        for frame in motion.scene_frames(still, motion.move_for(scene), count, WIDTH, HEIGHT):
            yield memoryview(frame_filter(frame, n) if frame_filter else frame)
            n += 1


def run(ctx: StepContext) -> StepResult:
    if ctx.series.drawn is not None:  # every frame drawn in code from the storyboard
        from pipeline.steps import drawn  # here, not at the top: it builds on this module

        return drawn.run(ctx)
    scenes = script_step.load(ctx.run_dir).scenes
    frames = visuals_step.frame_paths(ctx.run_dir, len(scenes))
    spoken, spoken_s = voice_step.voice_file(ctx.run_dir)
    font = font_path(ctx.series.captions.font)
    hook_font = font_path(ctx.series.captions.hook_font) if ctx.series.captions.hook_font else None
    hook_color = ctx.series.captions.hook_color or "#FFFFFF"
    track = library_track(ctx)
    weights = [max(len(s.narration.split()), 1) for s in scenes]
    scene_words = [len(s.narration.split()) for s in scenes]
    hook = scenes[0].narration
    output = ctx.run_dir / OUTPUT
    words, chunks = captions_step.load(ctx.run_dir)
    voice_cfg = ctx.series.voice
    pauses = pacing.pauses(
        words,
        scene_words,
        sentence_s=voice_cfg.sentence_pause_s,
        scene_s=voice_cfg.scene_pause_s,
    )
    words, chunks = pacing.paced_words(words, pauses), pacing.paced_chunks(chunks, pauses)
    tail_s = voice_cfg.end_pause_s
    duration = spoken_s + pacing.total_s(pauses) + tail_s
    counts = pacing.scene_counts(words, scene_words, duration, FPS) or frame_counts(
        weights, duration
    )
    style = ctx.series.captions
    zone = ctx.series.safe_zone
    place = hook_place(_subject_position(frames[0]))
    subtitles = build_ass(
        words,
        chunks,
        CaptionStyle(
            font=style.font,
            size=CAPTION_FONT_SIZE,
            color="#FFFFFF",
            highlight=style.highlight_color,
            outline=CAPTION_OUTLINE,
            margin_v=zone.bottom + TEXT_GAP,
            margin_l=zone.left + TEXT_GAP,
            margin_r=zone.right + TEXT_GAP,
            width=WIDTH,
            height=HEIGHT,
        ),
        first_word=len(hook.split()),
    )

    key = input_hash(
        {
            "step": "render",
            "version": RENDER_VERSION,
            "frames": [file_hash(f) for f in frames],
            "voice": file_hash(spoken),
            "pauses": [PACING_VERSION, [[p.at_s, p.length_s] for p in pauses], tail_s],
            "font": file_hash(font),
            "weights": weights,
            "counts": counts,
            "hook": hook,
            "hook_at": place,
            "zone": zone.model_dump(),
            "subtitles": subtitles,  # holds every caption time, word and style value
            "duration_s": duration,
            "settings": [
                WIDTH,
                HEIGHT,
                FPS,
                CRF,
                LOUDNESS_LUFS,
                PEAK_LIMIT,
                OVERSAMPLE_HZ,
                AUDIO_BITRATE,
            ],
            "motion": [motion.ZOOM, motion.SIDE_DRIFT, motion.UP_DRIFT],
            "hook_style": [file_hash(hook_font) if hook_font else None, hook_color],
            "music": music_key(ctx, track, duration),
            "look": _look_key(ctx),
        }
    )
    if is_cached(output, key):
        return StepResult(outputs=(output,), cost_usd=0.0, cached=True)

    invalidate(output)
    with tempfile.TemporaryDirectory(prefix="music_") as music_dir:
        voice = (
            pacing.pace_voice(spoken, pauses, Path(music_dir) / "voice_paced.wav", tail_s=tail_s)
            if pauses or tail_s
            else spoken
        )
        music, note = _music_file(ctx, track, duration, Path(music_dir))
        frame_filter, sfx, look_note = _look(ctx, counts, Path(music_dir))
        try:
            for frame in frames:
                check_image(frame)
            render_video(
                frames=frames,
                scene_weights=weights,
                voice=voice,
                duration_s=duration,
                hook=hook,
                font=font,
                output=output,
                zone=zone,
                hook_at=place,
                music=music,
                duck_db=ctx.series.music.duck_below_voice_db,
                subtitles=subtitles,
                hook_font=hook_font,
                hook_color=hook_color,
                frame_filter=frame_filter,
                sfx=sfx,
                sfx_db=ctx.series.look.glitch_sound_below_voice_db,
                scene_counts=counts,
            )
        except MediaError as e:
            # FFmpeg errors are deterministic for the same inputs: retrying will not help.
            raise StepError(f"render failed: {e}", retryable=False) from e

    write_meta(
        output,
        key,
        {
            "width": WIDTH,
            "height": HEIGHT,
            "fps": FPS,
            "duration_s": round(sum(counts) / FPS, 3),
            "pauses_s": round(pacing.total_s(pauses) + tail_s, 2),
            "scenes": len(scenes),
            "hook_at": place,
            "music": note,
            "look": look_note,
            "cost_usd": 0.0,
        },
    )
    notes = (note,) if look_note is None else (note, look_note)
    return StepResult(outputs=(output,), cost_usd=0.0, cached=False, notes=notes)


def _look_key(ctx: StepContext) -> object:
    look = ctx.series.look
    if look.style == "none":
        return None
    return [LOOK_VERSION, look.model_dump(), video_seed(ctx.series.id, ctx.video_id)]


def _look(
    ctx: StepContext, counts: Sequence[int], scratch: Path
) -> tuple[FrameFilter | None, Path | None, str | None]:
    """The frame filter, the glitch static file and the line describing them."""
    look = ctx.series.look
    if look.style == "none":
        return None, None, None
    seed = video_seed(ctx.series.id, ctx.video_id)
    settings = vhs_settings(seed, HEIGHT)
    windows = glitch_windows(counts, FPS, seed, look.glitches)
    vhs = Vhs(
        settings,
        width=WIDTH,
        height=HEIGHT,
        fps=FPS,
        zone=ctx.series.safe_zone,
        windows=windows,
        seed=seed,
        osd=look.osd,
        osd_from_frame=counts[0],  # after the hook, which may sit up top
    )
    sfx = None
    if windows:
        sfx = write_wav(glitch_sound(windows, FPS, sum(counts), seed), scratch / "glitch.wav")
    osd = f", {settings.label} {settings.date}" if look.osd else ""
    return vhs, sfx, f"look: vhs{osd}, {len(windows)} glitches"


def library_track(ctx: StepContext) -> Track | None:
    try:
        library = load_library(music_module.MUSIC_DIR)
    except MusicError as e:
        raise StepError(f"music library: {e}", retryable=False) from e
    return choose_track(library, ctx.series.music.moods, ctx.video_id)


def music_key(ctx: StepContext, track: Track | None, duration_s: float) -> object:
    """What the music depends on: the track's bytes, or everything the drone is made of."""
    music = ctx.series.music
    if track is not None:
        return ["track", file_hash(track.path), music.duck_below_voice_db]
    if music.fallback == "drone":
        seed = drone_seed(ctx.series.id, ctx.video_id)
        return ["drone", DRONE_VERSION, seed, music.moods, duration_s, music.duck_below_voice_db]
    return None


def _music_file(
    ctx: StepContext, track: Track | None, duration_s: float, scratch: Path
) -> tuple[Path | None, str]:
    """The file to mix under the voice, and the line that tells the user what it is."""
    music = ctx.series.music
    if track is not None:
        return track.path, track.note()
    if music.fallback == "drone":
        seed = drone_seed(ctx.series.id, ctx.video_id)
        path = write_wav(drone(duration_s + 1.0, seed, music.moods), scratch / "drone.wav")
        return path, "music: generated drone ($0, no licence, any platform)"
    return None, "music: none (no track in assets/music fits the series moods)"


def _subject_position(frame: Path) -> str | None:
    """Where the frame review saw the subject; None if the frame was not reviewed."""
    review = (read_meta(frame) or {}).get("review")
    return review.get("subject_position") if isinstance(review, dict) else None


def control_frame(video: Path, output: Path, zone: SafeZone, at_s: Sequence[float]) -> None:
    """Frames of the video at these times, side by side at half size, with what the
    Shorts player covers shaded red: text inside red would be hidden on a phone."""
    middle = HEIGHT - zone.top - zone.bottom
    boxes = [
        (0, 0, WIDTH, zone.top),
        (0, HEIGHT - zone.bottom, WIDTH, zone.bottom),
        (0, zone.top, zone.left, middle),
        (WIDTH - zone.right, zone.top, zone.right, middle),
    ]
    shade = ",".join(
        f"drawbox=x={x}:y={y}:w={w}:h={h}:color=red@0.3:t=fill"
        for x, y, w, h in boxes
        if w > 0 and h > 0
    )
    args: list[str] = []
    for at in at_s:
        args += ["-ss", f"{at:.3f}", "-i", str(video.resolve())]
    half = f"scale={WIDTH // 2}:{HEIGHT // 2}"
    graph = [f"[{i}:v]{shade + ',' if shade else ''}{half}[f{i}]" for i in range(len(at_s))]
    if len(at_s) > 1:
        graph.append("".join(f"[f{i}]" for i in range(len(at_s))) + f"hstack={len(at_s)}[out]")
    else:
        graph.append("[f0]null[out]")
    args += [
        "-filter_complex", ";".join(graph), "-map", "[out]",
        "-frames:v", "1", "-update", "1", str(output.resolve()),
    ]  # fmt: skip
    output.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(args, timeout_s=60)
