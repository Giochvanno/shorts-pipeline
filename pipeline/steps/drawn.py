"""Step `render` for a drawn series: storyboard + voice + captions -> runs/<id>/video.mp4.

Timing works as for photo videos (pipeline/pacing.py): the series' pauses go into the
voice, each shot cuts just before its first word, and the captions move with them. The
frames are drawn in code from the storyboard (pipeline/animate/film.py), in parallel
processes, and piped into FFmpeg with the voice, the music (it drops out where the
storyboard asks for silence), the sounds the story makes, the hook over the first shot and
the captions, where the word each shot highlights stands in red.

The image step draws nothing for a drawn series: everything on screen is made here, $0.
"""

import multiprocessing
import os
import tempfile
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np

from pipeline import pacing
from pipeline.animate import sound
from pipeline.animate import storyboard as sb
from pipeline.animate.canvas import Frame
from pipeline.animate.film import Film, Span, spans
from pipeline.artifacts import file_hash, input_hash, invalidate, is_cached, write_meta
from pipeline.ass import CaptionStyle, build_ass
from pipeline.look import video_seed
from pipeline.media import MediaError, decode_pcm16
from pipeline.music import Track, drone, drone_seed, write_wav
from pipeline.pacing import PACING_VERSION
from pipeline.steps import captions as captions_step
from pipeline.steps import render
from pipeline.steps import storyboard as storyboard_step
from pipeline.steps import voice as voice_step
from pipeline.steps.base import StepContext, StepError, StepResult
from pipeline.steps.captions import CaptionWord, normalize

FPS = render.FPS
# Bump when what a frame looks like or how the sound is made changes, so videos redraw.
DRAWN_VERSION = 1
SCALE = 1.0  # tests draw at a quarter of the size: the same frames, faster
WORKERS = max(1, min(6, (os.cpu_count() or 2) - 1))


def keywords(board: sb.Storyboard) -> frozenset[int]:
    """The index, in the whole narration, of the word each shot highlights."""
    found, first = set(), 0
    for shot in board.shots:
        words = shot.narration.split()
        if shot.highlight is not None:
            wanted = normalize(shot.highlight)
            hit = next((k for k, w in enumerate(words) if normalize(w) == wanted), None)
            if hit is not None:
                found.add(first + hit)
        first += len(words)
    return frozenset(found)


def run(ctx: StepContext) -> StepResult:
    run_dir, output = ctx.run_dir, ctx.run_dir / render.OUTPUT
    board = storyboard_step.load(run_dir)
    spoken, spoken_s = voice_step.voice_file(run_dir)
    words, chunks = captions_step.load(run_dir)
    voice_cfg = ctx.series.voice
    shot_words = [len(shot.narration.split()) for shot in board.shots]
    pauses = pacing.pauses(
        words, shot_words, sentence_s=voice_cfg.sentence_pause_s, scene_s=voice_cfg.scene_pause_s
    )
    words, chunks = pacing.paced_words(words, pauses), pacing.paced_chunks(chunks, pauses)
    tail_s = voice_cfg.end_pause_s
    duration = spoken_s + pacing.total_s(pauses) + tail_s
    weights = [max(n, 1) for n in shot_words]
    counts = pacing.scene_counts(words, shot_words, duration, FPS) or render.frame_counts(
        weights, duration
    )
    shot_spans = spans(counts, FPS)
    hook = board.shots[0].narration
    style, zone = ctx.series.captions, ctx.series.safe_zone
    font = render.font_path(style.font)
    hook_font = render.font_path(style.hook_font) if style.hook_font else None
    hook_color = style.hook_color or "#FFFFFF"
    subtitles = captions_file(words, chunks, ctx, hook, keywords(board))
    seed = video_seed(ctx.series.id, ctx.video_id)
    track = render.library_track(ctx)
    key = input_hash(
        {
            "step": "render",
            "drawn": DRAWN_VERSION,
            "storyboard": board.model_dump(),
            "voice": file_hash(spoken),
            "pauses": [PACING_VERSION, [[p.at_s, p.length_s] for p in pauses], tail_s],
            "counts": counts,
            "subtitles": subtitles,
            "font": file_hash(font),
            "hook_style": [file_hash(hook_font) if hook_font else None, hook_color],
            "zone": zone.model_dump(),
            "seed": seed,
            "scale": SCALE,
            "music": render.music_key(ctx, track, duration),
            "settings": [render.WIDTH, render.HEIGHT, FPS, render.CRF, render.LOUDNESS_LUFS],
        }
    )
    if is_cached(output, key):
        return StepResult(outputs=(output,), cost_usd=0.0, cached=True)

    invalidate(output)
    film = Film(board, shot_spans, fps=FPS, scale=SCALE, seed=seed)
    hits, quiet = film.sounds()
    with tempfile.TemporaryDirectory(prefix="drawn_") as scratch_name:
        scratch = Path(scratch_name)
        voice = (
            pacing.pace_voice(spoken, pauses, scratch / "voice_paced.wav", tail_s=tail_s)
            if pauses or tail_s
            else spoken
        )
        try:
            music, note = music_bed(ctx, track, duration, quiet, scratch)
            effects = sound.write_stereo(sound.track(hits, duration, seed), scratch / "sounds.wav")
            render.encode(
                feed=frames(board, shot_spans, seed, sum(counts)),
                counts=counts,
                voice=voice,
                duration_s=duration,
                hook=hook,
                font=font,
                output=output,
                zone=zone,
                music=music,
                duck_db=ctx.series.music.duck_below_voice_db,
                subtitles=subtitles,
                hook_font=hook_font,
                hook_color=hook_color,
                effects=effects,
                timeout_s=max(600.0, 40 * duration),  # drawing takes longer than encoding
            )
        except MediaError as e:
            raise StepError(f"drawn render failed: {e}", retryable=False) from e

    write_meta(
        output,
        key,
        {
            "width": render.WIDTH,
            "height": render.HEIGHT,
            "fps": FPS,
            "duration_s": round(sum(counts) / FPS, 3),
            "pauses_s": round(pacing.total_s(pauses) + tail_s, 2),
            "scenes": len(board.shots),
            "drawn": True,
            "sounds": len(hits),
            "music": note,
            "cost_usd": 0.0,
        },
    )
    told = f"drawn: {len(board.shots)} shots, {sum(counts)} frames, {len(hits)} sounds"
    return StepResult(outputs=(output,), cost_usd=0.0, cached=False, notes=(told, note))


def captions_file(
    words: Sequence[CaptionWord],
    chunks: Sequence[captions_step.Chunk],
    ctx: StepContext,
    hook: str,
    hit: frozenset[int],
) -> str:
    """The captions as the photo render draws them, but white: only the words the shots
    highlight stand in the highlight colour."""
    style, zone = ctx.series.captions, ctx.series.safe_zone
    return build_ass(
        words,
        chunks,
        CaptionStyle(
            font=style.font,
            size=render.CAPTION_FONT_SIZE,
            color="#FFFFFF",
            highlight=style.highlight_color,
            outline=render.CAPTION_OUTLINE,
            margin_v=zone.bottom + render.TEXT_GAP,
            margin_l=zone.left + render.TEXT_GAP,
            margin_r=zone.right + render.TEXT_GAP,
            width=render.WIDTH,
            height=render.HEIGHT,
        ),
        first_word=len(hook.split()),
        karaoke=False,
        keywords=hit,
    )


def music_bed(
    ctx: StepContext,
    track: Track | None,
    duration_s: float,
    quiet: Sequence[tuple[float, float]],
    scratch: Path,
) -> tuple[Path | None, str]:
    """The music under the voice as one file, silent where the storyboard says so."""
    music = ctx.series.music
    n = round((duration_s + 1.0) * sound.SR)
    if track is not None:
        pcm = np.frombuffer(decode_pcm16(track.path, sample_rate=sound.SR), dtype="<i2")
        if not len(pcm):
            raise StepError(f"music track {track.path.name} decodes to nothing", retryable=False)
        samples = (np.resize(pcm, n) / 32768).astype(np.float32)  # looped to the length
        note = track.note()
    elif music.fallback == "drone":
        samples = drone(duration_s + 1.0, drone_seed(ctx.series.id, ctx.video_id), music.moods)
        note = "music: generated drone ($0, no licence, any platform)"
    else:
        return None, "music: none (no track in assets/music fits the series moods)"
    if quiet:
        note += f", silent {len(quiet)} time(s)"
    return write_wav(sound.hush(samples, quiet), scratch / "music.wav"), note


# ----- frames, drawn in parallel -----

_film: Film | None = None


def _start(board_json: str, bounds: Sequence[tuple[float, float]], seed: int, scale: float) -> None:
    global _film
    board = sb.Storyboard.model_validate_json(board_json)
    _film = Film(board, [Span(a, b) for a, b in bounds], fps=FPS, scale=scale, seed=seed)


def _draw(index: int) -> bytes:
    assert _film is not None
    return _rgb(_film.frame(index))


def _rgb(frame: Frame) -> bytes:
    """A BGR frame as the encoder reads it."""
    return np.ascontiguousarray(frame[:, :, ::-1]).tobytes()


def frames(
    board: sb.Storyboard, shot_spans: Sequence[Span], seed: int, total: int
) -> Iterator[bytes]:
    """Every frame in order as rgb24, drawn by WORKERS processes (one: here, in order)."""
    if WORKERS <= 1:
        film = Film(board, shot_spans, fps=FPS, scale=SCALE, seed=seed)
        for index in range(total):
            yield _rgb(film.frame(index))
        return
    bounds = [(s.start, s.end) for s in shot_spans]
    spawn = multiprocessing.get_context("spawn")  # the same on every OS: no forked state
    with spawn.Pool(
        WORKERS, initializer=_start, initargs=(board.model_dump_json(), bounds, seed, SCALE)
    ) as pool:
        yield from pool.imap(_draw, range(total), chunksize=4)
