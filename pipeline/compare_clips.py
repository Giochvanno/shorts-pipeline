"""Animate the scenes of finished videos with video models, next to the free parallax.

    uv run python -m pipeline.compare_clips --videos 10 12
        The plan and its price. Writes the motion asked of each scene to motion.json
        (one claude -p call per video, subscription credit): read it, edit it if needed.
    uv run python -m pipeline.compare_clips --videos 10 12 --pay
        Starts a job for every scene with every model in models.video.fal_models (or
        --models), waits for the clips, has Claude review each one, writes the report.
        A second run pays only for what is missing: started jobs are polled, never
        started again.

    --frames 10=compare-style3/google__nano-banana-2.1 takes video 10's frames from that
    folder (its own are FLUX.1 [dev], drawn before the image model was chosen).

Written to runs/compare-clips/:
    motion.json                 the motion asked of each scene (edit before --pay)
    jobs/<model>/v10_s01.json   a started job, saved before waiting
    clips/<model>/v10_s01.mp4   the clips, each with a .json (job, seconds, review);
                                clips/parallax/ the free 2.5D parallax of the same frame
    view/v10.mp4                each video's scenes: parallax | models, side by side
    grid.png                    the middle frame of every clip: rows models, columns scenes
    report.md                   defects, cost per video with defects, seed, tables to fill
    results.json                every clip with its numbers

Money: --max-usd (default $8) bounds the whole experiment: every job ever started here
counts, not only this run's. Each job is also checked against the month's budget and
recorded in the ledger when it starts (no video: an experiment). No retries: a clip the
review turns down counts as a defect, and the report prices retries from the defect rate.
Seed check: one scene goes to every model twice with the same seed. With a seed the same
clip should come back; without one the second clip shows what a retry gives.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

import cv2
import numpy as np

from pipeline import parallax
from pipeline.adapters.errors import PermanentAdapterError, TransientAdapterError
from pipeline.adapters.images.fal import API_KEY_ENV as FAL_KEY_ENV
from pipeline.adapters.llm import LlmClient, LlmRequest
from pipeline.adapters.llm.claude_cli import ClaudeCliLlm
from pipeline.adapters.registry import fal_video
from pipeline.adapters.video import ClipFailed, ClipJob, ClipRequest, ClipResult, VideoClient
from pipeline.adapters.vision import ClipCheckRequest, ClipReviewer, media_type_of
from pipeline.adapters.vision.claude_cli import ClaudeCliReviewer
from pipeline.config import ChannelConfig, load_channel, load_series
from pipeline.costs import BudgetExceeded, Ledger, MeteredVideo
from pipeline.env import load_env
from pipeline.media import MediaError, find_tool, probe
from pipeline.state import StateStore, UnknownVideoError
from pipeline.steps import script as script_step
from pipeline.steps import visuals
from pipeline.steps.base import StepError

DB_NAME = "pipeline.db"
OUT_DIR = "compare-clips"
PARALLAX = "parallax"
DEFAULT_MAX_USD = 8.00
PARALLAX_S = 5.0
POLL_EVERY_S = 15.0
KEY_CLIPS = 4  # the "key" mode: the hook and up to 3 key scenes
SAME_CLIP_MAX_DIFF = 8  # of 255, per pixel: what still counts as the same clip
STEP = "compare_clips"

ClientFactory = Callable[[str], VideoClient]


# --- scenes and their motion ------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Scene:
    video: int
    index: int  # 0-based
    frame: Path
    visual: str
    review: str  # what the scene shows, with its light (as for the frame review)
    seed: int  # the video's
    motion: str = ""

    @property
    def key(self) -> str:
        return f"v{self.video}_s{self.index + 1:02d}"


MOTION_SYSTEM = (
    "You direct short animated clips made from still frames for a short-video"
    " channel. Each clip starts on the given frame and lasts about five seconds."
)
MOTION_PROMPT = """\
Write the motion for each scene below: one sentence, under 30 words, with
- one gentle, physically plausible action of the main subject or of the scene (water flows,
  leaves sway, the animal turns its head, steam rises), and
- one slow camera move (push-in, pan, tilt) or a still camera. The camera stays inside
  what the frame shows: it never pulls back or turns to reveal what is outside it, since
  the video model would have to invent that.
Describe only what is there and what moves. Never mention letters, signs or anything absent.

Scenes:
{scenes}

Answer with JSON only: {{"motions": ["...", "..."]}} with exactly {count} entries, in order."""


def motion_request(video: int, narrations: Sequence[str], visuals_: Sequence[str]) -> LlmRequest:
    lines = "\n".join(
        f"{n}. Narration: {text}\n   Frame: {visual}"
        for n, (text, visual) in enumerate(zip(narrations, visuals_, strict=True), start=1)
    )
    return LlmRequest(
        task="motion",
        system=MOTION_SYSTEM,
        prompt=MOTION_PROMPT.format(scenes=lines, count=len(narrations)),
        max_tokens=1500,
        tags={"video": str(video), "count": str(len(narrations))},
    )


def parse_motions(text: str, count: int) -> list[str]:
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    try:
        data = json.loads(match.group(0)) if match else None
    except json.JSONDecodeError:
        data = None
    motions = data.get("motions") if isinstance(data, dict) else None
    if (
        not isinstance(motions, list)
        or len(motions) != count
        or not all(isinstance(m, str) and m.strip() for m in motions)
    ):
        raise ValueError(f"the motion answer is not {count} sentences in JSON")
    return [m.strip() for m in motions]


def clip_prompt(scene: Scene) -> str:
    """What a video model gets: the motion first, then what the frame shows."""
    picture = scene.visual.rstrip(".")
    return f"{scene.motion} The picture: {picture}. Keep the style, colours and light of the image."


# --- files ------------------------------------------------------------------------------


def _read(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return data if isinstance(data, dict) else {}


def _write(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


@dataclass(slots=True)
class Item:
    """One clip of the experiment: a model (or the parallax) on a scene."""

    model: str
    scene: Scene
    repeat: bool = False  # the seed check's second clip
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.scene.key + ("_repeat" if self.repeat else "")

    def clip(self, out: Path) -> Path:
        return out / "clips" / self.model / f"{self.name}.mp4"

    def info(self, out: Path) -> Path:
        return out / "clips" / self.model / f"{self.name}.json"

    def job_file(self, out: Path) -> Path:
        return out / "jobs" / self.model / f"{self.name}.json"

    def finished(self, out: Path) -> bool:
        return self.clip(out).exists() or bool(_read(self.info(out)).get("error"))


# --- the steps of a run -----------------------------------------------------------------


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def committed_usd(out: Path) -> float:
    """What every job started in this experiment costs, this run's and earlier ones."""
    return round(
        sum(float(_read(p).get("cost_usd", 0)) for p in (out / "jobs").glob("*/*.json")), 6
    )


def make_parallax(
    items: Sequence[Item], out: Path, depth: parallax.DepthEstimator, seconds: float
) -> int:
    made = 0
    for item in items:
        if item.clip(out).exists():
            continue
        started = time.monotonic()
        item.clip(out).parent.mkdir(parents=True, exist_ok=True)
        item.clip(out).write_bytes(
            parallax.parallax_clip(item.scene.frame.read_bytes(), depth, seconds)
        )
        _write(
            item.info(out),
            {"model": PARALLAX, "seconds": round(time.monotonic() - started, 1), "cost_usd": 0},
        )
        made += 1
    return made


def submit(
    items: Sequence[Item],
    out: Path,
    clients: dict[str, VideoClient],
    lengths: dict[str, int],
    ledger: Ledger,
    report: TextIO,
) -> None:
    with ledger.scope(None, STEP):
        for item in items:
            if item.job_file(out).exists() or item.finished(out):
                continue
            client = clients[item.model]
            scene = item.scene
            request = ClipRequest(
                image=scene.frame.read_bytes(),
                media_type=media_type_of(scene.frame.read_bytes()),
                prompt=clip_prompt(scene),
                duration_s=lengths[item.model],
                seed=scene.seed,
            )
            try:
                job = MeteredVideo(client, ledger).submit(request)
            except BudgetExceeded as e:
                report.write(f"  stopped starting jobs: {e}\n")
                return
            except (TransientAdapterError, PermanentAdapterError) as e:
                report.write(f"  {item.model} {item.name}: not started ({e})\n")
                continue
            _write(item.job_file(out), {**asdict(job), "submitted_at": _now()})
            report.write(f"  {item.model} {item.name}: started (${job.cost_usd:.3f})\n")


def _probe_bytes(video: bytes, folder: Path) -> None:
    """A download that is not a playable video is a hiccup: the job is polled again."""
    folder.mkdir(parents=True, exist_ok=True)
    check = folder / "check.mp4"
    check.write_bytes(video)
    try:
        info = probe(check)
    except MediaError as e:
        raise TransientAdapterError(f"the clip is not playable: {e}") from e
    finally:
        check.unlink(missing_ok=True)
    if not info.width or info.duration_s <= 0:
        raise TransientAdapterError("the clip has no picture")


def wait(
    items: Sequence[Item],
    out: Path,
    clients: dict[str, VideoClient],
    report: TextIO,
    *,
    wait_s: float,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Poll started jobs until they are all done or the wait is over; the clips left are
    polled by the next run. Returns how many are still waiting."""
    deadline = time.monotonic() + wait_s
    while True:
        waiting = [i for i in items if i.job_file(out).exists() and not i.finished(out)]
        for item in waiting:
            saved = _read(item.job_file(out))
            job = ClipJob(**{k: v for k, v in saved.items() if k != "submitted_at"})
            try:
                result = clients[item.model].poll(job)
                if result is not None:
                    _probe_bytes(result.video, out / "scratch")
            except TransientAdapterError as e:
                report.write(f"  {item.model} {item.name}: hiccup, polled again later ({e})\n")
                continue
            except PermanentAdapterError as e:  # the key or the balance: a human acts
                report.write(f"  stopped waiting: {e}\n")
                return sum(1 for i in items if i.job_file(out).exists() and not i.finished(out))
            except ClipFailed as e:
                _write(item.info(out), {"model": item.model, "error": str(e), **_job_info(saved)})
                report.write(f"  {item.model} {item.name}: failed ({e})\n")
                continue
            if result is not None:
                _save_clip(item, out, result, saved)
                report.write(f"  {item.model} {item.name}: done\n")
        left = sum(1 for i in items if i.job_file(out).exists() and not i.finished(out))
        if left == 0 or time.monotonic() >= deadline:
            return left
        sleep(POLL_EVERY_S)


def _job_info(saved: dict[str, Any]) -> dict[str, Any]:
    return {"job": saved.get("id"), "cost_usd": saved.get("cost_usd", 0)}


def _save_clip(item: Item, out: Path, result: ClipResult, saved: dict[str, Any]) -> None:
    item.clip(out).parent.mkdir(parents=True, exist_ok=True)
    item.clip(out).write_bytes(result.video)
    started = saved.get("submitted_at")
    seconds = (
        round((datetime.now(UTC) - datetime.fromisoformat(started)).total_seconds(), 1)
        if isinstance(started, str)
        else None
    )
    _write(
        item.info(out),
        {
            "model": item.model,
            **_job_info(saved),
            "seconds": seconds,  # from start to the clip on disk, queue and polling included
            "seed": result.seed,
            "width": result.width,
            "height": result.height,
            "duration_s": result.duration_s,
            "licence": result.licence,
        },
    )


def frames_of(
    clip: Path,
    shares: Sequence[float] = (0.1, 0.5, 0.9),
    width: int = 432,
    length: float | None = None,
) -> list[bytes]:
    """JPEG frames at these shares of the clip's length (read from the file if not given).
    One FFmpeg process: an input per frame, each seeked on its own."""
    length = length or probe(clip).duration_s
    with tempfile.TemporaryDirectory() as scratch:
        inputs = [a for share in shares for a in ("-ss", f"{share * length:.3f}", "-i", str(clip))]
        outputs = [
            a
            for n in range(len(shares))
            for a in (
                "-map", f"{n}:v", "-frames:v", "1", "-vf", f"scale={width}:-2", "-q:v", "3",
                str(Path(scratch) / f"{n}.jpg"),
            )
        ]  # fmt: skip
        command = [find_tool("ffmpeg"), "-v", "error", "-y", *inputs, *outputs]
        subprocess.run(command, capture_output=True, timeout=60, check=False)
        taken = [Path(scratch) / f"{n}.jpg" for n in range(len(shares))]
        if not all(t.exists() and t.stat().st_size for t in taken):
            raise MediaError(f"could not take frames from {clip.name}")
        return [t.read_bytes() for t in taken]


def review(
    items: Sequence[Item], out: Path, reviewer: ClipReviewer, style: str, report: TextIO
) -> None:
    for item in items:
        info = _read(item.info(out))
        if not item.clip(out).exists() or "review" in info:
            continue
        scene = item.scene
        request = ClipCheckRequest(
            first_frame=scene.frame.read_bytes(),
            first_type=media_type_of(scene.frame.read_bytes()),
            frames=tuple(frames_of(item.clip(out), length=info.get("duration_s"))),
            frames_type="image/jpeg",
            scene=scene.review,
            motion=scene.motion,
            style=style,
        )
        try:
            verdict = reviewer.review_clip(request)
        except (TransientAdapterError, PermanentAdapterError) as e:
            report.write(f"  {item.model} {item.name}: not reviewed ({e})\n")
            continue
        info["review"] = {
            "accepted": verdict.accepted,
            "reasons": verdict.reasons(),
            "problems": verdict.problems(),
            "motion_seen": verdict.motion_seen,
            "motion_done": verdict.motion_done,
            "cost_usd": verdict.cost_usd,
        }
        _write(item.info(out), info)


def same_clip(a: Path, b: Path) -> tuple[bool, int]:
    """(same, largest pixel difference) over three small grey frames of each clip."""
    worst = 0
    for frame_a, frame_b in zip(frames_of(a, width=90), frames_of(b, width=90), strict=True):
        grey_a = cv2.imdecode(np.frombuffer(frame_a, np.uint8), cv2.IMREAD_GRAYSCALE)
        grey_b = cv2.imdecode(np.frombuffer(frame_b, np.uint8), cv2.IMREAD_GRAYSCALE)
        if grey_a is None or grey_b is None or grey_a.shape != grey_b.shape:
            return False, 255
        diff = cv2.absdiff(grey_a, grey_b)
        worst = max(worst, int(np.percentile(diff, 99)))  # JPEG noise aside
    return worst <= SAME_CLIP_MAX_DIFF, worst


# --- viewing ----------------------------------------------------------------------------


def build_views(scenes: Sequence[Scene], columns: Sequence[str], out: Path) -> list[Path]:
    """Per video: its scenes one after another, the columns side by side at 360x640."""
    made: list[Path] = []
    for video in sorted({s.video for s in scenes}):
        parts: list[Path] = []
        for scene in (s for s in scenes if s.video == video):
            clips = [out / "clips" / c / f"{scene.key}.mp4" for c in columns]
            present = [c for c in clips if c.exists()]
            if not present:
                continue
            part = out / "scratch" / f"{scene.key}.mp4"
            part.parent.mkdir(parents=True, exist_ok=True)
            if _up_to_date(part, present):
                parts.append(part)
                continue
            inputs = [arg for clip in present for arg in ("-i", str(clip))]
            scaled = "".join(
                f"[{n}:v]scale=360:640,setsar=1,fps=24,tpad=stop_mode=clone:stop_duration=6,"
                f"trim=duration=6[c{n}];"
                for n in range(len(present))
            )
            stack = "".join(f"[c{n}]" for n in range(len(present)))
            graph = scaled + (
                f"{stack}hstack=inputs={len(present)}[v]" if len(present) > 1 else "[c0]null[v]"
            )
            subprocess.run(
                [find_tool("ffmpeg"), "-v", "error", "-y", *inputs, "-filter_complex", graph,
                 "-map", "[v]", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                 "-pix_fmt", "yuv420p", str(part)],
                check=True, timeout=300,
            )  # fmt: skip
            parts.append(part)
        if not parts:
            continue
        view = out / "view" / f"v{video}.mp4"
        if _up_to_date(view, parts):
            made.append(view)
            continue
        listing = out / "scratch" / f"v{video}.txt"
        listing.write_text(
            "".join(f"file '{p.resolve().as_posix()}'\n" for p in parts), encoding="utf-8"
        )
        view.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [find_tool("ffmpeg"), "-v", "error", "-y", "-f", "concat", "-safe", "0",
             "-i", str(listing), "-c", "copy", str(view)],
            check=True, timeout=300,
        )  # fmt: skip
        made.append(view)
    return made


def _up_to_date(made: Path, sources: Sequence[Path]) -> bool:
    """Made after every one of its sources: no need to make it again."""
    return made.exists() and all(made.stat().st_mtime_ns >= s.stat().st_mtime_ns for s in sources)


def build_grid(
    scenes: Sequence[Scene], columns: Sequence[str], labels: Sequence[str], out: Path
) -> Path:
    """Rows: parallax and the models; columns: scenes. The middle frame of each clip."""
    path = out / "grid.png"
    clips = [out / "clips" / c / f"{s.key}.mp4" for c in columns for s in scenes]
    if _up_to_date(path, [c for c in clips if c.exists()]):
        return path
    cell_w, cell_h, label_w = 144, 256, 170
    grid = np.full((cell_h * len(columns), label_w + cell_w * len(scenes), 3), 24, np.uint8)
    for row, (column, label) in enumerate(zip(columns, labels, strict=True)):
        cv2.putText(grid, label[:18], (6, row * cell_h + cell_h // 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (235, 235, 235), 1, cv2.LINE_AA)  # fmt: skip
        for n, scene in enumerate(scenes):
            clip = out / "clips" / column / f"{scene.key}.mp4"
            if not clip.exists():
                continue
            (middle,) = frames_of(clip, (0.5,), width=cell_w)
            image = cv2.imdecode(np.frombuffer(middle, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                continue
            image = cv2.resize(image, (cell_w, cell_h))
            x = label_w + n * cell_w
            grid[row * cell_h : (row + 1) * cell_h, x : x + cell_w] = image
    cv2.imwrite(str(path), grid)
    return path


# --- the report -------------------------------------------------------------------------

CLIP_COLUMNS = (
    "Clip",
    "Model",
    "Claude",
    "Morphing or floating",
    "Faces, hands, paws",
    "Style matches the frame",
    "Camera move done",
    "Action done",
    "Usable as is",
    "Notes",
)
VERSUS_COLUMNS = ("Clip", "Parallax not worse", "Best AI clip", "Notes")


@dataclass(frozen=True, slots=True)
class ModelStats:
    label: str
    price: float  # one clip, at the length used here
    clips: int
    failed: int  # the job ended without a clip
    rejected: int  # Claude turned it down
    reviewed: int
    seconds: float | None
    reasons: Counter[str]

    @property
    def defect_rate(self) -> float:
        judged = self.failed + self.reviewed
        return (self.failed + self.rejected) / judged if judged else 0.0

    def per_video(self, clips: float) -> tuple[float, float]:
        """(paid, scenes left as parallax) for this many clips a video, up to 2 tries each:
        a second try for the share d that fails, parallax for the d * d that fails twice."""
        d = self.defect_rate
        return clips * self.price * (1 + d), clips * d * d


def stats(items: Sequence[Item], out: Path, model: str, label: str, price: float) -> ModelStats:
    mine = [i for i in items if i.model == model and not i.repeat]
    infos = [_read(i.info(out)) for i in mine]
    reviews = [x["review"] for x in infos if isinstance(x.get("review"), dict)]
    timed = [float(x["seconds"]) for x in infos if isinstance(x.get("seconds"), int | float)]
    return ModelStats(
        label=label,
        price=price,
        clips=sum(1 for i in mine if i.clip(out).exists()),
        failed=sum(1 for x in infos if x.get("error")),
        rejected=sum(1 for r in reviews if not r.get("accepted")),
        reviewed=len(reviews),
        seconds=sum(timed) / len(timed) if timed else None,
        reasons=Counter(code for r in reviews for code in r.get("reasons", [])),
    )


def _kept(path: Path, columns: Sequence[str]) -> dict[tuple[str, ...], dict[str, str]]:
    """Cells filled in an earlier report, by their table's first column and the row key."""
    kept: dict[tuple[str, ...], dict[str, str]] = {}
    if not path.exists():
        return kept
    header: list[str] | None = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("|"):
            header = None
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if header is None:
            header = cells
            continue
        if not "".join(cells).strip("-: ") or header[: len(columns)] != list(columns):
            continue
        width = 2 if columns is CLIP_COLUMNS else 1
        key = (header[0], *cells[:width])
        kept[key] = {name: value for name, value in zip(header, cells, strict=False) if value}
    return kept


def _table(columns: Sequence[str], rows: Sequence[dict[str, str]]) -> list[str]:
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in rows:
        lines.append(
            "|" + "|".join(f" {row.get(c, '')} " if row.get(c) else " " for c in columns) + "|"
        )
    return lines


def write_report(
    path: Path,
    *,
    items: Sequence[Item],
    scenes: Sequence[Scene],
    models: Sequence[tuple[str, str, float, bool]],  # name, label, price per clip, seed
    out: Path,
    committed: float,
    max_usd: float,
) -> None:
    videos = sorted({s.video for s in scenes})
    per_video = len(scenes) / len(videos)
    lines = [
        f"# Video models on videos {', '.join(map(str, videos))}",
        "",
        f"- {len(scenes)} scenes; every model on every scene, no retries; parallax: free, local.",
        f"- Started in this experiment: ${committed:.3f} of the ${max_usd:.2f} limit.",
        "- Defect: the job ended without a clip, or Claude turned the clip down"
        " (same rules as for frames, plus morphing).",
        f"- Per video: key = {KEY_CLIPS} clips (the hook and 3 key scenes), all ="
        f" {per_video:.1f} clips (the scenes of these videos), each scene up to 2 tries;"
        " a scene that fails twice stays parallax.",
        "",
        "| Model | Price per clip | Clips | Failed | Turned down | Defects | Seconds |"
        " Key: paid / parallax | All: paid / parallax |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    all_stats = []
    for name, label, price, _seed in models:
        st = stats(items, out, name, label, price)
        all_stats.append(st)
        key_paid, key_left = st.per_video(KEY_CLIPS)
        all_paid, all_left = st.per_video(per_video)
        seconds = f"{st.seconds:.0f}" if st.seconds is not None else "-"
        lines.append(
            f"| {label} | ${price:.3f} | {st.clips} | {st.failed} | {st.rejected} of {st.reviewed}"
            f" | {st.defect_rate:.0%} | {seconds} | ${key_paid:.2f} / {key_left:.1f}"
            f" | ${all_paid:.2f} / {all_left:.1f} |"
        )
    lines += ["", "## Why clips were turned down", ""]
    for st in all_stats:
        reasons = ", ".join(f"{code} {n}" for code, n in st.reasons.most_common()) or "none"
        lines.append(f"- {st.label}: {reasons}")
    lines += ["", "## Seed: the same frame and seed twice", ""]
    for name, label, _price, takes_seed in models:
        repeat = next((i for i in items if i.model == name and i.repeat), None)
        if repeat is None or not repeat.clip(out).exists():
            lines.append(f"- {label}: no second clip yet")
            continue
        first = out / "clips" / name / f"{repeat.scene.key}.mp4"
        if not first.exists():
            lines.append(f"- {label}: the first clip is missing")
            continue
        info = _read(repeat.info(out))
        if "same_as_first" not in info:
            same, worst = same_clip(first, repeat.clip(out))
            info["same_as_first"] = {"same": same, "worst": worst}
            _write(repeat.info(out), info)
        same, worst = bool(info["same_as_first"]["same"]), int(info["same_as_first"]["worst"])
        verdict = "the same clip" if same else "a different clip"
        seed = "takes a seed" if takes_seed else "takes no seed"
        lines.append(
            f"- {label} ({seed}), {repeat.scene.key}: {verdict} (largest difference {worst}/255)"
        )
    columns = [PARALLAX, *(m[0] for m in models)]
    labels = {PARALLAX: "Parallax", **{m[0]: m[1] for m in models}}
    kept = _kept(path, CLIP_COLUMNS)
    rows = []
    for scene in scenes:
        for column in columns:
            info = _read(out / "clips" / column / f"{scene.key}.json")
            claude = (
                "ok" if info.get("review", {}).get("accepted")
                else "; ".join(info.get("review", {}).get("problems", [])) or info.get("error", "")
            )  # fmt: skip
            if column == PARALLAX:
                claude = "-"
            row = {"Clip": scene.key, "Model": labels[column], "Claude": str(claude)}
            row.update(kept.get((CLIP_COLUMNS[0], scene.key, labels[column]), {}))
            row["Claude"] = str(claude)
            rows.append(row)
    lines += [
        "",
        "## Every clip",
        "",
        "By eye, yes / no / partly. Claude's column is its review. Watch view/v<N>.mp4:"
        f" {' | '.join(labels[c] for c in columns)}.",
        "",
        *_table(CLIP_COLUMNS, rows),
    ]
    kept_vs = _kept(path, VERSUS_COLUMNS)
    versus = [{"Clip": s.key, **kept_vs.get((VERSUS_COLUMNS[0], s.key), {})} for s in scenes]
    lines += [
        "",
        "## AI clip or parallax",
        "",
        "Per scene: is the free parallax as good here? Which AI clip is best, if any?",
        "",
        *_table(VERSUS_COLUMNS, versus),
        "",
        "## Motion asked of each scene",
        "",
        *(f"- {s.key}: {s.motion}" for s in scenes),
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_results(path: Path, items: Sequence[Item], out: Path) -> None:
    data = [
        {
            "model": i.model,
            "clip": i.name,
            "path": str(i.clip(out)) if i.clip(out).exists() else None,
            **_read(i.info(out)),
        }
        for i in items
    ]
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


# --- command ----------------------------------------------------------------------------


def parse_frames(items: Sequence[str]) -> dict[int, str] | str:
    """--frames 10=compare-style3/google__nano-banana-2.1 -> {10: that folder}."""
    found: dict[int, str] = {}
    for item in items:
        video, _, folder = item.partition("=")
        if not video.strip().isdigit() or not folder.strip() or ".." in folder:
            return f"--frames {item!r}: use N=folder inside runs/N, e.g. 10=compare-style3/x"
        found[int(video)] = folder.strip().strip("/\\")
    return found


def load_scenes(
    runs_dir: Path, video_ids: Sequence[int], frames_from: dict[int, str] | None = None
) -> list[Scene] | str:
    scenes: list[Scene] = []
    try:
        with StateStore(runs_dir / DB_NAME) as store:
            videos = [store.video(v) for v in video_ids]
    except UnknownVideoError as e:
        return str(e)
    for video in videos:
        run_dir = runs_dir / str(video.id)
        try:
            script = script_step.load(run_dir)
            frames = visuals.frame_paths(run_dir, len(script.scenes))
        except StepError as e:
            return f"video {video.id}: {e}"
        if frames_from and video.id in frames_from:
            folder = run_dir / frames_from[video.id]
            frames = [folder / f"scene_{n:02d}.png" for n in range(len(script.scenes))]
            missing = [f.name for f in frames if not f.exists()]
            if missing:
                return f"video {video.id}: not in {folder}: {', '.join(missing)}"
        bible = load_series(video.series_id).visual_bible.for_video(video.id)
        for n, (scene, frame) in enumerate(zip(script.scenes, frames, strict=True)):
            scenes.append(
                Scene(
                    video=video.id,
                    index=n,
                    frame=frame,
                    visual=scene.visual,
                    review=visuals.review_text(
                        bible, scene.visual, scene.lighting, scene.shot, script.setting
                    ),
                    seed=visuals.video_seed(video.id, 0),
                )
            )
    return scenes


def attach_motions(
    scenes: list[Scene], runs_dir: Path, out: Path, llm: LlmClient, report: TextIO
) -> list[Scene]:
    """Motion from motion.json; scenes not in it are written by the LLM, one call a video."""
    saved = _read(out / "motion.json")
    for video in sorted({s.video for s in scenes}):
        mine = [s for s in scenes if s.video == video]
        if all(s.key in saved for s in mine):
            continue
        script = script_step.load(runs_dir / str(video)).scenes
        answer = llm.complete(
            motion_request(video, [s.narration for s in script], [s.visual for s in script])
        )
        for scene, motion in zip(mine, parse_motions(answer.text, len(mine)), strict=True):
            saved.setdefault(scene.key, motion)
        report.write(f"motion for video {video}: written by {answer.model}\n")
    _write(out / "motion.json", saved)
    return [
        Scene(s.video, s.index, s.frame, s.visual, s.review, s.seed, str(saved[s.key]))
        for s in scenes
    ]


def compare(
    report: TextIO,
    *,
    channel: ChannelConfig,
    runs_dir: Path,
    video_ids: Sequence[int],
    models: Sequence[str],
    max_usd: float,
    pay: bool,
    client_factory: ClientFactory,
    llm: LlmClient,
    reviewer: ClipReviewer,
    depth: Callable[[], parallax.DepthEstimator],
    frames_from: dict[int, str] | None = None,
    wait_s: float = 2400,
    sleep: Callable[[float], None] = time.sleep,
    parallax_s: float = PARALLAX_S,
) -> int:
    profiles = channel.models.video.fal_models
    unknown = [m for m in models if m not in profiles]
    if unknown:
        report.write(f"error  not in models.video.fal_models: {', '.join(unknown)}\n")
        return 2
    loaded = load_scenes(runs_dir, video_ids, frames_from)
    if isinstance(loaded, str):
        report.write(f"error  {loaded}\n")
        return 2
    out = runs_dir / OUT_DIR
    try:
        scenes = attach_motions(loaded, runs_dir, out, llm, report)
    except (ValueError, TransientAdapterError, PermanentAdapterError) as e:
        report.write(f"error  motion prompts: {e}\n")
        return 2
    clients = {name: client_factory(name) for name in models}
    lengths = {name: min(profiles[name].durations) for name in models}  # the cheapest clip
    prices = {name: profiles[name].price(lengths[name]) for name in models}
    items = [Item(name, scene) for name in models for scene in scenes]
    items += [Item(name, scenes[0], repeat=True) for name in models]  # the seed check
    paid = [i for i in items if not i.job_file(out).exists() and not i.finished(out)]
    new_usd = round(sum(prices[i.model] for i in paid), 6)
    committed = committed_usd(out)

    report.write(f"\n{len(scenes)} scenes from videos {', '.join(map(str, video_ids))}\n")
    report.write(f"{'model':<18}{'per clip':>10}{'to start':>10}{'started':>9}{'price':>9}\n")
    for name in models:
        price = prices[name]
        new = sum(1 for i in paid if i.model == name)
        started = sum(1 for i in items if i.model == name) - new
        report.write(
            f"{profiles[name].label:<18}{f'${price:.3f}':>10}{new:>10}{started:>9}"
            f"{f'${price * new:.3f}':>9}\n"
        )
    report.write(
        f"new ${new_usd:.3f} + started before ${committed:.3f} = ${new_usd + committed:.3f}"
        f" of the ${max_usd:.2f} limit\nmotion prompts: {out / 'motion.json'}\n"
    )
    if new_usd + committed > max_usd + 1e-9:
        report.write("error  the plan costs more than --max-usd: drop a model or raise the limit\n")
        return 2
    if not pay:
        report.write(f"\nnothing started: add --pay to start (up to ${new_usd:.3f})\n")
        return 0

    with StateStore(runs_dir / DB_NAME) as store:
        submit(paid, out, clients, lengths, Ledger(store, channel.budget), report)
    parallax_items = [Item(PARALLAX, scene) for scene in scenes]
    try:  # free and local: a failure here must not keep the paid clips from coming in
        made = make_parallax(parallax_items, out, depth(), parallax_s)
        report.write(f"parallax: {made} new clip(s), free\n")
    except Exception as e:  # a download, the model, OpenCV: any of them, only free work lost
        report.write(f"parallax skipped this run: {type(e).__name__}: {e}\n")
    report.write("waiting for the clips...\n")
    left = wait(items, out, clients, report, wait_s=wait_s, sleep=sleep)
    bible = load_series(channel_series(runs_dir, video_ids[0])).visual_bible
    style = bible.for_video(video_ids[0]).style_prefix.strip()
    review(items, out, reviewer, style, report)
    columns = [PARALLAX, *models]
    labels = ["Parallax", *(profiles[m].label for m in models)]
    views = build_views(scenes, columns, out)
    grid = build_grid(scenes, columns, labels, out)
    write_report(
        out / "report.md",
        items=items,
        scenes=scenes,
        models=[
            (
                m,
                profiles[m].label,
                profiles[m].price(min(clients[m].durations)),
                profiles[m].takes_seed,
            )
            for m in models
        ],
        out=out,
        committed=committed_usd(out),
        max_usd=max_usd,
    )
    write_results(out / "results.json", [*items, *parallax_items], out)
    if left:
        report.write(f"\n{left} clip(s) still rendering: run the same command again later\n")
    report.write(
        f"\nstarted in total ${committed_usd(out):.3f}\nreport: {out / 'report.md'}\n"
        f"grid:   {grid}\n" + "".join(f"view:   {v}\n" for v in views)
    )
    return 0


def channel_series(runs_dir: Path, video_id: int) -> str:
    with StateStore(runs_dir / DB_NAME) as store:
        return store.video(video_id).series_id


def main(argv: list[str] | None = None, *, report: TextIO | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m pipeline.compare_clips", description=(__doc__ or "").split("\n")[0]
    )
    parser.add_argument("--videos", type=int, nargs="+", required=True, help="finished videos")
    parser.add_argument("--models", help="comma-separated names (default: every fal_models entry)")
    parser.add_argument("--max-usd", type=float, default=DEFAULT_MAX_USD)
    parser.add_argument("--pay", action="store_true", help="start the jobs: this spends money")
    parser.add_argument("--wait-min", type=float, default=40, help="how long to wait for clips")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument(
        "--frames",
        action="append",
        default=[],
        help="N=folder: video N's frames from runs/N/folder (e.g. a compare run)",
    )
    args = parser.parse_args(argv)
    stream = report or sys.stdout
    frames_from = parse_frames(args.frames)
    if isinstance(frames_from, str):
        stream.write(f"error  {frames_from}\n")
        return 2
    channel = load_channel()
    loaded = load_env(Path.cwd() / ".env")
    if loaded:
        stream.write(f"secrets from .env: {', '.join(loaded)}\n")
    if args.pay and not os.environ.get(FAL_KEY_ENV):
        stream.write(f"error  {FAL_KEY_ENV} is not set: add it to .env\n")
        return 2
    heavy = channel.models.llm.heavy.primary
    if heavy.provider != "claude_cli":
        stream.write("error  the motion prompts and the review run through claude_cli only\n")
        return 2
    models = (
        [m.strip() for m in args.models.split(",") if m.strip()]
        if args.models
        else list(channel.models.video.fal_models)
    )
    depth_cfg = channel.models.depth

    def depth() -> parallax.DepthEstimator:
        path = parallax.ensure_model(Path(depth_cfg.file), depth_cfg.url)
        return parallax.OnnxDepth(path)

    timeout = channel.models.llm.timeout_s
    return compare(
        stream,
        channel=channel,
        runs_dir=args.runs_dir,
        video_ids=args.videos,
        models=models,
        max_usd=args.max_usd,
        pay=args.pay,
        client_factory=lambda name: fal_video(channel.models.video, name),
        llm=ClaudeCliLlm(heavy.model, timeout_s=timeout),
        reviewer=ClaudeCliReviewer(heavy.model, timeout_s=timeout),
        depth=depth,
        frames_from=frames_from,
        wait_s=args.wait_min * 60,
    )


if __name__ == "__main__":
    raise SystemExit(main())
