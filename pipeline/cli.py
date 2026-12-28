"""Command line: check-config, run, resume, status.

python -m pipeline run --series fact-of-day
python -m pipeline run --series fact-of-day --chaos 0.3 --seed 7
python -m pipeline resume --video 3
python -m pipeline status
"""

import argparse
import sys
from collections import Counter
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path

from pydantic import ValidationError

from pipeline.adapters.chaos import ChaosConfig
from pipeline.adapters.errors import PermanentAdapterError, TransientAdapterError
from pipeline.adapters.notify.console import ConsoleNotifier
from pipeline.adapters.registry import ALL_FAKE, build_adapters
from pipeline.adapters.vision import REASONS
from pipeline.config import (
    DEFAULT_CONFIG_DIR,
    PORTS,
    ConfigError,
    ModeConfig,
    list_series,
    load_channel,
    load_series,
    load_topics,
)
from pipeline.costs import Ledger
from pipeline.env import load_env
from pipeline.logs import get_logger, log_to_file
from pipeline.media import MediaError
from pipeline.music import MANIFEST, MusicError, load_library
from pipeline.runner import RetryPolicy, Runner, VideoReport
from pipeline.state import ReviewRecord, StateStore, StepStatus, UnknownVideoError
from pipeline.steps import captions as captions_step
from pipeline.steps import render as render_step
from pipeline.steps import script as script_step
from pipeline.steps import voice as voice_step
from pipeline.steps.base import StepContext, StepError

DB_NAME = "pipeline.db"
LOG_NAME = "pipeline.log.jsonl"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pipeline", description="AI pipeline for YouTube Shorts.")
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {version('shorts-pipeline')}"
    )
    sub = parser.add_subparsers(dest="command")

    check = sub.add_parser("check-config", help="validate config/channel.yaml and every series")
    check.add_argument("--config-dir", type=Path, default=DEFAULT_CONFIG_DIR)

    def add_run_options(p: argparse.ArgumentParser) -> None:
        p.add_argument("--runs-dir", type=Path, default=Path("runs"))
        p.add_argument("--mode", choices=["fake"], help="force every port to fake for this run")
        p.add_argument(
            "--real",
            action="append",
            default=[],
            choices=list(PORTS),
            help="make this port real for this run (repeatable)",
        )
        p.add_argument(
            "--chaos",
            type=float,
            default=0.0,
            metavar="RATE",
            help="fake mode only: share of adapter calls that fail (half as many return garbage)",
        )
        p.add_argument("--seed", type=int, default=0, help="seed for --chaos, to replay a run")
        p.add_argument("--max-attempts", type=int, default=3)
        p.add_argument(
            "--retry-delay",
            type=float,
            default=2.0,
            metavar="SECONDS",
            help="first backoff pause; doubles on each retry",
        )

    run = sub.add_parser("run", help="make one new video")
    run.add_argument("--series", required=True)
    run.add_argument("--topic", help="default: the first unused topic of the series")
    add_run_options(run)

    resume = sub.add_parser(
        "resume", help="continue a failed or paused video from the step where it stopped"
    )
    resume.add_argument("--video", type=int, required=True)
    add_run_options(resume)

    status = sub.add_parser("status", help="list videos and where each one stands")
    status.add_argument("--runs-dir", type=Path, default=Path("runs"))

    recheck = sub.add_parser(
        "recheck", help="run today's voice check on a video's kept takes (listens only, free)"
    )
    recheck.add_argument("--video", type=int, required=True)
    recheck.add_argument("--runs-dir", type=Path, default=Path("runs"))
    recheck.add_argument("--stt", choices=["real", "fake"], default="real")

    layout = sub.add_parser(
        "layout",
        help="re-render a finished video with today's layout (free) and save safe_zone.png:"
        " its hook and a caption with what the Shorts player covers shaded red",
    )
    layout.add_argument("--video", type=int, required=True)
    layout.add_argument("--runs-dir", type=Path, default=Path("runs"))
    return parser


# --- commands -------------------------------------------------------------------


def check_config(config_dir: Path) -> int:
    try:
        channel = load_channel(config_dir)
        print(f"ok  channel.yaml  ({channel.channel.name}, upload: {channel.upload.privacy})")
        for series_id in list_series(config_dir):
            series = load_series(series_id, config_dir)
            for font in filter(None, (series.captions.font, series.captions.hook_font)):
                render_step.font_path(font)  # a missing font fails here, not mid-render
            print(f"ok  series/{series_id}.yaml  ({series.title})")
            if series.visual_bible.shots:
                print(f"    shots: {', '.join(series.visual_bible.shots)}")
            if series.script.director:
                print("    director: reads every storyboard before frames are paid for")
            if series.script.memory is not None:
                memory = series.script.memory
                print(
                    f"    memory: the last {memory.last} finished videos from video"
                    f" {memory.since_video} on"
                )
            if series.visual_bible.moods:
                print(f"    moods: {len(series.visual_bible.moods)}, one per video in turn")
            for axis, options in series.script.variety.items():
                print(f"    variety: {axis} ({len(options)} options)")
            # Honest about settings that do nothing yet.
            mode = series.animation.mode
            print(f"    planned: animation.mode={mode} (the render does not use it yet)")
        tracks = load_library()
        print(f"ok  assets/music  ({len(tracks)} tracks in {MANIFEST})")
    except (ConfigError, StepError, MusicError) as e:
        print(f"error  {e}", file=sys.stderr)
        return 1
    return 0


def pick_topic(store: StateStore, series_id: str, topics: list[str]) -> str | None:
    used = {t.lower() for t in store.used_topics(series_id)}
    return next((t for t in topics if t.lower() not in used), None)


def _runner(args: argparse.Namespace, store: StateStore) -> Runner | None:
    channel = load_channel()
    mode = ALL_FAKE if args.mode == "fake" else channel.mode
    if args.real:
        try:  # validate again: some ports only make sense together
            mode = ModeConfig.model_validate(
                {**mode.model_dump(), **dict.fromkeys(args.real, "real")}
            )
        except ValidationError as e:
            reason = "; ".join(err["msg"].removeprefix("Value error, ") for err in e.errors())
            print(f"error  {reason}", file=sys.stderr)
            return None
    if args.chaos > 0 and mode.real_ports:
        print("error  --chaos works with fake ports only", file=sys.stderr)
        return None
    if mode.real_ports:
        # Keys for real providers; the shell's own variables win over the file.
        loaded = load_env(Path.cwd() / ".env")
        if loaded:
            print(f"secrets from .env: {', '.join(loaded)}")
    chaos = None
    if args.chaos > 0:
        chaos = ChaosConfig(
            fail_rate=args.chaos, garbage_rate=args.chaos / 2, max_latency_s=0.02, seed=args.seed
        )
    try:
        adapters = build_adapters(channel.models, mode=mode, chaos=chaos)
    except NotImplementedError as e:
        print(f"error  {e}", file=sys.stderr)
        return None
    ports = ", ".join(f"{port}={getattr(mode, port)}" for port in PORTS)
    banner = f"adapters: {ports}" + ("" if mode.real_ports else " ($0)")
    if chaos is not None:
        banner += (
            f" | chaos: {chaos.fail_rate:.0%} fail, {chaos.garbage_rate:.0%} garbage,"
            f" seed {args.seed}"
        )
    print(banner)
    return Runner(
        store=store,
        adapters=adapters,
        runs_dir=args.runs_dir,
        policy=RetryPolicy(max_attempts=args.max_attempts, base_delay_s=args.retry_delay),
        notifier=ConsoleNotifier(),
        budget=channel.budget,
        language=channel.channel.language,
    )


def review_summary(reviews: Sequence[ReviewRecord]) -> str | None:
    """ "11 frames reviewed, 3 turned down: text 2, extra_object 1"; None if none were.

    One frame can be turned down for more than one reason.
    """
    if not reviews:
        return None
    down = [r for r in reviews if not r.accepted]
    counts = Counter(code for r in down for code in r.reasons)
    order = sorted(counts, key=lambda c: (-counts[c], REASONS.index(c) if c in REASONS else 99))
    line = (
        f"{len(reviews)} frame{'' if len(reviews) == 1 else 's'} reviewed, {len(down)} turned down"
    )
    return line + (": " + ", ".join(f"{c} {counts[c]}" for c in order) if order else "")


def _print_report(
    report: VideoReport, series_id: str, topic: str, reviews: Sequence[ReviewRecord] = ()
) -> None:
    print(f"video {report.video_id}  {series_id}  {topic!r}")
    for step in report.steps:
        tries = (
            ""
            if step.attempts == 0
            else f"{step.attempts} {'try' if step.attempts == 1 else 'tries'}"
        )
        note = "cached" if step.cached and step.status == StepStatus.DONE else ""
        line = f"  {step.step:<8} {step.status:<8} {tries:<8} ${step.cost_usd:.3f}  {note}"
        print(line.rstrip())
        for line_note in step.notes:
            print(f"           {line_note}")
        if step.error:
            print(f"           {step.error}")
    summary = review_summary(reviews)
    if summary is not None:
        print(f"frame review: {summary}")
    where = f" -> {report.output}" if report.output else ""
    print(f"{report.status} in {report.elapsed_s:.1f} s{where}")
    print(f"  cash:                ${report.cash_usd:.3f}")
    print(f"  subscription credit: ${report.credit_usd:.3f}")
    print(f"  full cost:           ${report.cost_usd:.3f}")
    if report.status == StepStatus.PAUSED_BUDGET:
        print(
            "raise the limit in config/channel.yaml, then:"
            f" python -m pipeline resume --video {report.video_id}"
        )


def run_command(args: argparse.Namespace) -> int:
    args.runs_dir.mkdir(parents=True, exist_ok=True)
    handler = log_to_file(args.runs_dir / LOG_NAME)
    try:
        with StateStore(args.runs_dir / DB_NAME) as store:
            runner = _runner(args, store)
            if runner is None:
                return 2
            if args.command == "run":
                series_id = args.series
                load_series(series_id)  # fail early on a bad series
                topic = args.topic or pick_topic(store, series_id, load_topics(series_id))
                if topic is None:
                    print(
                        f"error  every topic in config/topics/{series_id}.yaml is used: "
                        "add more or pass --topic",
                        file=sys.stderr,
                    )
                    return 2
                video_id = runner.create_video(series_id, topic)
            else:
                video_id = args.video
                try:
                    record = store.video(video_id)
                except UnknownVideoError as e:
                    print(f"error  {e}", file=sys.stderr)
                    return 2
                series_id, topic = record.series_id, record.topic
            report = runner.run_video(video_id)
            _print_report(report, series_id, topic, store.reviews(video_id))
            return 0 if report.status == StepStatus.DONE else 1
    except ConfigError as e:
        print(f"error  {e}", file=sys.stderr)
        return 2
    finally:
        get_logger().removeHandler(handler)
        handler.close()


def status_command(args: argparse.Namespace) -> int:
    db = args.runs_dir / DB_NAME
    if not db.exists():
        print("no videos yet")
        return 0
    with StateStore(db) as store:
        videos = store.videos()
        if not videos:
            print("no videos yet")
            return 0
        budget = load_channel().budget
        ledger = Ledger(store, budget)
        spend = ledger.spend()
        print(
            f"this month  cash:                ${spend.month_cash:.3f}"
            f" of ${budget.max_cash_monthly_usd:.2f}  ({spend.month_calls} calls in all)\n"
            f"            subscription credit: ${spend.month_credit:.3f}"
            f" of ${budget.max_subscription_credit_monthly_usd:.2f}\n"
            f"            full cost:           ${spend.month_full:.3f}\n"
            f"per video   cash limit ${budget.max_cash_per_video_usd:.2f},"
            f" of it images ${budget.max_image_cash_per_video_usd:.2f}\n"
        )
        print(f"{'id':>4}  {'state':<13} {'cash':>7}  {'credit':>7}  {'full':>7}  series  topic")
        for video in videos:
            steps = store.steps(video.id)
            current = next((s for s in steps if s.status != StepStatus.DONE), None)
            where = "" if current is None else f"  at {current.name} ({current.status})"
            state = store.video_status(video.id)
            paid = ledger.spend(video.id)
            print(
                f"{video.id:>4}  {state:<13} ${paid.video_cash:>6.3f}  ${paid.video_credit:>6.3f}"
                f"  ${paid.video_full:>6.3f}  {video.series_id}  {video.topic!r}{where}"
            )
            if current is not None and current.error:
                print(f"        last error: {current.error}")
            summary = review_summary(store.reviews(video.id))
            if summary is not None:
                print(f"        frame review: {summary}")
        # The fake reviewer accepts everything: counting it would hide the real rate.
        real = [r for r in store.reviews() if r.provider != "fake"]
        summary = review_summary(real)
        if summary is not None:
            videos_reviewed = len({r.video_id for r in real})
            print(f"\nframe review, {videos_reviewed} video(s) with a real reviewer: {summary}")
    return 0


def recheck_command(args: argparse.Namespace) -> int:
    try:
        with StateStore(args.runs_dir / DB_NAME) as store:
            video = store.video(args.video)
    except UnknownVideoError as e:
        print(f"error  {e}", file=sys.stderr)
        return 2
    channel = load_channel()
    series = load_series(video.series_id)
    stt = build_adapters(channel.models, mode=ALL_FAKE.model_copy(update={"stt": args.stt})).stt
    run_dir = args.runs_dir / str(video.id)
    try:
        results = voice_step.recheck(run_dir, series, stt, channel.channel.language)
    except (PermanentAdapterError, TransientAdapterError, StepError) as e:
        print(f"error  {e}", file=sys.stderr)
        return 2
    need = series.qa.voice_min_match
    print(f"video {video.id}  {video.series_id}  {video.topic!r}  (needs {need:.0%})")
    for name, result in results:
        verdict = "PASS" if result.match >= need else "FAIL"
        score = f"{result.first_match:6.1%}"
        if result.relistened:
            score += f" -> {result.match:.1%}"
        line = f"  {name:<28} {score:<18} {verdict}"
        if result.rescued:
            line += f"  second listen found: {', '.join(result.rescued)}"
        elif result.missed and verdict == "FAIL":
            line += f"  missed: {', '.join(result.missed[:10])}"
        print(line)
    if not results:
        print("  no takes kept for this video")
    return 0


CONTROL_FRAME = "safe_zone.png"


def layout_command(args: argparse.Namespace) -> int:
    try:
        with StateStore(args.runs_dir / DB_NAME) as store:
            video = store.video(args.video)
    except UnknownVideoError as e:
        print(f"error  {e}", file=sys.stderr)
        return 2
    run_dir = args.runs_dir / str(video.id)
    if not (run_dir / render_step.OUTPUT).exists():
        print(f"error  {run_dir / render_step.OUTPUT} not found: finish the video first",
              file=sys.stderr)  # fmt: skip
        return 2
    channel = load_channel()
    series = load_series(video.series_id)
    fake = build_adapters(channel.models, fake=True)  # rendering calls no service
    ctx = StepContext(
        video_id=video.id,
        topic=video.topic,
        series=series,
        run_dir=run_dir,
        llm_heavy=fake.llm_heavy,
        llm_light=fake.llm_light,
        tts=fake.tts,
        images=fake.images,
        stt=fake.stt,
        language=channel.channel.language,
    )
    output = run_dir / CONTROL_FRAME
    try:
        result = render_step.run(ctx)
        hook_words = len(script_step.load(run_dir).scenes[0].narration.split())
        _, chunks = captions_step.load(run_dir)
        times = [0.5]  # the hook is on screen from the start
        after = [c for c in chunks if c.first >= hook_words]
        if after:
            times.append((after[0].start + after[0].end) / 2)
        render_step.control_frame(run_dir / render_step.OUTPUT, output, series.safe_zone, times)
    except (StepError, MediaError) as e:
        print(f"error  {e}", file=sys.stderr)
        return 2
    video_state = "up to date" if result.cached else "re-rendered with today's layout"
    print(f"video {video.id}: {video_state} -> {run_dir / render_step.OUTPUT}")
    print(f"control frame (red = covered by the Shorts player): {output}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "check-config":
        return check_config(args.config_dir)
    if args.command in {"run", "resume"}:
        return run_command(args)
    if args.command == "status":
        return status_command(args)
    if args.command == "recheck":
        return recheck_command(args)
    if args.command == "layout":
        return layout_command(args)
    parser.print_help()
    return 0
