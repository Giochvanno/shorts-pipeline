"""Runner: drives one video through its steps, in order, via the state store.

For each step that is not done yet:

    start -> run -> done
               |
               +-- retryable error -> wait (exponential backoff + jitter) -> try again
               +-- non-retryable error, or out of attempts -> failed + alert, stop
               +-- a spending limit reached -> paused_budget + alert, stop

What makes it survive failures:
- Done steps are skipped, and their outputs are cached, so a rerun never pays twice.
- A crash (power cut, Ctrl+C, killed process) is not caught on purpose: the step
  stays "running" in the database, and the next Runner turns it into "failed"
  at startup and resumes exactly there.
- Every decision is logged as a JSON line, which the soak report will aggregate.
- Every adapter call is recorded in the cost ledger and checked against the budget
  first. A reached limit pauses the video (never retried: waiting does not add money);
  `resume` continues from that step once the limit is raised.
"""

import random
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from pipeline.adapters.errors import PermanentAdapterError, TransientAdapterError
from pipeline.adapters.notify import Notifier
from pipeline.adapters.registry import Adapters
from pipeline.adapters.vision import FrameVerdict
from pipeline.config import BudgetConfig, SeriesConfig, load_series
from pipeline.costs import CASH_LIKE, CREDIT, BudgetExceeded, Ledger, metered
from pipeline.logs import get_logger
from pipeline.state import ReviewRecord, StateError, StateStore, StepStatus
from pipeline.steps import captions, package, render, script, visuals, voice
from pipeline.steps.base import StepContext, StepError, StepResult

StepFn = Callable[[StepContext], StepResult]

# idea, qa and publish join later in stage 2.
DEFAULT_STEPS: tuple[tuple[str, StepFn], ...] = (
    ("script", script.run),
    ("voice", voice.run),
    ("visuals", visuals.run),
    ("captions", captions.run),
    ("render", render.run),
    ("package", package.run),
)

log = get_logger()


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    max_attempts: int = 3
    base_delay_s: float = 2.0
    max_delay_s: float = 60.0
    # +-25 %: retries from many videos do not hit a recovering API at the same instant.
    jitter: float = 0.25

    def delay_s(self, attempt: int, rng: random.Random) -> float:
        """Wait before retry number `attempt` + 1: 2 s, 4 s, 8 s, ... capped at max_delay_s."""
        raw = self.base_delay_s * 2.0 ** (attempt - 1)
        jittered = raw * (1 + self.jitter * (2 * rng.random() - 1))
        return min(self.max_delay_s, jittered)


@dataclass(frozen=True, slots=True)
class StepOutcome:
    step: str
    status: StepStatus
    attempts: int  # attempts made in this run (0 = already done before)
    cost_usd: float
    cached: bool
    error: str | None = None
    notes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class VideoReport:
    video_id: int
    status: StepStatus
    steps: tuple[StepOutcome, ...]
    # From the ledger: every call, failed attempts included, in its two accounts.
    cash_usd: float
    credit_usd: float
    elapsed_s: float
    output: Path | None

    @property
    def cost_usd(self) -> float:
        """The full price: cash + subscription credit."""
        return self.cash_usd + self.credit_usd

    @property
    def failed_step(self) -> StepOutcome | None:
        return next((s for s in self.steps if s.status == StepStatus.FAILED), None)

    @property
    def paused_step(self) -> StepOutcome | None:
        return next((s for s in self.steps if s.status == StepStatus.PAUSED_BUDGET), None)


class Runner:
    def __init__(
        self,
        *,
        store: StateStore,
        adapters: Adapters,
        runs_dir: Path,
        policy: RetryPolicy | None = None,
        steps: Sequence[tuple[str, StepFn]] = DEFAULT_STEPS,
        notifier: Notifier | None = None,
        series_loader: Callable[[str], SeriesConfig] = load_series,
        budget: BudgetConfig | None = None,
        language: str = "en",
        sleep: Callable[[float], None] = time.sleep,
        rng: random.Random | None = None,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._store = store
        self._notifier = notifier
        self.ledger = Ledger(store, budget, clock=wall_clock, warn=self._warn)
        self._wall_clock = wall_clock
        self._adapters = metered(adapters, self.ledger)
        self._runs_dir = runs_dir
        self._policy = policy or RetryPolicy()
        self._steps = tuple(steps)
        self._load_series = series_loader
        self._language = language
        self._sleep = sleep
        self._rng = rng or random.Random()
        self._clock = clock
        # Single worker: anything still "running" belongs to a process that died.
        self.recovered = store.recover_interrupted()
        if self.recovered:
            log.warning("recovered_interrupted_steps", extra={"count": self.recovered})

    @property
    def step_names(self) -> tuple[str, ...]:
        return tuple(name for name, _ in self._steps)

    def _history(self, video_id: int, series_id: str) -> tuple[tuple[int, str], ...]:
        """Earlier videos of the series whose render is done (the series' memory)."""
        return tuple(
            (video.id, video.topic)
            for video in self._store.videos(series_id)
            if video.id < video_id
            and any(
                s.name == "render" and s.status == StepStatus.DONE
                for s in self._store.steps(video.id)
            )
        )

    def create_video(self, series_id: str, topic: str) -> int:
        video_id = self._store.create_video(series_id, topic, self.step_names)
        log.info("video_created", extra={"video_id": video_id, "series": series_id, "topic": topic})
        return video_id

    def run_video(self, video_id: int) -> VideoReport:
        started = self._clock()
        record = self._store.video(video_id)
        stored = tuple(s.name for s in self._store.steps(video_id))
        if stored != self.step_names and self.step_names[: len(stored)] == stored:
            # Made before a new last step existed: it gets that step, still pending.
            self._store.add_steps(video_id, self.step_names[len(stored) :])
            stored = self.step_names
        if stored != self.step_names:
            raise StateError(f"video {video_id} has steps {stored}, runner has {self.step_names}")

        ctx = StepContext(
            video_id=video_id,
            topic=record.topic,
            series=self._load_series(record.series_id),
            run_dir=self._runs_dir / str(video_id),
            llm_heavy=self._adapters.llm_heavy,
            llm_light=self._adapters.llm_light,
            tts=self._adapters.tts,
            images=self._adapters.images,
            stt=self._adapters.stt,
            language=self._language,
            vision=self._adapters.vision,
            on_review=lambda scene, attempt, verdict: self._keep_review(
                video_id, scene, attempt, verdict
            ),
            history=self._history(video_id, record.series_id),
        )
        outcomes: list[StepOutcome] = []
        for name, fn in self._steps:
            if outcomes and outcomes[-1].status != StepStatus.DONE:
                outcomes.append(StepOutcome(name, StepStatus.PENDING, 0, 0.0, False))
                continue
            if self._store.step(video_id, name).status == StepStatus.DONE:
                outcomes.append(StepOutcome(name, StepStatus.DONE, 0, 0.0, True))
                continue
            outcomes.append(self._run_step(ctx, name, fn))

        status = self._store.video_status(video_id)
        output = ctx.run_dir / render.OUTPUT
        report = VideoReport(
            video_id=video_id,
            status=status,
            steps=tuple(outcomes),
            cash_usd=self._store.spent(CASH_LIKE, video_id=video_id)[0],
            credit_usd=self._store.spent((CREDIT,), video_id=video_id)[0],
            elapsed_s=self._clock() - started,
            output=output if status == StepStatus.DONE and output.exists() else None,
        )
        log.info(
            "video_finished",
            extra={
                "video_id": video_id,
                "status": str(status),
                "cash_usd": report.cash_usd,
                "credit_usd": report.credit_usd,
            },
        )
        stopped = report.failed_step or report.paused_step
        if stopped is not None:
            self._alert(record.series_id, record.topic, video_id, stopped)
        return report

    def _run_step(self, ctx: StepContext, name: str, fn: StepFn) -> StepOutcome:
        video_id = ctx.video_id
        for attempt in range(1, self._policy.max_attempts + 1):
            self._store.start_step(video_id, name)
            step_started = self._clock()
            try:
                with self.ledger.scope(video_id, name):
                    result = fn(ctx)
            except BudgetExceeded as e:
                # Not a failure, and never retried: waiting does not add money.
                self._store.pause_step(video_id, name, str(e))
                log.warning(
                    "step_paused_budget",
                    extra={"video_id": video_id, "step": name, "reason": str(e)},
                )
                return StepOutcome(name, StepStatus.PAUSED_BUDGET, attempt, 0.0, False, str(e))
            except PermanentAdapterError as e:
                error, retryable = f"{type(e).__name__}: {e}", False  # needs a human
            except StepError as e:
                error, retryable = str(e), e.retryable
            except TransientAdapterError as e:
                error, retryable = f"{type(e).__name__}: {e}", True
            except Exception as e:
                # Unknown errors are retried: with the cache, a retry costs little,
                # and a real bug still ends as "failed" with its type in the alert.
                log.exception("step_crashed", extra={"video_id": video_id, "step": name})
                error, retryable = f"unexpected {type(e).__name__}: {e}", True
            else:
                self._store.finish_step(video_id, name)
                log.info(
                    "step_done",
                    extra={
                        "video_id": video_id,
                        "step": name,
                        "attempt": attempt,
                        "cached": result.cached,
                        "cost_usd": result.cost_usd,
                        "elapsed_s": round(self._clock() - step_started, 3),
                        "notes": list(result.notes),
                    },
                )
                return StepOutcome(
                    name,
                    StepStatus.DONE,
                    attempt,
                    result.cost_usd,
                    result.cached,
                    notes=result.notes,
                )

            self._store.fail_step(video_id, name, error)
            log.warning(
                "step_failed",
                extra={
                    "video_id": video_id,
                    "step": name,
                    "attempt": attempt,
                    "retryable": retryable,
                    "error": error,
                },
            )
            if not retryable or attempt == self._policy.max_attempts:
                return StepOutcome(name, StepStatus.FAILED, attempt, 0.0, False, error)
            delay = self._policy.delay_s(attempt, self._rng)
            log.info(
                "retry_scheduled",
                extra={"video_id": video_id, "step": name, "attempt": attempt, "delay_s": delay},
            )
            self._sleep(delay)
        raise AssertionError("unreachable: the loop always returns")

    def _alert(self, series_id: str, topic: str, video_id: int, stopped: StepOutcome) -> None:
        if self._notifier is None:
            return
        resume = f"python -m pipeline resume --video {video_id}"
        if stopped.status == StepStatus.PAUSED_BUDGET:
            self._notifier.send(
                f"video {video_id} ({series_id}: {topic!r}) paused at '{stopped.step}':"
                f" {stopped.error}\nraise the limit in config/channel.yaml, then: {resume}"
            )
            return
        self._notifier.send(
            f"video {video_id} ({series_id}: {topic!r}) failed at '{stopped.step}' after "
            f"{stopped.attempts} attempt(s): {stopped.error}\nresume: {resume}"
        )

    def _keep_review(self, video_id: int, scene: int, attempt: int, verdict: FrameVerdict) -> None:
        self._store.record_review(
            ReviewRecord(
                video_id=video_id,
                scene=scene,
                attempt=attempt,
                reasons=tuple(verdict.reasons()),
                provider=verdict.provider,
                model=verdict.model,
                ts=self._wall_clock().isoformat(timespec="milliseconds"),
            )
        )

    def _warn(self, message: str) -> None:
        # "message" is taken by logging itself: a record with it raises KeyError.
        log.warning("budget_warning", extra={"warning": message})
        if self._notifier is not None:
            self._notifier.send(message)
