"""Pipeline state in SQLite: which step of which video is pending, running, done or failed.

Why a database and not files: a crash at any moment must leave a consistent
picture, and a restart must continue from the first unfinished step instead of
starting over (and paying again).

Allowed step transitions (anything else raises InvalidTransitionError):

    pending -> running -> done
                  |
                  +--> failed -> running          (retry)
                  |
                  +--> paused_budget -> running   (resume, once the limit is raised)

    any -> pending                 (reset_from: "redo the script", "redo visuals")

paused_budget is not a failure: nothing broke, a spending limit was reached before
a paid call. The video waits for a person to raise the limit, then resumes there.

Every transition is one UPDATE whose WHERE clause checks the current status,
so a step can never be, say, finished twice.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from types import TracebackType
from typing import Self

INTERRUPTED = "interrupted: process stopped while the step was running"


class StepStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    PAUSED_BUDGET = "paused_budget"


class StateError(Exception):
    """Base class for state errors."""


class UnknownVideoError(StateError):
    pass


class InvalidTransitionError(StateError):
    pass


@dataclass(frozen=True, slots=True)
class VideoRecord:
    id: int
    series_id: str
    topic: str
    created_at: str


@dataclass(frozen=True, slots=True)
class CostRecord:
    video_id: int | None
    step: str | None
    provider: str
    model: str
    billing: str  # fake | cash | subscription_credit (see pipeline/costs.py)
    unit: str  # tokens | characters | images
    units: float
    cost_usd: float
    ts: str


@dataclass(frozen=True, slots=True)
class ReviewRecord:
    """One frame review: accepted, or turned down for these reason codes."""

    video_id: int
    scene: int  # 0-based
    attempt: int  # 1 = the video's seed, 2 = the next seed, ...
    reasons: tuple[str, ...]  # empty when accepted (codes: pipeline/adapters/vision/base.py)
    provider: str
    model: str
    ts: str

    @property
    def accepted(self) -> bool:
        return not self.reasons


@dataclass(frozen=True, slots=True)
class StepRecord:
    video_id: int
    name: str
    position: int
    status: StepStatus
    attempts: int
    error: str | None
    started_at: str | None
    finished_at: str | None


# Each entry is applied once, in order. PRAGMA user_version stores how many are applied.
# Never edit an applied migration: add a new one (tables for artifacts, costs, ... come later).
MIGRATIONS: tuple[str, ...] = (
    """
    CREATE TABLE videos (
        id          INTEGER PRIMARY KEY,
        series_id   TEXT NOT NULL,
        topic       TEXT NOT NULL,
        created_at  TEXT NOT NULL
    );
    CREATE TABLE steps (
        video_id     INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
        name         TEXT NOT NULL,
        position     INTEGER NOT NULL,
        status       TEXT NOT NULL DEFAULT 'pending'
                     CHECK (status IN ('pending', 'running', 'done', 'failed')),
        attempts     INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
        error        TEXT,
        started_at   TEXT,
        finished_at  TEXT,
        PRIMARY KEY (video_id, name),
        UNIQUE (video_id, position)
    );
    CREATE INDEX steps_by_status ON steps(status);
    """,
    # 2: one row per completed adapter call, so every cent is accounted for.
    """
    CREATE TABLE costs (
        id        INTEGER PRIMARY KEY,
        video_id  INTEGER REFERENCES videos(id) ON DELETE CASCADE,  -- NULL: not tied to a video
        step      TEXT,
        provider  TEXT NOT NULL,
        model     TEXT NOT NULL,
        billing   TEXT NOT NULL CHECK (billing IN ('fake', 'subscription', 'api')),
        unit      TEXT NOT NULL,
        units     REAL NOT NULL CHECK (units >= 0),
        cost_usd  REAL NOT NULL CHECK (cost_usd >= 0),
        ts        TEXT NOT NULL
    );
    CREATE INDEX costs_by_video ON costs(video_id);
    CREATE INDEX costs_by_ts ON costs(ts);
    """,
    # 3: a step can pause on a spending limit; spend is kept in two accounts, cash and
    # subscription credit. SQLite cannot change a CHECK, so both tables are rebuilt.
    """
    CREATE TABLE steps_v3 (
        video_id     INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
        name         TEXT NOT NULL,
        position     INTEGER NOT NULL,
        status       TEXT NOT NULL DEFAULT 'pending'
                     CHECK (status IN ('pending', 'running', 'done', 'failed', 'paused_budget')),
        attempts     INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
        error        TEXT,
        started_at   TEXT,
        finished_at  TEXT,
        PRIMARY KEY (video_id, name),
        UNIQUE (video_id, position)
    );
    INSERT INTO steps_v3 SELECT video_id, name, position, status, attempts, error,
                                started_at, finished_at FROM steps;
    DROP TABLE steps;
    ALTER TABLE steps_v3 RENAME TO steps;
    CREATE INDEX steps_by_status ON steps(status);

    CREATE TABLE costs_v3 (
        id        INTEGER PRIMARY KEY,
        video_id  INTEGER REFERENCES videos(id) ON DELETE CASCADE,
        step      TEXT,
        provider  TEXT NOT NULL,
        model     TEXT NOT NULL,
        billing   TEXT NOT NULL CHECK (billing IN ('fake', 'cash', 'subscription_credit')),
        unit      TEXT NOT NULL,
        units     REAL NOT NULL CHECK (units >= 0),
        cost_usd  REAL NOT NULL CHECK (cost_usd >= 0),
        ts        TEXT NOT NULL
    );
    INSERT INTO costs_v3 SELECT id, video_id, step, provider, model,
           CASE billing WHEN 'api' THEN 'cash'
                        WHEN 'subscription' THEN 'subscription_credit'
                        ELSE billing END,
           unit, units, cost_usd, ts FROM costs;
    DROP TABLE costs;
    ALTER TABLE costs_v3 RENAME TO costs;
    CREATE INDEX costs_by_video ON costs(video_id);
    CREATE INDEX costs_by_ts ON costs(ts);
    """,
    # 4: every frame review, so the reasons frames are turned down can be counted.
    """
    CREATE TABLE frame_reviews (
        id        INTEGER PRIMARY KEY,
        video_id  INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
        scene     INTEGER NOT NULL CHECK (scene >= 0),
        attempt   INTEGER NOT NULL CHECK (attempt >= 1),
        reasons   TEXT NOT NULL,  -- comma-separated codes; empty = accepted
        provider  TEXT NOT NULL,
        model     TEXT NOT NULL,
        ts        TEXT NOT NULL
    );
    CREATE INDEX frame_reviews_by_video ON frame_reviews(video_id);
    """,
)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")


class StateStore:
    """All reads and writes of pipeline state go through this class."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        # WAL: a crash mid-write never corrupts the file,
        # and the bot can read while the runner writes.
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.execute("PRAGMA busy_timeout = 5000")
        self._migrate()

    # --- lifecycle ----------------------------------------------------------------

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    @property
    def schema_version(self) -> int:
        version: int = self._conn.execute("PRAGMA user_version").fetchone()[0]
        return version

    def _migrate(self) -> None:
        for number in range(self.schema_version, len(MIGRATIONS)):
            # One transaction per migration: it is applied fully or not at all.
            self._conn.executescript(
                f"BEGIN;\n{MIGRATIONS[number]}\nPRAGMA user_version = {number + 1};\nCOMMIT;"
            )

    # --- videos -------------------------------------------------------------------

    def create_video(self, series_id: str, topic: str, steps: Sequence[str]) -> int:
        """Create a video with all its steps pending, in the given order."""
        if not steps:
            raise ValueError("a video needs at least one step")
        if len(set(steps)) != len(steps):
            raise ValueError(f"duplicate step names: {list(steps)}")
        with self._conn:
            cur = self._conn.execute(
                "INSERT INTO videos (series_id, topic, created_at) VALUES (?, ?, ?)",
                (series_id, topic, _now()),
            )
            video_id = cur.lastrowid
            assert video_id is not None
            self._conn.executemany(
                "INSERT INTO steps (video_id, name, position) VALUES (?, ?, ?)",
                [(video_id, name, i) for i, name in enumerate(steps)],
            )
        return video_id

    def add_steps(self, video_id: int, steps: Sequence[str]) -> None:
        """Append pending steps to a video made before they existed (a new last step)."""
        current = [s.name for s in self.steps(video_id)]
        if set(current) & set(steps) or len(set(steps)) != len(steps):
            raise ValueError(f"video {video_id} already has some of {list(steps)}")
        with self._conn:
            self._conn.executemany(
                "INSERT INTO steps (video_id, name, position) VALUES (?, ?, ?)",
                [(video_id, name, len(current) + i) for i, name in enumerate(steps)],
            )

    def video(self, video_id: int) -> VideoRecord:
        row = self._conn.execute("SELECT * FROM videos WHERE id = ?", (video_id,)).fetchone()
        if row is None:
            raise UnknownVideoError(f"no video with id {video_id}")
        return VideoRecord(row["id"], row["series_id"], row["topic"], row["created_at"])

    def videos(self, series_id: str | None = None) -> list[VideoRecord]:
        sql = "SELECT * FROM videos"
        params: tuple[str, ...] = ()
        if series_id is not None:
            sql += " WHERE series_id = ?"
            params = (series_id,)
        rows = self._conn.execute(sql + " ORDER BY id", params).fetchall()
        return [VideoRecord(r["id"], r["series_id"], r["topic"], r["created_at"]) for r in rows]

    def used_topics(self, series_id: str) -> set[str]:
        """Topics already taken by this series, so a new video never repeats one."""
        return {v.topic for v in self.videos(series_id)}

    def steps(self, video_id: int) -> list[StepRecord]:
        rows = self._conn.execute(
            "SELECT * FROM steps WHERE video_id = ? ORDER BY position", (video_id,)
        ).fetchall()
        if not rows:
            raise UnknownVideoError(f"no video with id {video_id}")
        return [_to_record(row) for row in rows]

    def step(self, video_id: int, name: str) -> StepRecord:
        for record in self.steps(video_id):
            if record.name == name:
                return record
        raise StateError(f"video {video_id} has no step {name!r}")

    def next_step(self, video_id: int) -> StepRecord | None:
        """First step that is not done, or None when the video is finished.

        This is what makes restarts resume from the failed step.
        """
        return next((s for s in self.steps(video_id) if s.status != StepStatus.DONE), None)

    def video_status(self, video_id: int) -> StepStatus:
        """Derived from steps, never stored, so it cannot disagree with them."""
        statuses = {s.status for s in self.steps(video_id)}
        for status in (StepStatus.RUNNING, StepStatus.PAUSED_BUDGET, StepStatus.FAILED):
            if status in statuses:
                return status
        if statuses == {StepStatus.DONE}:
            return StepStatus.DONE
        return StepStatus.PENDING

    # --- costs --------------------------------------------------------------------

    def record_cost(self, cost: CostRecord) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT INTO costs (video_id, step, provider, model, billing, unit, units,"
                " cost_usd, ts) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    cost.video_id,
                    cost.step,
                    cost.provider,
                    cost.model,
                    cost.billing,
                    cost.unit,
                    cost.units,
                    cost.cost_usd,
                    cost.ts,
                ),
            )

    def costs(self, video_id: int) -> list[CostRecord]:
        rows = self._conn.execute(
            "SELECT * FROM costs WHERE video_id = ? ORDER BY id", (video_id,)
        ).fetchall()
        return [
            CostRecord(
                r["video_id"], r["step"], r["provider"], r["model"], r["billing"],
                r["unit"], r["units"], r["cost_usd"], r["ts"],
            )
            for r in rows
        ]  # fmt: skip

    def video_cost(self, video_id: int, step: str | None = None) -> float:
        sql = "SELECT COALESCE(SUM(cost_usd), 0) FROM costs WHERE video_id = ?"
        params: list[int | str] = [video_id]
        if step is not None:
            sql += " AND step = ?"
            params.append(step)
        total: float = self._conn.execute(sql, params).fetchone()[0]
        return total

    def spent(
        self,
        billing: Sequence[str],
        *,
        video_id: int | None = None,
        since: str | None = None,
        unit: str | None = None,
    ) -> tuple[float, int]:
        """Sum and count of the calls billed to these accounts, narrowed as asked."""
        where = [f"billing IN ({', '.join('?' for _ in billing)})"]
        params: list[int | str] = list(billing)
        if video_id is not None:
            where.append("video_id = ?")
            params.append(video_id)
        if since is not None:
            where.append("ts >= ?")
            params.append(since)
        if unit is not None:
            where.append("unit = ?")
            params.append(unit)
        row = self._conn.execute(
            "SELECT COALESCE(SUM(cost_usd), 0), COUNT(*) FROM costs WHERE " + " AND ".join(where),
            params,
        ).fetchone()
        return float(row[0]), int(row[1])

    def cost_since(self, ts: str) -> tuple[float, int]:
        """Total spend and number of calls from `ts` (ISO, UTC) until now."""
        row = self._conn.execute(
            "SELECT COALESCE(SUM(cost_usd), 0), COUNT(*) FROM costs WHERE ts >= ?", (ts,)
        ).fetchone()
        return float(row[0]), int(row[1])

    # --- frame reviews ------------------------------------------------------------

    def record_review(self, review: ReviewRecord) -> None:
        with self._conn:
            self._conn.execute(
                "INSERT INTO frame_reviews (video_id, scene, attempt, reasons, provider, model,"
                " ts) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    review.video_id,
                    review.scene,
                    review.attempt,
                    ",".join(review.reasons),
                    review.provider,
                    review.model,
                    review.ts,
                ),
            )

    def reviews(self, video_id: int | None = None) -> list[ReviewRecord]:
        sql, params = "SELECT * FROM frame_reviews", []
        if video_id is not None:
            sql, params = sql + " WHERE video_id = ?", [video_id]
        rows = self._conn.execute(sql + " ORDER BY id", params).fetchall()
        return [
            ReviewRecord(
                r["video_id"], r["scene"], r["attempt"],
                tuple(code for code in r["reasons"].split(",") if code),
                r["provider"], r["model"], r["ts"],
            )
            for r in rows
        ]  # fmt: skip

    # --- step transitions ---------------------------------------------------------

    def start_step(self, video_id: int, name: str) -> StepRecord:
        """pending/failed/paused_budget -> running. Only the next step in order may start."""
        upcoming = self.next_step(video_id)
        if upcoming is None or upcoming.name != name:
            expected = upcoming.name if upcoming else "nothing (video is done)"
            raise InvalidTransitionError(f"cannot start {name!r}: next step is {expected}")
        self._transition(
            video_id,
            name,
            allowed_from=(StepStatus.PENDING, StepStatus.FAILED, StepStatus.PAUSED_BUDGET),
            sql="status = 'running', attempts = attempts + 1, error = NULL,"
            " started_at = :now, finished_at = NULL",
        )
        return self.step(video_id, name)

    def finish_step(self, video_id: int, name: str) -> StepRecord:
        """running -> done."""
        self._transition(
            video_id,
            name,
            allowed_from=(StepStatus.RUNNING,),
            sql="status = 'done', finished_at = :now",
        )
        return self.step(video_id, name)

    def fail_step(self, video_id: int, name: str, error: str) -> StepRecord:
        """running -> failed, with the reason kept for the alert and the soak report."""
        self._transition(
            video_id,
            name,
            allowed_from=(StepStatus.RUNNING,),
            sql="status = 'failed', error = :error, finished_at = :now",
            error=error,
        )
        return self.step(video_id, name)

    def pause_step(self, video_id: int, name: str, reason: str) -> StepRecord:
        """running -> paused_budget: a spending limit stopped it before a paid call."""
        self._transition(
            video_id,
            name,
            allowed_from=(StepStatus.RUNNING,),
            sql="status = 'paused_budget', error = :error, finished_at = :now",
            error=reason,
        )
        return self.step(video_id, name)

    def reset_from(self, video_id: int, name: str) -> None:
        """Make `name` and every later step pending again; earlier steps stay done.

        Used by the Telegram buttons "redo script" / "redo visuals".
        """
        target = self.step(video_id, name)
        with self._conn:
            self._conn.execute(
                "UPDATE steps SET status = 'pending', error = NULL,"
                " started_at = NULL, finished_at = NULL"
                " WHERE video_id = ? AND position >= ?",
                (video_id, target.position),
            )

    def recover_interrupted(self) -> int:
        """Call once at startup: a step still 'running' means the process died mid-step.

        With a single worker nothing can legitimately be running at startup,
        so those steps become failed and will be retried.
        """
        with self._conn:
            cur = self._conn.execute(
                "UPDATE steps SET status = 'failed', error = ?, finished_at = ?"
                " WHERE status = 'running'",
                (INTERRUPTED, _now()),
            )
        return cur.rowcount

    def _transition(
        self,
        video_id: int,
        name: str,
        *,
        allowed_from: tuple[StepStatus, ...],
        sql: str,
        error: str | None = None,
    ) -> None:
        placeholders = ", ".join(f":from{i}" for i in range(len(allowed_from)))
        params: dict[str, object] = {
            "video_id": video_id,
            "name": name,
            "now": _now(),
            "error": error,
            **{f"from{i}": s.value for i, s in enumerate(allowed_from)},
        }
        with self._conn:
            cur = self._conn.execute(
                f"UPDATE steps SET {sql}"
                f" WHERE video_id = :video_id AND name = :name AND status IN ({placeholders})",
                params,
            )
        if cur.rowcount == 1:
            return
        current = self.step(video_id, name)  # raises if the video or step does not exist
        allowed = "/".join(allowed_from)
        raise InvalidTransitionError(
            f"step {name!r} of video {video_id} is {current.status}, expected {allowed}"
        )


def _to_record(row: sqlite3.Row) -> StepRecord:
    return StepRecord(
        video_id=row["video_id"],
        name=row["name"],
        position=row["position"],
        status=StepStatus(row["status"]),
        attempts=row["attempts"],
        error=row["error"],
        started_at=row["started_at"],
        finished_at=row["finished_at"],
    )
