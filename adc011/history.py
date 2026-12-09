"""Interval-aware durable training journal with closable history ranges.

A training run is divided into *intervals*. An open interval admits
:class:`StepContribution` values with the same identity rules as
:mod:`adc011.durable`: identical resends are idempotent while conflicting
resends are rejected. A closed interval rejects every contribution, so late
arrivals at a closing boundary can never change history.

Closing an interval only seals its step range; :meth:`IntervalJournal.compact`
then deletes the per-sample contribution rows while retaining a lightweight
range tombstone plus the optimizer checkpoint. The tombstone keeps rejecting
expired identities after a process restart, and the checkpoint preserves the
exact step number, parameter and momentum of a run that kept full history.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path

from .accumulation import Update, apply_cycle
from .loss import LocalStats

_CHECKPOINT = "checkpoint"
_CONFIG = "config"


def _stats_to_json(stats: LocalStats) -> str:
    return json.dumps(asdict(stats), sort_keys=True, separators=(",", ":"))


def _stats_from_json(body: str) -> LocalStats:
    value = json.loads(body)
    return LocalStats(value["device"], tuple(value["sample_keys"]), value["token_count"],
                      value["loss_sum"], value["gradient_sum"])


def _update_to_json(update: Update) -> str:
    return json.dumps(asdict(update), sort_keys=True, separators=(",", ":"))


def _update_from_json(body: str | None) -> Update | None:
    if body is None:
        return None
    value = json.loads(body)
    parts = tuple(LocalStats(part["device"], tuple(part["sample_keys"]),
                             part["token_count"], part["loss_sum"], part["gradient_sum"])
                  for part in value["parts"])
    return Update(value["before"], value["after"], value["loss"], value["divisor"],
                  value["gradient"], parts)


@dataclass(frozen=True)
class StepContribution:
    """One device-local contribution for a concrete step inside an interval."""

    interval_id: str
    step: int
    part_id: int
    stats: LocalStats

    @property
    def digest(self) -> str:
        body = json.dumps(asdict(self.stats), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(body.encode()).hexdigest()


@dataclass(frozen=True)
class Checkpoint:
    """Optimizer position reproduced after restart or compaction."""

    step: int
    weight: float
    velocity: float


@dataclass(frozen=True)
class IntervalRecord:
    interval_id: str
    start_step: int
    end_step: int | None
    end_weight: float | None
    end_velocity: float | None


class IntervalJournal:
    """SQLite-backed training journal with explicit interval lifecycle.

    ``verify="replay"`` re-derives the optimizer state from every stored
    contribution on construction (the full-history reference path); the default
    ``"checkpoint"`` loads the persisted checkpoint directly, which stays
    constant-cost after compaction.
    """

    def __init__(self, db_path: str | Path, learning_rate: float, momentum: float,
                 initial_weight: float = 1.0, verify: str = "checkpoint"):
        if str(db_path) == ":memory:":
            raise ValueError("interval journal requires a file-backed database")
        if learning_rate < 0 or not 0 <= momentum < 1:
            raise ValueError("invalid optimizer settings")
        if verify not in ("checkpoint", "replay"):
            raise ValueError("verify must be 'checkpoint' or 'replay'")
        self.db_path = str(db_path)
        self.learning_rate = learning_rate
        self.momentum = momentum
        path = Path(self.db_path)
        fresh = not path.exists() or path.stat().st_size == 0
        with self._connect() as connection:
            if fresh:
                # Must be configured on an empty database before schema creation.
                connection.execute("PRAGMA auto_vacuum=INCREMENTAL")
            self._create_schema(connection)
            config = json.dumps({"learning_rate": learning_rate, "momentum": momentum,
                                 "initial_weight": initial_weight}, sort_keys=True)
            existing = connection.execute("SELECT value FROM meta WHERE key=?",
                                          (_CONFIG,)).fetchone()
            if existing is None:
                connection.execute("INSERT INTO meta(key, value) VALUES (?, ?)",
                                   (_CONFIG, config))
                connection.execute(
                    "INSERT INTO meta(key, value) VALUES (?, ?)",
                    (_CHECKPOINT, json.dumps(asdict(Checkpoint(0, initial_weight, 0.0)),
                                             sort_keys=True)))
            elif existing[0] != config:
                raise ValueError("optimizer configuration differs from durable state")
        if verify == "replay":
            replayed = self.replay_all()
            if replayed != self.checkpoint():
                raise ValueError("replayed history disagrees with persisted checkpoint")

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path, timeout=5)

    @staticmethod
    def _create_schema(connection: sqlite3.Connection) -> None:
        connection.execute("CREATE TABLE IF NOT EXISTS meta ("
                           "key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        connection.execute("CREATE TABLE IF NOT EXISTS intervals ("
                           "interval_id TEXT PRIMARY KEY, start_step INTEGER NOT NULL, "
                           "end_step INTEGER, end_weight REAL, end_velocity REAL)")
        connection.execute("CREATE TABLE IF NOT EXISTS steps ("
                           "interval_id TEXT NOT NULL, step INTEGER NOT NULL, "
                           "expected TEXT NOT NULL, "
                           "committed INTEGER NOT NULL, gradient REAL, result TEXT, "
                           "PRIMARY KEY(interval_id, step))")
        connection.execute("CREATE TABLE IF NOT EXISTS contributions ("
                           "interval_id TEXT NOT NULL, step INTEGER NOT NULL, "
                           "part_id INTEGER NOT NULL, digest TEXT NOT NULL, "
                           "stats TEXT NOT NULL, "
                           "PRIMARY KEY(interval_id, step, part_id))")

    def _load_checkpoint(self, connection: sqlite3.Connection) -> Checkpoint:
        body = connection.execute("SELECT value FROM meta WHERE key=?",
                                  (_CHECKPOINT,)).fetchone()[0]
        value = json.loads(body)
        return Checkpoint(value["step"], value["weight"], value["velocity"])

    def _store_checkpoint(self, connection: sqlite3.Connection, checkpoint: Checkpoint) -> None:
        connection.execute("UPDATE meta SET value=? WHERE key=?",
                           (json.dumps(asdict(checkpoint), sort_keys=True), _CHECKPOINT))

    def open_interval(self, interval_id: str) -> int:
        """Open a new interval at the current checkpoint and return its start step."""
        if not interval_id:
            raise ValueError("interval identity must be nonempty")
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            if connection.execute("SELECT 1 FROM intervals WHERE interval_id=?",
                                  (interval_id,)).fetchone() is not None:
                raise ValueError("interval identity already exists and cannot be reopened")
            if connection.execute("SELECT 1 FROM intervals WHERE end_step IS NULL").fetchone():
                raise ValueError("another interval is still open")
            checkpoint = self._load_checkpoint(connection)
            connection.execute(
                "INSERT INTO intervals(interval_id, start_step, end_step, "
                "end_weight, end_velocity) VALUES (?, ?, NULL, NULL, NULL)",
                (interval_id, checkpoint.step))
            return checkpoint.step

    def register_step(self, interval_id: str, expected_parts: tuple[int, ...]) -> None:
        """Declare the expected part identities of the next sequential step.

        An empty ``expected_parts`` tuple describes an empty step: it commits
        immediately with a zero gradient while the step number still advances.
        """
        if not isinstance(expected_parts, tuple):
            raise ValueError("expected parts must be a tuple, possibly empty")
        if len(expected_parts) != len(set(expected_parts)):
            raise ValueError("expected part identities must be unique")
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            interval = connection.execute(
                "SELECT end_step FROM intervals WHERE interval_id=?",
                (interval_id,)).fetchone()
            if interval is None:
                raise ValueError("unknown interval")
            if interval[0] is not None:
                raise ValueError("interval is closed")
            checkpoint = self._load_checkpoint(connection)
            if connection.execute(
                    "SELECT 1 FROM steps WHERE interval_id=? AND step=?",
                    (interval_id, checkpoint.step)).fetchone() is not None:
                raise ValueError("step is already registered")
            connection.execute(
                "INSERT INTO steps(interval_id, step, expected, committed, "
                "gradient, result) VALUES (?, ?, ?, 0, NULL, NULL)",
                (interval_id, checkpoint.step, json.dumps(list(expected_parts))))
            if not expected_parts:
                self._commit_sealed(connection, interval_id, checkpoint.step, ())

    def _commit_sealed(self, connection: sqlite3.Connection, interval_id: str,
                       step: int, ordered_stats: tuple[LocalStats, ...]) -> Update:
        checkpoint = self._load_checkpoint(connection)
        if ordered_stats:
            staged = apply_cycle(ordered_stats, checkpoint.weight, 0.0)
            gradient = staged.gradient
        else:
            # An empty step has no gradient: the weight is untouched, matching
            # training.advance, while momentum still decays and the step advances.
            staged = Update(checkpoint.weight, checkpoint.weight, None, 0, 0.0, ())
            gradient = 0.0
        velocity = self.momentum * checkpoint.velocity + gradient
        weight = (checkpoint.weight - self.learning_rate * velocity
                  if gradient else checkpoint.weight)
        self._store_checkpoint(connection, Checkpoint(step + 1, weight, velocity))
        connection.execute(
            "UPDATE steps SET committed=1, gradient=?, result=? WHERE interval_id=? AND step=?",
            (gradient, _update_to_json(staged), interval_id, step))
        return staged

    def submit(self, contribution: StepContribution) -> Update | None:
        """Admit one contribution; return the step Update when it seals."""
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            interval = connection.execute(
                "SELECT end_step FROM intervals WHERE interval_id=?",
                (contribution.interval_id,)).fetchone()
            if interval is None:
                raise ValueError("unknown interval")
            if interval[0] is not None:
                # Closed ranges reject everything, including identical resends
                # and stale identities resurfacing after compaction.
                raise ValueError("interval is closed")
            step_row = connection.execute(
                "SELECT expected, committed, result FROM steps WHERE interval_id=? AND step=?",
                (contribution.interval_id, contribution.step)).fetchone()
            if step_row is None:
                raise ValueError("step is not registered for this interval")
            expected_parts = tuple(json.loads(step_row[0]))
            if contribution.part_id not in expected_parts:
                raise ValueError("contribution identity not expected for step")
            existing = connection.execute(
                "SELECT digest FROM contributions WHERE interval_id=? AND step=? AND part_id=?",
                (contribution.interval_id, contribution.step,
                 contribution.part_id)).fetchone()
            if existing is not None:
                if existing[0] != contribution.digest:
                    raise ValueError("conflicting duplicate contribution")
                return _update_from_json(step_row[2])
            if step_row[1]:
                raise ValueError("step already committed")
            connection.execute(
                "INSERT INTO contributions(interval_id, step, part_id, digest, stats) "
                "VALUES (?, ?, ?, ?, ?)",
                (contribution.interval_id, contribution.step, contribution.part_id,
                 contribution.digest, _stats_to_json(contribution.stats)))
            rows = connection.execute(
                "SELECT part_id, stats FROM contributions WHERE interval_id=? AND step=?",
                (contribution.interval_id, contribution.step)).fetchall()
            if len(rows) != len(expected_parts):
                return None
            by_id = {part_id: _stats_from_json(body) for part_id, body in rows}
            ordered = tuple(by_id[part_id] for part_id in expected_parts)
            keys = [key for stats in ordered for key in stats.sample_keys]
            if len(keys) != len(set(keys)):
                raise ValueError("duplicate sample identity in step")
            return self._commit_sealed(connection, contribution.interval_id,
                                       contribution.step, ordered)

    def close_interval(self, interval_id: str) -> Checkpoint:
        """Seal an interval once all of its registered steps have committed."""
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            interval = connection.execute(
                "SELECT start_step, end_step FROM intervals WHERE interval_id=?",
                (interval_id,)).fetchone()
            if interval is None:
                raise ValueError("unknown interval")
            if interval[1] is not None:
                raise ValueError("interval is already closed")
            pending = connection.execute(
                "SELECT COUNT(*) FROM steps WHERE interval_id=? AND committed=0",
                (interval_id,)).fetchone()[0]
            if pending:
                raise ValueError("interval still has uncommitted steps")
            checkpoint = self._load_checkpoint(connection)
            if checkpoint.step < interval[0]:
                raise ValueError("checkpoint predates interval start")
            connection.execute(
                "UPDATE intervals SET end_step=?, end_weight=?, end_velocity=? "
                "WHERE interval_id=?",
                (checkpoint.step, checkpoint.weight, checkpoint.velocity, interval_id))
            return checkpoint

    def compact(self, interval_id: str) -> int:
        """Drop per-sample rows of a closed interval; keep its range tombstone.

        Returns the number of deleted contribution rows. The interval row is
        retained so closed-range rejection and step-boundary checks survive
        both compaction and process restart.
        """
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            interval = connection.execute(
                "SELECT end_step FROM intervals WHERE interval_id=?",
                (interval_id,)).fetchone()
            if interval is None:
                raise ValueError("unknown interval")
            if interval[0] is None:
                raise ValueError("only closed intervals can be compacted")
            removed = connection.execute(
                "SELECT COUNT(*) FROM contributions WHERE interval_id=?",
                (interval_id,)).fetchone()[0]
            connection.execute("DELETE FROM contributions WHERE interval_id=?",
                               (interval_id,))
            connection.execute("DELETE FROM steps WHERE interval_id=?", (interval_id,))
        # Run outside the write transaction so SQLite can release free pages.
        with self._connect() as connection:
            connection.execute("PRAGMA incremental_vacuum")
        return removed

    def checkpoint(self) -> Checkpoint:
        with self._connect() as connection:
            return self._load_checkpoint(connection)

    def intervals(self) -> tuple[IntervalRecord, ...]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT interval_id, start_step, end_step, end_weight, end_velocity "
                "FROM intervals ORDER BY start_step").fetchall()
        return tuple(IntervalRecord(*row) for row in rows)

    def open_intervals(self) -> tuple[str, ...]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT interval_id FROM intervals WHERE end_step IS NULL "
                "ORDER BY start_step").fetchall()
        return tuple(row[0] for row in rows)

    def query_open(self, interval_id: str) -> dict[int, tuple[int, ...]]:
        """Return received part ids per step for an open interval."""
        with self._connect() as connection:
            interval = connection.execute(
                "SELECT end_step FROM intervals WHERE interval_id=?",
                (interval_id,)).fetchone()
            if interval is None:
                raise ValueError("unknown interval")
            if interval[0] is not None:
                raise ValueError("per-part history is only queryable on open intervals")
            rows = connection.execute(
                "SELECT step, part_id FROM contributions WHERE interval_id=? ORDER BY step, part_id",
                (interval_id,)).fetchall()
        received: dict[int, list[int]] = {}
        for step, part_id in rows:
            received.setdefault(step, []).append(part_id)
        return {step: tuple(part_ids) for step, part_ids in received.items()}

    def step_result(self, interval_id: str, step: int) -> Update | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT result FROM steps WHERE interval_id=? AND step=?",
                (interval_id, step)).fetchone()
        return _update_from_json(row[0]) if row else None

    def replay_all(self) -> Checkpoint:
        """Re-derive optimizer state by replaying every retained contribution.

        This is the full-history verification path; it fails once an interval
        has been compacted, because its per-sample inputs no longer exist.
        """
        with self._connect() as connection:
            config = json.loads(connection.execute(
                "SELECT value FROM meta WHERE key=?", (_CONFIG,)).fetchone()[0])
            checkpoint = Checkpoint(0, config["initial_weight"], 0.0)
            intervals = connection.execute(
                "SELECT interval_id, start_step, end_step, end_weight, end_velocity "
                "FROM intervals ORDER BY start_step").fetchall()
            for interval_id, start_step, end_step, end_weight, end_velocity in intervals:
                if start_step != checkpoint.step:
                    raise ValueError("interval chain does not continue from checkpoint")
                steps = connection.execute(
                    "SELECT step, expected, committed, result FROM steps "
                    "WHERE interval_id=? ORDER BY step", (interval_id,)).fetchall()
                if end_step is not None and len(steps) != end_step - start_step:
                    raise ValueError("interval history was compacted; full replay unavailable")
                for step, expected_body, committed, result_body in steps:
                    if step != checkpoint.step or not committed:
                        raise ValueError("stored steps are not a contiguous committed chain")
                    expected_parts = tuple(json.loads(expected_body))
                    rows = connection.execute(
                        "SELECT part_id, stats FROM contributions "
                        "WHERE interval_id=? AND step=?", (interval_id, step)).fetchall()
                    if len(rows) != len(expected_parts):
                        raise ValueError("missing contribution for retained step")
                    by_id = {part_id: _stats_from_json(body) for part_id, body in rows}
                    ordered = tuple(by_id[part_id] for part_id in expected_parts)
                    staged = (apply_cycle(ordered, checkpoint.weight, 0.0)
                              if ordered else Update(checkpoint.weight, checkpoint.weight,
                                                     None, 0, 0.0, ()))
                    if _update_from_json(result_body) != staged:
                        raise ValueError("replayed step disagrees with stored result")
                    velocity = self.momentum * checkpoint.velocity + staged.gradient
                    weight = (checkpoint.weight - self.learning_rate * velocity
                              if staged.gradient else checkpoint.weight)
                    checkpoint = Checkpoint(checkpoint.step + 1, weight, velocity)
                if end_step is not None:
                    if end_step != checkpoint.step:
                        raise ValueError("interval end does not match replayed step count")
                    if end_weight != checkpoint.weight or end_velocity != checkpoint.velocity:
                        raise ValueError("interval tombstone disagrees with replayed state")
            return checkpoint
