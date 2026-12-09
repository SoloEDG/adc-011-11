"""SQLite-backed contribution admission and atomic step commitment."""
from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict
from pathlib import Path

from .accumulation import Update, apply_cycle
from .loss import LocalStats
from .submission import Contribution


def _stats_from_json(body: str) -> LocalStats:
    value = json.loads(body)
    return LocalStats(value["device"], tuple(value["sample_keys"]), value["token_count"],
                      value["loss_sum"], value["gradient_sum"])


def _update_from_json(body: str | None) -> Update | None:
    if body is None:
        return None
    value = json.loads(body)
    parts = tuple(LocalStats(part["device"], tuple(part["sample_keys"]),
                             part["token_count"], part["loss_sum"], part["gradient_sum"])
                  for part in value["parts"])
    return Update(value["before"], value["after"], value["loss"], value["divisor"],
                  value["gradient"], parts)


class DurableCoordinator:
    def __init__(self, db_path: str | Path, batch_id: str, expected: tuple[int, ...],
                 weight: float, learning_rate: float):
        if not batch_id or not expected or len(expected) != len(set(expected)):
            raise ValueError("batch identity and unique expected parts required")
        if str(db_path) == ":memory:":
            raise ValueError("durable coordinator requires a file-backed database")
        self.db_path = str(db_path)
        self.batch_id = batch_id
        self.expected = expected
        self.weight = weight
        self.learning_rate = learning_rate
        config = json.dumps({"expected": expected, "weight": weight,
                             "learning_rate": learning_rate}, sort_keys=True)
        with self._connect() as connection:
            connection.execute("CREATE TABLE IF NOT EXISTS batches ("
                               "batch_id TEXT PRIMARY KEY, config TEXT NOT NULL, result TEXT)")
            connection.execute("CREATE TABLE IF NOT EXISTS contributions ("
                               "batch_id TEXT NOT NULL, part_id INTEGER NOT NULL, "
                               "digest TEXT NOT NULL, stats TEXT NOT NULL, "
                               "PRIMARY KEY(batch_id, part_id))")
            existing = connection.execute("SELECT config FROM batches WHERE batch_id=?",
                                          (batch_id,)).fetchone()
            if existing is None:
                connection.execute("INSERT INTO batches(batch_id, config) VALUES (?, ?)",
                                   (batch_id, config))
            elif existing[0] != config:
                raise ValueError("batch configuration differs from durable state")

    def _connect(self):
        return sqlite3.connect(self.db_path, timeout=5)

    def submit(self, contribution: Contribution) -> Update | None:
        if contribution.batch_id != self.batch_id or contribution.part_id not in self.expected:
            raise ValueError("contribution identity not expected")
        stats_json = json.dumps(asdict(contribution.stats), sort_keys=True,
                                separators=(",", ":"))
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                "SELECT digest FROM contributions WHERE batch_id=? AND part_id=?",
                (self.batch_id, contribution.part_id)).fetchone()
            if existing is not None:
                if existing[0] != contribution.digest:
                    raise ValueError("conflicting duplicate contribution")
            else:
                committed = connection.execute("SELECT result FROM batches WHERE batch_id=?",
                                               (self.batch_id,)).fetchone()[0]
                if committed is not None:
                    raise ValueError("batch already committed")
                connection.execute("INSERT INTO contributions VALUES (?, ?, ?, ?)",
                                   (self.batch_id, contribution.part_id,
                                    contribution.digest, stats_json))
            rows = connection.execute(
                "SELECT part_id, stats FROM contributions WHERE batch_id=?",
                (self.batch_id,)).fetchall()
            result_body = connection.execute("SELECT result FROM batches WHERE batch_id=?",
                                             (self.batch_id,)).fetchone()[0]
            if result_body is None and len(rows) == len(self.expected):
                parts_by_id = {part_id: _stats_from_json(body) for part_id, body in rows}
                result = apply_cycle(tuple(parts_by_id[part_id] for part_id in self.expected),
                                     self.weight, self.learning_rate)
                result_body = json.dumps(asdict(result), sort_keys=True, separators=(",", ":"))
                connection.execute("UPDATE batches SET result=? WHERE batch_id=?",
                                   (result_body, self.batch_id))
            return _update_from_json(result_body)

    def received_ids(self) -> tuple[int, ...]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT part_id FROM contributions WHERE batch_id=? ORDER BY part_id",
                (self.batch_id,)).fetchall()
            return tuple(row[0] for row in rows)

    def result(self) -> Update | None:
        with self._connect() as connection:
            row = connection.execute("SELECT result FROM batches WHERE batch_id=?",
                                     (self.batch_id,)).fetchone()
            return _update_from_json(row[0]) if row else None
