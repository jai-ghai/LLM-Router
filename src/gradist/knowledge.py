"""What each model actually produced on each clip, and how well — the router's measured ground truth.

Model outputs are expensive to collect, so the store is append-only: SQLite triggers reject every
UPDATE and DELETE on the data tables, a repeated insert of the same key is ignored (so a resumed
run never overwrites what it already has), and `backup` copies the whole file through SQLite's
online-backup API. A correction is a new row (a new prompt or rubric version, another scorer),
never an edit.

Tables:
- clips: one row per video file (id = SHA-256 of its bytes, as in video_profile.file_id).
- models: candidate models, keyed by catalog id, with the name used to run them and prices.
- evidence: what a model is shown about a clip (frames, transcript, OCR, QC measurements), by kind
  and version.
- runs: one model output for one clip and job, with estimated tokens and cost.
- refs: reference answers per clip and job (human labels, measurements, judge-built fact lists).
- scores: one metric for one run from one scorer under one rubric version.
- human_checks: a person's verdict on a run or a reference.
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Self

SCHEMA_VERSION = 1
APPEND_ONLY = ("clips", "models", "evidence", "runs", "refs", "scores", "human_checks")

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);

CREATE TABLE IF NOT EXISTS clips (
    id TEXT PRIMARY KEY,
    n INTEGER NOT NULL UNIQUE,
    file TEXT NOT NULL,
    category TEXT,
    language TEXT,
    channel TEXT,
    duration_s REAL,
    profile_json TEXT,
    added_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS models (
    id TEXT PRIMARY KEY,
    run_as TEXT NOT NULL,
    provider TEXT,
    price_per_1k REAL NOT NULL,
    batch_price_per_1k REAL,
    notes TEXT,
    added_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS evidence (
    clip_id TEXT NOT NULL REFERENCES clips(id),
    kind TEXT NOT NULL,
    version INTEGER NOT NULL,
    path TEXT,
    data_json TEXT,
    created_at REAL NOT NULL,
    PRIMARY KEY (clip_id, kind, version)
);

CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    clip_id TEXT NOT NULL REFERENCES clips(id),
    job TEXT NOT NULL,
    model_id TEXT NOT NULL REFERENCES models(id),
    prompt_version INTEGER NOT NULL,
    evidence_version INTEGER NOT NULL,
    output TEXT NOT NULL,
    input_tokens_est INTEGER,
    output_tokens_est INTEGER,
    cost_usd_est REAL,
    native_input_tokens_est INTEGER,
    native_cost_usd_est REAL,
    seconds REAL,
    created_at REAL NOT NULL,
    UNIQUE (clip_id, job, model_id, prompt_version, evidence_version)
);

CREATE TABLE IF NOT EXISTS refs (
    clip_id TEXT NOT NULL REFERENCES clips(id),
    job TEXT NOT NULL,
    kind TEXT NOT NULL,
    source TEXT NOT NULL,
    value_json TEXT NOT NULL,
    created_by TEXT NOT NULL,
    created_at REAL NOT NULL,
    PRIMARY KEY (clip_id, job, kind, source)
);

CREATE TABLE IF NOT EXISTS scores (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES runs(id),
    metric TEXT NOT NULL,
    value REAL NOT NULL,
    scorer TEXT NOT NULL,
    rubric_version INTEGER NOT NULL,
    details_json TEXT,
    created_at REAL NOT NULL,
    UNIQUE (run_id, metric, scorer, rubric_version)
);

CREATE TABLE IF NOT EXISTS human_checks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    target TEXT NOT NULL,
    target_id TEXT NOT NULL,
    checker TEXT NOT NULL,
    verdict TEXT NOT NULL,
    notes TEXT,
    created_at REAL NOT NULL
);
"""


def _guards() -> str:
    return "\n".join(
        f"CREATE TRIGGER IF NOT EXISTS {table}_no_{op.lower()} BEFORE {op} ON {table} "
        f"BEGIN SELECT RAISE(ABORT, '{table} is append-only'); END;"
        for table in APPEND_ONLY
        for op in ("UPDATE", "DELETE")
    )


class KnowledgeBase:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, timeout=60)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.execute("PRAGMA journal_mode = WAL")
        with self._db:
            self._db.executescript(SCHEMA + _guards())
            self._db.execute(
                "INSERT OR IGNORE INTO meta (key, value) VALUES ('schema_version', ?)",
                (str(SCHEMA_VERSION),),
            )

    def close(self) -> None:
        self._db.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _insert(self, table: str, row: Mapping[str, Any]) -> bool:
        """Insert unless a row with the same key exists. True when a row was added."""
        cols = ", ".join(row)
        marks = ", ".join("?" for _ in row)
        with self._db:
            cur = self._db.execute(
                f"INSERT OR IGNORE INTO {table} ({cols}) VALUES ({marks})", tuple(row.values())
            )
        return cur.rowcount == 1

    def add_clip(
        self,
        clip_id: str,
        n: int,
        file: str,
        *,
        category: str | None = None,
        language: str | None = None,
        channel: str | None = None,
        duration_s: float | None = None,
        profile: Mapping[str, Any] | None = None,
    ) -> bool:
        return self._insert("clips", {
            "id": clip_id, "n": n, "file": file, "category": category, "language": language,
            "channel": channel, "duration_s": duration_s,
            "profile_json": _dumps(profile) if profile is not None else None,
            "added_at": time.time(),
        })

    def add_model(
        self,
        model_id: str,
        run_as: str,
        price_per_1k: float,
        *,
        provider: str | None = None,
        batch_price_per_1k: float | None = None,
        notes: str | None = None,
    ) -> bool:
        return self._insert("models", {
            "id": model_id, "run_as": run_as, "provider": provider, "price_per_1k": price_per_1k,
            "batch_price_per_1k": batch_price_per_1k, "notes": notes, "added_at": time.time(),
        })

    def add_evidence(
        self,
        clip_id: str,
        kind: str,
        version: int,
        *,
        path: str | None = None,
        data: Any = None,
    ) -> bool:
        return self._insert("evidence", {
            "clip_id": clip_id, "kind": kind, "version": version, "path": path,
            "data_json": _dumps(data) if data is not None else None, "created_at": time.time(),
        })

    def add_run(
        self,
        clip_id: str,
        job: str,
        model_id: str,
        *,
        prompt_version: int,
        evidence_version: int,
        output: str,
        input_tokens_est: int | None = None,
        output_tokens_est: int | None = None,
        cost_usd_est: float | None = None,
        native_input_tokens_est: int | None = None,
        native_cost_usd_est: float | None = None,
        seconds: float | None = None,
    ) -> bool:
        return self._insert("runs", {
            "clip_id": clip_id, "job": job, "model_id": model_id,
            "prompt_version": prompt_version, "evidence_version": evidence_version,
            "output": output, "input_tokens_est": input_tokens_est,
            "output_tokens_est": output_tokens_est, "cost_usd_est": cost_usd_est,
            "native_input_tokens_est": native_input_tokens_est,
            "native_cost_usd_est": native_cost_usd_est, "seconds": seconds,
            "created_at": time.time(),
        })

    def add_ref(
        self, clip_id: str, job: str, kind: str, source: str, value: Any, *, created_by: str
    ) -> bool:
        return self._insert("refs", {
            "clip_id": clip_id, "job": job, "kind": kind, "source": source,
            "value_json": _dumps(value), "created_by": created_by, "created_at": time.time(),
        })

    def add_score(
        self,
        run_id: int,
        metric: str,
        value: float,
        *,
        scorer: str,
        rubric_version: int,
        details: Any = None,
    ) -> bool:
        return self._insert("scores", {
            "run_id": run_id, "metric": metric, "value": value, "scorer": scorer,
            "rubric_version": rubric_version,
            "details_json": _dumps(details) if details is not None else None,
            "created_at": time.time(),
        })

    def add_human_check(
        self, target: str, target_id: str, checker: str, verdict: str, notes: str | None = None
    ) -> bool:
        return self._insert("human_checks", {
            "target": target, "target_id": target_id, "checker": checker, "verdict": verdict,
            "notes": notes, "created_at": time.time(),
        })

    def has_evidence(self, clip_id: str, kind: str, version: int) -> bool:
        return self._db.execute(
            "SELECT 1 FROM evidence WHERE clip_id = ? AND kind = ? AND version = ?",
            (clip_id, kind, version),
        ).fetchone() is not None

    def rows(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        """Read-only query helper; writes go through the add_* methods."""
        if not sql.lstrip().upper().startswith(("SELECT", "WITH")):
            raise ValueError("rows() runs SELECT queries only")
        return [dict(r) for r in self._db.execute(sql, params).fetchall()]

    def counts(self) -> dict[str, int]:
        return {
            t: self._db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in APPEND_ONLY
        }

    def backup(self, dest: Path) -> Path:
        """A consistent copy of the whole database, safe while it is in use."""
        dest.parent.mkdir(parents=True, exist_ok=True)
        target = sqlite3.connect(dest)
        try:
            self._db.backup(target)
        finally:
            target.close()
        return dest


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)
