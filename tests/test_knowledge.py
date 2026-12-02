from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from gradist.knowledge import KnowledgeBase


def seeded(path: Path) -> KnowledgeBase:
    kb = KnowledgeBase(path)
    kb.add_clip("abc", 1, "videos/news/hindi/x.mp4", language="Hindi", duration_s=600.0)
    kb.add_model("gemini-4-hydrogen", "gemini-4-hydrogen-high", 0.0015, batch_price_per_1k=0.00075)
    return kb


def run(kb: KnowledgeBase, output: str, prompt_version: int = 1, clip: str = "abc") -> bool:
    return kb.add_run(
        clip, "R1", "gemini-4-hydrogen",
        prompt_version=prompt_version, evidence_version=1, output=output,
    )


def test_a_repeated_insert_keeps_the_first_row(tmp_path: Path) -> None:
    with seeded(tmp_path / "kb.db") as kb:
        assert run(kb, "first")
        assert not run(kb, "second")
        assert run(kb, "v2", prompt_version=2)
        outputs = [r["output"] for r in kb.rows("SELECT output FROM runs ORDER BY id")]
    assert outputs == ["first", "v2"]


@pytest.mark.parametrize("sql", [
    "UPDATE runs SET output = 'edited'",
    "DELETE FROM runs",
    "DELETE FROM clips",
    "UPDATE scores SET value = 0",
])
def test_stored_rows_cannot_be_edited_or_deleted(tmp_path: Path, sql: str) -> None:
    path = tmp_path / "kb.db"
    with seeded(path) as kb:
        run(kb, "kept")
        kb.add_score(1, "accuracy", 1.0, scorer="human", rubric_version=1)
    raw = sqlite3.connect(path)
    with pytest.raises(sqlite3.IntegrityError, match="append-only"):
        raw.execute(sql)
    raw.close()
    with KnowledgeBase(path) as kb:
        assert kb.rows("SELECT output FROM runs") == [{"output": "kept"}]


def test_rows_refuses_writes(tmp_path: Path) -> None:
    with seeded(tmp_path / "kb.db") as kb, pytest.raises(ValueError):
        kb.rows("DELETE FROM runs")


def test_a_run_needs_a_known_clip(tmp_path: Path) -> None:
    with seeded(tmp_path / "kb.db") as kb, pytest.raises(sqlite3.IntegrityError):
        run(kb, "x", clip="missing")


def test_backup_is_a_full_copy(tmp_path: Path) -> None:
    with seeded(tmp_path / "kb.db") as kb:
        kb.add_evidence("abc", "transcript", 1, data={"segments": [{"start": 0.0, "text": "hi"}]})
        copy = kb.backup(tmp_path / "backups" / "kb_copy.db")
    with KnowledgeBase(copy) as restored:
        assert restored.counts()["evidence"] == 1
        assert restored.has_evidence("abc", "transcript", 1)
        assert not restored.has_evidence("abc", "transcript", 2)
