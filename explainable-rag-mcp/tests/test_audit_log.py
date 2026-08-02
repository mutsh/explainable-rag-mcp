"""Tests for append-only audit-log hash chain verification."""

from __future__ import annotations

import json
from pathlib import Path

from src.audit_log import AuditLog, GENESIS_HASH


def test_valid_chain_links_each_entry(tmp_path: Path) -> None:
    """Every new entry should reference the previous entry hash."""
    log = AuditLog(tmp_path / "audit.jsonl")
    first = log.append("first", ["a"], "answer one")
    second = log.append("second", ["b"], "answer two")
    assert first["previous_hash"] == GENESIS_HASH
    assert second["previous_hash"] == first["entry_hash"]
    assert log.verify_chain() == (True, None)


def test_tampering_with_past_entry_breaks_chain(tmp_path: Path) -> None:
    """Changing a historical payload must identify the altered entry."""
    path = tmp_path / "audit.jsonl"
    log = AuditLog(path)
    log.append("first", ["a"], "answer one")
    log.append("second", ["b"], "answer two")
    log.append("third", ["c"], "answer three")

    lines = path.read_text(encoding="utf-8").splitlines()
    altered = json.loads(lines[1])
    altered["response"] = "tampered response"
    lines[1] = json.dumps(altered)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    assert log.verify_chain() == (False, 1)
