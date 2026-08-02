"""Append-only SHA-256 hash-chained audit log."""

from __future__ import annotations

import hashlib
import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence


GENESIS_HASH = "0" * 64


def _canonical_bytes(entry: dict[str, Any]) -> bytes:
    payload = {key: value for key, value in entry.items() if key != "entry_hash"}
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def _entry_hash(entry: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_bytes(entry)).hexdigest()


class AuditLog:
    """Write and verify an append-only hash chain stored as JSON Lines."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _entries(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        entries: list[dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    entries.append(json.loads(line))
        return entries

    def append(
        self, query: str, retrieved_chunk_ids: Sequence[str], response: str
    ) -> dict[str, Any]:
        """Append one audit entry, refusing to extend an invalid chain."""
        with self._lock:
            valid, altered_index = self.verify_chain()
            if not valid:
                raise RuntimeError(
                    f"Audit chain is invalid at entry {altered_index}; refusing to append."
                )
            entries = self._entries()
            previous_hash = entries[-1]["entry_hash"] if entries else GENESIS_HASH
            entry: dict[str, Any] = {
                "audit_id": str(uuid.uuid4()),
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "query": query,
                "retrieved_chunk_ids": list(retrieved_chunk_ids),
                "response": response,
                "previous_hash": previous_hash,
            }
            entry["entry_hash"] = _entry_hash(entry)
            with self.path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")
                handle.flush()
            return entry

    def verify_chain(self) -> tuple[bool, int | None]:
        """Verify links and payload hashes; return the zero-based altered entry index."""
        try:
            entries = self._entries()
        except (OSError, json.JSONDecodeError):
            return False, 0
        expected_previous = GENESIS_HASH
        for index, entry in enumerate(entries):
            if entry.get("previous_hash") != expected_previous:
                return False, index
            if entry.get("entry_hash") != _entry_hash(entry):
                return False, index
            expected_previous = entry["entry_hash"]
        return True, None
