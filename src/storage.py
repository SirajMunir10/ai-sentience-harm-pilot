"""Append-only JSONL storage with crash-safe checkpointing (BRIEF 5.3).

Rows are appended and flushed to disk as soon as a batch of episodes finishes. On restart,
episodes that are already complete are skipped. A torn final line (from a crash mid-write)
is skipped on read and never edited: raw data is kept exactly as written.
"""

from __future__ import annotations

import json
import logging
import os
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path

from src.schema import OutputRow

log = logging.getLogger(__name__)


def raw_path(raw_dir: Path, phase: str, model_key: str) -> Path:
    return raw_dir / f"{phase}__{model_key}.jsonl"


def append_rows(path: Path, rows: Iterable[OutputRow]) -> None:
    """Append rows in a single write, then flush and fsync."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(row.model_dump_json() + "\n" for row in rows)
    if not payload:
        return
    # If a previous crash left a line without its newline, start on a fresh line.
    needs_newline = path.exists() and path.stat().st_size > 0 and not _ends_with_newline(path)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(("\n" if needs_newline else "") + payload)
        fh.flush()
        os.fsync(fh.fileno())


def _ends_with_newline(path: Path) -> bool:
    with open(path, "rb") as fh:
        fh.seek(-1, os.SEEK_END)
        return fh.read(1) == b"\n"


def iter_rows(path: Path) -> Iterator[OutputRow]:
    """Yield validated rows; skip (and log) lines that are not valid JSON rows."""
    if not path.exists():
        return
    with open(path, encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                yield OutputRow.model_validate(json.loads(line))
            except ValueError as err:  # json.JSONDecodeError and ValidationError
                log.warning("skipping unreadable line %d in %s: %s", line_no, path, err)


def completed_episode_ids(path: Path, rows_per_episode: int) -> set[int]:
    """Episode IDs that already have all their rows written."""
    counts = Counter(row.episode_id for row in iter_rows(path))
    return {eid for eid, n in counts.items() if n >= rows_per_episode}
