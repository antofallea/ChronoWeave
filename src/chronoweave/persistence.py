"""Crash-safe JSONL WAL and atomic snapshot primitives.

The WAL is portable and intentionally inspectable. It is suitable for the
reference implementation and single-node services; high-throughput multi-node
deployment should replace it with a transactional log service.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


class JsonlWal:
    """Append-only, fsync'd JSONL write-ahead log with an advisory process lock."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "operations.jsonl"
        self.lock_path = self.directory / "operations.lock"
        self._thread_lock = threading.RLock()

    @contextmanager
    def exclusive(self) -> Iterator[None]:
        """Acquire a cooperative cross-process lock around a WAL critical section."""

        with self._thread_lock:
            with self.lock_path.open("a+b") as handle:
                self._lock_file(handle)
                try:
                    yield
                finally:
                    self._unlock_file(handle)

    @staticmethod
    def _lock_file(handle) -> None:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            handle.write(b"0")
            handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)

    @staticmethod
    def _unlock_file(handle) -> None:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def append(self, event: dict[str, Any]) -> None:
        """Durably append an event before the caller mutates in-memory state."""

        encoded = json.dumps(event, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        with self.exclusive():
            with self.path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(encoded + "\n")
                handle.flush()
                os.fsync(handle.fileno())

    def events_unlocked(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        events = []
        with self.path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"invalid WAL JSON at line {line_number}") from exc
                if event.get("schema") != "chronoweave.wal.v1":
                    raise ValueError(f"unsupported WAL event at line {line_number}")
                events.append(event)
        return events

    def truncate_unlocked(self) -> None:
        with self.path.open("w", encoding="utf-8") as handle:
            handle.flush()
            os.fsync(handle.fileno())


def atomic_write_json(path: str | Path, value: dict[str, Any]) -> None:
    """Atomically replace a JSON file after flushing its complete content."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent, text=True
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, destination)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def read_json(path: str | Path) -> dict[str, Any] | None:
    source = Path(path)
    if not source.exists():
        return None
    with source.open("r", encoding="utf-8") as handle:
        return json.load(handle)
