"""Persistence checkpointer factories for LangGraph (PostgreSQL, SQLite, Memory)."""

import sqlite3
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.sqlite import SqliteSaver


@dataclass
class CheckpointerHandle:
    """Holds an initialized LangGraph checkpointer and manages underlying connections."""

    saver: BaseCheckpointSaver[Any]
    _stack: ExitStack

    def close(self) -> None:
        """Close any underlying database connection pools or SQLite handles."""
        self._stack.close()


def _resolve_sqlite_path(dsn_or_path: str) -> str:
    """Normalize sqlite:/// URI or file path to a sqlite3 connection string."""
    if dsn_or_path.startswith("sqlite:///"):
        raw = dsn_or_path.removeprefix("sqlite:///")
    else:
        raw = dsn_or_path
    if raw != ":memory:":
        Path(raw).parent.mkdir(parents=True, exist_ok=True)
    return raw


def create_checkpointer(dsn_or_path: str = ":memory:") -> CheckpointerHandle:
    """Create a configured LangGraph checkpointer for PostgreSQL, SQLite, or memory."""
    stack = ExitStack()

    if dsn_or_path == ":memory:":
        return CheckpointerHandle(saver=MemorySaver(), _stack=stack)

    if dsn_or_path.startswith(("postgresql://", "postgres://")):
        pg_saver = stack.enter_context(PostgresSaver.from_conn_string(dsn_or_path))
        pg_saver.setup()
        return CheckpointerHandle(saver=pg_saver, _stack=stack)

    sqlite_path = _resolve_sqlite_path(dsn_or_path)
    conn = sqlite3.connect(sqlite_path, check_same_thread=False)
    stack.callback(conn.close)
    sqlite_saver = SqliteSaver(conn)
    sqlite_saver.setup()
    return CheckpointerHandle(saver=sqlite_saver, _stack=stack)
